# Integration guide

`workgroup::context` gives an entry point and the libraries it calls one
shared workgroup configuration. The application sets the workgroup size when it
creates a pipeline; libraries use the same value to size workgroup memory and
check their requirements. `WorkgroupContext` carries each invocation's actual
builtins from the entry point to library functions.

All imports of `workgroup::context` must resolve to the same module instance.

## Shader side

### Choose a workgroup mode

Each pipeline uses one of two modes. Changing a value requires a new pipeline.

**Scalar mode.** For a one-dimensional workgroup, declare the size with
`WORKGROUP_SIZE`:

```wesl
public import workgroup::context::WORKGROUP_SIZE;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main() {
    // Call your compute routines here.
}
```

**Dimensional mode.** For a workgroup with a shape, use the three dimensions:

```wesl
public import workgroup::context::{
    WORKGROUP_SIZE_X,
    WORKGROUP_SIZE_Y,
    WORKGROUP_SIZE_Z
};

@compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
fn main() {
    // Call your compute routines here.
}
```

Supply X, and optionally Y and Z, which default to one. Leave `WORKGROUP_SIZE`
unset; the shader derives it as X × Y × Z. For example, X = 16 and Y = 8 gives
128 invocations.

Expose host-configurable values with `public import` in the entry point.
Libraries use ordinary imports.

### Declare what an algorithm requires

A library that only needs the total works in either mode:

```wesl
import workgroup::context::WORKGROUP_SIZE;

var<workgroup> partials: array<f32, WORKGROUP_SIZE>;
```

Three helpers declare stricter requirements:

- `require_workgroup_config()`: a positive total, in either mode.
- `require_dimensional_config()`: dimensional mode with a positive X.
- `require_power_of_two_workgroup()`: a positive, power-of-two total.

```wesl
import workgroup::context::{
    require_dimensional_config,
    require_power_of_two_workgroup
};

public fn process_tile() {
    require_dimensional_config();
    require_power_of_two_workgroup();
    // Process the tile.
}
```

A call that the shader can reach makes its requirement apply at pipeline
creation, even inside a runtime branch. Unused helpers impose nothing, and
repeated or nested calls are safe. An unmet requirement makes pipeline
creation fail with a division-by-zero error. On the host,
[`WorkgroupConfig`](host-api.md#workgroupconfig) runs the same checks before
you create the pipeline, with readable errors.

### Pass `WorkgroupContext` to library code

Use `WorkgroupContext` as a compute entry-point parameter and pass it
unchanged to library functions. The GPU fills in its builtin members:

```wesl
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;

@group(0) @binding(0) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext) {
    output[ctx.index] = ctx.index;
}
```

The same entry point works in both link modes:

- With the `subgroups` WESL feature off (the default), the context holds only
  `index`, the `local_invocation_index` builtin.
- With `subgroups` on, it also holds `subgroup_id`, `num_subgroups` and
  `subgroup_size`. The pinned Naga toolchain requires one-dimensional
  workgroups for this context.

The flag chooses code at link time; it does not detect hardware. Set it the
same way for the whole linked shader, and only for devices that support
subgroups. In Rust, call `options.features.set(workgroup::SUBGROUPS_FEATURE, true)`
and request `wgpu::Features::SUBGROUP` on the device;
[`required_features`](host-api.md#subgroups) returns the right set. For
browser WebGPU, also check
`navigator.gpu.wgslLanguageFeatures.has("subgroup_id")`, enable the device's
`"subgroups"` feature, and emit `enable subgroups;` in the linked WGSL. Native
wgpu 30 rejects that directive, so omit it there.

`ctx.subgroup_size` is a power of two from 4 to 128, the same throughout a
dispatch. A subgroup can have fewer active invocations than that size, usually
only the last one in a workgroup.

## Host side

### Create the pipeline

WESL mangles the names of imported overrides, even with `public import`, so
pipeline constants must use the linked names.
`WorkgroupConfig::pipeline_constants` produces them for the mangler you linked
with (WESL's default is `EscapeMangler`):

```rust
use wesl::mangler::EscapeMangler;
use workgroup::config::WorkgroupConfig;

const WORKGROUP_SIZE: u32 = 128;

fn create_compute_pipeline(device: &wgpu::Device, linked_wgsl: &str) -> wgpu::ComputePipeline {
    let config = WorkgroupConfig::linear(WORKGROUP_SIZE);
    let constants = config.pipeline_constants(&EscapeMangler).unwrap();
    let constants: Vec<_> = constants.iter().map(|(name, value)| (name.as_str(), *value)).collect();

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("compute shader"),
        source: wgpu::ShaderSource::Wgsl(linked_wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("128-lane compute pipeline"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &constants,
            ..Default::default()
        },
        cache: None,
    })
}
```

For dimensional mode, use `WorkgroupConfig::dims(16, 8, 1)` instead; it
supplies X, Y and Z.

Pipeline creation rejects a constant for an override the linked shader does
not contain. The workgroup-size constants are always present when the entry
point uses them, but linking removes a scratch pool, and its size override,
when the shader never reaches that pool. Set a scratch size only for pools the
shader uses.

### Size the dispatch

Dispatch with the same size used at pipeline creation.
`workgroup::dispatch::dispatch_size_1d` returns the same counts as the
shader function of the same name, spilling into Y and Z when X would exceed the
device limit:

```rust
use workgroup::dispatch::dispatch_size_1d;

let limit = device.limits().max_compute_workgroups_per_dimension;
let [x, y, z] = dispatch_size_1d(item_count, WORKGROUP_SIZE, limit).unwrap();
pass.dispatch_workgroups(x, y, z);
```

For 1,000 items this dispatches eight workgroups of 128 invocations; the shader
skips the 24 extra invocations by checking its index against the item count.
In the shader, find each invocation's item with `linear_invocation_index`.

### Check the device limits

`workgroup::wgpu::check_limits` (feature `wgpu`) compares a configuration with
the device's limits on each dimension, invocations per workgroup and workgroup
storage:

```rust
use workgroup::{config::Pools, wgpu::check_limits};

let pools = Pools { ordinary: true, atomic: false };
let storage = config.scratch_storage_bytes(pools)? + other_workgroup_bytes;
check_limits(&config, storage, &device.limits())?;
```

`scratch_storage_bytes` counts the pools' arrays and their 16 bytes of
allocator state each. Add the shader's other workgroup variables, each rounded
up to 16 bytes. Request a high enough `max_compute_workgroup_storage_size`
when creating the device: raising a pipeline override does not raise the
device limit.

## Built-in scratch buffers

`workgroup::scratch` provides two general-purpose buffers that an application
and its libraries share within each workgroup:

- `scratch`, an `array<u32, SCRATCH_SIZE>` for ordinary values, including
  floating-point values stored through bitcasts. `SCRATCH_SIZE` defaults to
  `4 * WORKGROUP_SIZE`.
- `atomic_scratch`, an `array<atomic<u32>, ATOMIC_SCRATCH_SIZE>` for atomic
  operations. `ATOMIC_SCRATCH_SIZE` defaults to 32.

Both capacities are in **4-byte words**, and each buffer has its own
allocator. All invocations reserve a region together with `scratch_acquire` or
`atomic_scratch_acquire`, then release regions in reverse order with the
matching release function. The allocators start empty in each workgroup;
initialize a region before reading it.

These buffers are workgroup memory declared by the shader, not host buffers,
and need no bind-group entries. Their capacities are pipeline overrides.
Unused buffers are removed by linking.

### Resize them

Expose the overrides from the entry point:

```wesl
public import workgroup::context::WORKGROUP_SIZE;
public import workgroup::scratch::{SCRATCH_SIZE, ATOMIC_SCRATCH_SIZE};
```

then set them on the configuration:

```rust
// Grow to 1024 ordinary words (4096 bytes) and 64 atomic words (256 bytes).
let roomy = WorkgroupConfig::linear(128)
    .with_scratch_words(1024)
    .with_atomic_scratch_words(64);
```

For 128 invocations the defaults are 512 ordinary words (2048 bytes) and 32
atomic words (128 bytes). Size each pool for the shader's peak simultaneous
use: nested live regions add up, while sequential calls reuse the same space.

### Report exhaustion and retry

An acquisition that does not fit returns `ARENA_EXHAUSTED`. Each pool records
its largest **shortfall**: the requested words minus the words remaining. For
example, a 512-word pool with 480 words live has 32 left; a 96-word request
fails and records a shortfall of 64. Later failures keep the maximum, and
releases do not clear it.

Read the value in the shader with `scratch_max_missing(ctx)` or
`atomic_scratch_max_missing(ctx)`. These return workgroup-uniform values, so
you can guard result-dependent work and still let every invocation reach the
reporting code:

```wesl
import workgroup::scratch::{
    scratch_max_missing, scratch_report_exhaustion,
    atomic_scratch_report_exhaustion,
};

// The application owns this binding and gives each pool its own slot.
@group(0) @binding(1)
var<storage, read_write> reports: array<atomic<u32>, 2>;

// Inside a compute entry point, with every invocation participating:
if scratch_max_missing(ctx) == 0u {
    output[global_index] = result;
}
scratch_report_exhaustion(&reports[0], ctx);
atomic_scratch_report_exhaustion(&reports[1], ctx);
```

The reporting functions need the `unrestricted_pointer_parameters` WESL
feature (`workgroup::POINTERS_FEATURE`). Without it, have invocation zero apply
`atomicMax` to your storage buffer after the getter returns.

On the host, `workgroup::wgpu::ExhaustionReports` (feature `wgpu`) creates the
report and readback buffers and decodes the result:

```rust
use workgroup::{exhaustion::next_capacity, wgpu::ExhaustionReports};

let reports = ExhaustionReports::new(&device, 2);
// Bind `reports.buffer()` at the shader's report binding.

let mut encoder = device.create_command_encoder(&Default::default());
reports.clear(&mut encoder);
{
    let mut pass = encoder.begin_compute_pass(&Default::default());
    // Set the pipeline and bind groups, then dispatch.
}
reports.copy_to_readback(&mut encoder);
let submission = queue.submit([encoder.finish()]);
let missing = reports.read(&device, submission)?;

if missing[0] != 0 {
    // Discard this attempt's output and retry with a larger ordinary pool.
    let words = next_capacity(config.effective_scratch_words()?, missing[0], max_words)?;
    config = config.with_scratch_words(words);
}
```

Workgroups that share a slot must use the same capacity. A nonzero slot holds
the largest shortfall across them. The shortfall is a lower bound: a failed
attempt can skip later allocations, so a retry can report again. Reset any
application state the failed attempt changed before retrying; reporting does
not roll back storage writes.

## Error signaling

An invalid configuration makes pipeline creation fail with a division-by-zero
error: a zero total, a zero X where dimensional mode is required, or a total
that is not a power of two where one is required. Subgroup support is a device
feature, not a pipeline-constant check. Run `WorkgroupConfig::validate` and the
`require_*` methods on the host to catch these earlier.
