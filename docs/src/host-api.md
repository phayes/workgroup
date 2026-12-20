# Rust helpers

A shader that uses `workgroup` leaves choices such as workgroup size and
scratch capacity to the host application. You supply those values when
creating a compute pipeline, so the entry point and its libraries agree on
the same configuration.

The `workgroup` crate provides the shader package and helpers for that host
code. `WorkgroupConfig` turns your choices into pipeline constants and
calculates their scratch storage cost. If your shader reports allocation
failures, `ExhaustionReports` helps read those reports back to the CPU.

This page walks through those pieces. For an application that links a shader,
creates a pipeline, and dispatches work, see [Host Example: Rust](rust-applications.md).

<a id="shader-package"></a>

## Connect the shader package

The WESL compiler needs the package's sources to resolve imports such as
`workgroup::context::WorkgroupContext`. Register them before compiling:

```rust
let mut options = wesl::CompileOptions::default();
options.dependencies.push(&workgroup::workgroup::PACKAGE);
```

Use these options when creating your `wesl::Compiler`. This makes the shader
modules available; the next step supplies their pipeline configuration.

<a id="workgroupconfig"></a>

## Set the workgroup size

Start with a shader whose entry point uses
`@workgroup_size(WORKGROUP_SIZE)`. To run 128 invocations per workgroup:

```rust
use wesl::mangler::EscapeMangler;
use workgroup::config::WorkgroupConfig;

let config = WorkgroupConfig::linear(128);
let constants = config.pipeline_constants(&EscapeMangler)?;
```

`pipeline_constants` returns the override names and values for the linked
shader. Use the same mangler as your WESL compiler so those names match;
`EscapeMangler` is the compiler's default.

For wgpu, borrow the names and put the pairs in the pipeline's compilation
options:

```rust
let constants: Vec<_> = constants
    .iter()
    .map(|(name, value)| (name.as_str(), *value))
    .collect();
let compilation_options = wgpu::PipelineCompilationOptions {
    constants: &constants,
    ..Default::default()
};
```

Pass `compilation_options` as the `compilation_options` field of your
`wgpu::ComputePipelineDescriptor`. The size is fixed for that pipeline;
create another pipeline to use a different size.

### Use dimensions for tiles or volumes

If the entry point uses
`@workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)`,
configure its dimensions instead:

```rust
let config = WorkgroupConfig::dims(16, 8, 1);
let total = config.total()?; // 128 invocations
```

This supplies X, Y, and Z and lets the shader derive the total. Use the
configuration that matches the shader's workgroup-size declaration. See
[workgroup size and context](integration.md) for both shader forms.

## Choose scratch capacity

If your shader uses shared scratch memory, you can choose how much each
workgroup gets. Capacity is measured in **four-byte words**. For example,
1,024 words provide 4,096 bytes for ordinary scratch data:

```rust
let config = WorkgroupConfig::linear(128).with_scratch_words(1024);
```

Generate pipeline constants from this configuration just as above. The
constants now include `SCRATCH_SIZE`. Use `with_atomic_scratch_words` to
set the separate atomic buffer's capacity.

Without explicit capacities, the shader uses these defaults:

- Ordinary scratch: four words per invocation.
- Atomic scratch: one word per invocation, with a minimum of 32 words.

Only set a capacity for a buffer the linked shader uses. Linking can remove
unused buffers and their overrides, and pipeline creation rejects constants
with no matching override.

Scratch lives in the shader's workgroup memory; it needs no host buffer or
bind-group entry. [Shared scratch memory](scratch-memory.md) explains how to
choose a capacity for your algorithm and the compiler support it requires.

<a id="workgroup-storage"></a>

## Check the storage budget

Scratch data is only part of its storage cost: each buffer also needs
allocator state. `scratch_storage_bytes()` includes both, so you can compare
the cost with the device's workgroup storage limit.

For a shader whose only workgroup storage is ordinary scratch:

```rust
let bytes = config.scratch_storage_bytes()?; // 4,128 for 1,024 words
let limit = u64::from(device.limits().max_compute_workgroup_storage_size);
let fits = bytes <= limit;
```

Each buffer costs its data array rounded up to 16 bytes, plus 32 bytes of
allocator state. Unset capacities are calculated at the shader defaults.

If the shader also uses atomic scratch, add
`config.atomic_scratch_storage_bytes()?`. Include only buffers retained in
the linked shader, then add any other workgroup variables, rounding each
variable's size up to 16 bytes.

The total must fit the device's limit. A device created with default limits
gets 16,384 bytes (16 KiB) — the WebGPU default
`max_compute_workgroup_storage_size` — even when the adapter offers more.
If the adapter offers a higher limit than the device default, request the
limit you need when creating the device. Workgroup dimensions and invocation
count have separate limits to check.

<a id="exhaustion-reports"></a>

## Read allocation failures

When a scratch allocation fails, the shader can report its **shortfall**:
how many additional words the allocation needed. The host can read that
report, discard the failed attempt's output, and decide whether to retry
with more capacity.

Enable the crate's `wgpu` Cargo feature to use
`workgroup::wgpu::ExhaustionReports`. It owns a report buffer for the shader
and a readback buffer for the CPU:

```rust
use workgroup::wgpu::ExhaustionReports;

let reports = ExhaustionReports::<1>::new(&device);
```

This creates one report slot. Bind `reports.buffer()` at the shader's report
binding and have the shader write to that slot. For each attempt:

1. Call `reports.clear(&mut encoder)` before the compute pass.
2. Dispatch the shader, including its allocation-reporting code.
3. End the pass and call `reports.copy_to_readback(&mut encoder)`.
4. Submit with `let submission = queue.submit([encoder.finish()]);`.
5. Read with `let [missing] = reports.read(&device, Some(submission))?;`.

`missing` is the largest shortfall reported to that slot; zero means no
allocation failure was reported. Use separate slots for ordinary and atomic
scratch when both are used. Reading blocks the calling thread and requires
a native target.

The [allocation failures and retries](exhaustion.md#readback-in-rust) chapter
shows the shader reporting code, a complete readback example, and retry
handling. Check its linked [compiler requirements](compatibility.md#pointer-parameters)
before using scratch allocation functions.

## Enable subgroups when needed

Subgroups let smaller groups of invocations cooperate within a workgroup.
If your shader uses them, the `wgpu` feature also provides:

```rust
workgroup::wgpu::enable_subgroups(&mut options, &device);
```

Call this before linking. It sets the WESL flag named by
`workgroup::SUBGROUPS_FEATURE` according to the device's enabled features.
Request the subgroup feature when creating the device; this helper only
configures the shader compiler. See [subgroup setup](compatibility.md#subgroups)
for the full requirements.

## Reference details

### Validation and errors

`pipeline_constants()` calls `validate()`, which rejects a zero invocation
count or a total that overflows `u32`. `total()` also checks for overflow,
but can return zero. Failures use `config::ConfigError`.

These checks do not enforce device limits or a library's requirements, such
as a power-of-two workgroup size. The shader checks library requirements at
pipeline creation; check them in your application if you want an earlier error.

For full signatures and error types, run `cargo doc --all-features --open`.

### Other package setups

With a custom resolver, pass `workgroup::workgroup::PACKAGE` to
`PackageResolver::add_package`. A shader library packaged in Rust lists it
in `StaticPackage::dependencies`.

The optional `wgpu` feature uses wgpu 31. Use the same major version in your
application so its types match the helpers.
