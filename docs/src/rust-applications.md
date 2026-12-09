# Host Example: Rust

This application writes the numbers `0` through `999` into a GPU buffer, reads
them back, and checks the result. It uses 128 invocations per workgroup and
eight workgroups. The final 24 invocations have no output element and skip
their writes.

You will need a local checkout of `workgroup` and a GPU backend supported by
the repository's pinned wgpu version. This example uses no optional WESL
features and no scratch memory.

## Project files

Create a binary crate beside your `workgroup` checkout. Its files will be:

```text
workgroup-example/
  Cargo.toml
  shaders/main.wesl
  src/main.rs
```

Use this `Cargo.toml`:

```toml
[package]
name = "workgroup-example"
version = "0.1.0"
edition = "2024"

[dependencies]
workgroup = { git = "https://github.com/phayes/workgroup", features = ["wgpu"] }
wesl = "=0.6.0"
pollster = "1.0"

# gihub rev needed for `unrestricted_pointer_parameters` support
# TODO: Point to normal wgpu when `unrestricted_pointer_parameters` support lands
wgpu = { git = "https://github.com/phayes/wgpu", rev = "2227b0f3898bc606d07ef5c5614961d49741beba" }
```

The `workgroup` Cargo feature `wgpu` enables the host helpers used below. The
application and crate use the same wgpu revision so their types agree. The
package is not on crates.io yet, so this example uses a git dependency.

## The shader

Save this as `shaders/main.wesl`:

```wesl
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;

@group(0) @binding(0) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x * WORKGROUP_SIZE + ctx.index;
    if i < arrayLength(&output) {
        output[i] = i;
    }
}
```

`WORKGROUP_SIZE` comes from the shared package and will be set to 128 at
pipeline creation. The GPU supplies `ctx.index`, which runs from 0 to 127
within each workgroup. Multiplying the workgroup's X index by 128 gives the
start of its output block.

The bounds check matters for the last workgroup: it starts at element 896,
but the output stops at 999. Only the first 104 invocations in that workgroup
write. This shader uses a one-dimensional dispatch.

## The application

Save this as `src/main.rs`. Run it from the crate with `cargo run`.

The program first registers the WESL package and links the shader. It then
creates a device and a pipeline configured for 128 invocations. Finally, it
binds the output buffer, dispatches eight workgroups, and copies the output
into a buffer the CPU can map.

```rust
use std::{error::Error, path::Path, sync::mpsc};
use wesl::mangler::EscapeMangler;
use workgroup::config::WorkgroupConfig;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WORKGROUP_SIZE: u32 = 128;
const ELEMENT_COUNT: u32 = 1_000;

fn main() -> Result<()> {
    pollster::block_on(run())
}

async fn run() -> Result<()> {
    // Register the shader package; all workgroup imports resolve to it.
    let mut options = wesl::CompileOptions::default();
    options.dependencies.push(&workgroup::workgroup::PACKAGE);
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/main.wesl");
    let linked = wesl::Compiler::new(options)
        .compile(source)
        .map_err(|error| format!("{error}"))?;
    let wgsl = linked.syntax.to_string();

    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = instance.request_adapter(&Default::default()).await?;
    let (device, queue) = adapter.request_device(&Default::default()).await?;

    let config = WorkgroupConfig::linear(WORKGROUP_SIZE);
    // This kernel declares no workgroup storage.
    workgroup::wgpu::check_limits(&config, 0, &device.limits())?;
    let constants = config.pipeline_constants(&EscapeMangler)?;
    let constants: Vec<_> = constants
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("index kernel"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("index pipeline"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &constants,
            ..Default::default()
        },
        cache: None,
    });

    if ELEMENT_COUNT == 0 {
        return Ok(());
    }
    let workgroups = ELEMENT_COUNT.div_ceil(WORKGROUP_SIZE);
    let bytes = u64::from(ELEMENT_COUNT) * 4;
    let limits = device.limits();
    if workgroups > limits.max_compute_workgroups_per_dimension
        || bytes > limits.max_buffer_size
        || bytes > u64::from(limits.max_storage_buffer_binding_size)
    {
        return Err("workload exceeds device limits; split it into batches".into());
    }

    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("output"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("output binding"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: output.as_entire_binding(),
        }],
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
    let submission = queue.submit([encoder.finish()]);

    let (send, receive) = mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |result| {
        send.send(result).unwrap();
    });
    device.poll(wgpu::PollType::Wait {
        submission_index: submission,
        timeout: None,
    })?;
    receive.recv()??;
    let values: Vec<u32> = {
        let mapped = readback.get_mapped_range(..)?;
        mapped
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    };
    readback.unmap();

    assert!(values.iter().copied().eq(0..ELEMENT_COUNT));
    println!("{} values; first eight: {:?}", values.len(), &values[..8]);
    Ok(())
}
```

A successful run prints:

```text
1000 values; first eight: [0, 1, 2, 3, 4, 5, 6, 7]
```

The assertion checks all 1,000 values. Mapping
and polling wait for the GPU copy before the application reads the result.

## A different workgroup size

Change the Rust `WORKGROUP_SIZE` constant and run again. The same value feeds
both pipeline creation and the dispatch calculation. The shader reads it as
a pipeline override, so you can keep the linked shader module and create
several pipelines with different sizes.

`WorkgroupConfig::pipeline_constants` constructs the names that Rust WESL's
mangler gives the imported overrides. If you configure constants by hand,
construct the key with that same mangler:

```rust
use wesl::{Mangler, mangler::EscapeMangler};

let name = EscapeMangler.mangle(&"workgroup::context".parse()?, "WORKGROUP_SIZE");
let constants = [(name.as_str(), 128.0)];
```

For a shaped workgroup, change the entry point to use the dimension overrides
and use `WorkgroupConfig::dims(16, 8, 1)`. Adjust indexing and dispatching to
match. [Workgroup size and context](integration.md) shows both configurations.

## Adding a library that uses scratch

The index shader needs no workgroup storage. When you add a scratch-using
function, configure its buffer and include its storage in the device-limit
check. For a kernel using only ordinary scratch:

```rust
use workgroup::config::{Pools, WorkgroupConfig};

let config = WorkgroupConfig::linear(128).with_scratch_words(1024);
let bytes = config.scratch_storage_bytes(Pools {
    ordinary: true,
    atomic: false,
})?;
// Add other workgroup variables, each rounded up to 16 bytes, if present.
workgroup::wgpu::check_limits(&config, bytes, &device.limits())?;
let constants = config.pipeline_constants(&EscapeMangler)?;
```

Do this only after the shader uses the buffer: linking can remove unused
buffers and their overrides. The [scratch chapter](scratch-memory.md) provides a
complete exchange shader, including its extra report binding. Its output and
dispatch requirements differ from the index shader above.

If the new function contains barriers or other collective operations, every
invocation must call it. Keep those calls outside per-item bounds checks;
only the individual loads and stores should depend on whether an item exists.
For a reduction, supply the neutral value for invocations beyond the buffer
and have every invocation participate. See
[participation and barriers](scratch-memory.md#participation-and-barriers).

The [Rust helper reference](host-api.md) covers storage estimates, subgroup
setup, and allocation-report readback.
