# Rust Applications

This example links a WESL kernel, sets `WORKGROUP_SIZE` to 128, dispatches enough
workgroups for 1,000 output elements, and reads the results back with wgpu. It
uses the optional Rust helpers to generate linked override names and check
configuration limits.

## Set up the application

Create a binary crate beside your `workgroup` checkout. Use these dependencies
in its `Cargo.toml`, adjusting the local path as needed:

```toml
[package]
name = "workgroup-example"
version = "0.1.0"
edition = "2024"

[dependencies]
workgroup = { path = "../workgroup", features = ["wgpu"] }
wesl = "=0.6.0"
pollster = "1.0"
wgpu = { git = "https://github.com/phayes/wgpu", rev = "2227b0f3898bc606d07ef5c5614961d49741beba" }
```

The `workgroup` crate is not published yet. Use the same wgpu revision as this
repository so the helper functions and your application use compatible types.
The kernel below needs neither subgroups nor unrestricted pointer parameters.

## Write the kernel

Save this as `shaders/main.wesl` in the application:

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

The dispatch is one-dimensional. Its last workgroup may extend past the end
of the buffer, so the kernel checks each index before writing. If you add
collective library calls, keep every invocation participating and bounds-check
only the individual buffer accesses.

## Link, configure, and run

Save this as `src/main.rs`:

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

Run `cargo run` from the application directory. This submits eight workgroups
of 128 invocations; the last 24 invocations skip their writes. The output is
`0` through `999`.

`WorkgroupConfig::pipeline_constants` uses the defining module
`workgroup::context` and the specified mangler to construct the override names.
Use the same mangler when linking. If you prefer to configure the pipeline
without this helper, construct the key directly:

```rust
use wesl::{Mangler, mangler::EscapeMangler};

let name = EscapeMangler.mangle(&"workgroup::context".parse()?, "WORKGROUP_SIZE");
let constants = [(name.as_str(), 128.0)];
```

These are pipeline constants: changing them requires creating another pipeline,
while the linked shader module can be reused.

## Configure dimensions and scratch space

For an entry point using `@workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y,
WORKGROUP_SIZE_Z)`, choose `WorkgroupConfig::dims(16, 8, 1)`. The total then
derives to 128. Adjust the kernel's indexing and dispatch to match its shape.

When a kernel uses shared scratch, configure only the pools it reaches:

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

The index kernel above does not use scratch, so do not supply scratch overrides
for it. Linkers may remove unused pools and their overrides.

For the README's exchange kernel, bind both its output buffer and a cleared
exhaustion-report buffer, and dispatch exactly one workgroup. See
[exhaustion reporting and retry](integration.md#report-exhaustion-and-retry)
for `ExhaustionReports` usage, and the [host API](host-api.md) for all optional
Rust helpers. The [JS/TS Applications](js-ts-applications.md) chapter runs the
same index kernel through browser WebGPU.
