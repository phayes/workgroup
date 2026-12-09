//! Runs a shader that exhausts both scratch pools, reads the reports back with
//! `ExhaustionReports`, and retries with capacities from `next_capacity`.
//! Needs a GPU adapter.

use std::path::Path;
use wesl::mangler::EscapeMangler;
use workgroup::{
    POINTERS_FEATURE,
    config::{Pools, WorkgroupConfig},
    exhaustion::next_capacity,
    wgpu::{ExhaustionReports, check_limits},
};

const WORKGROUP_SIZE: u32 = 8;
const WORKGROUPS: u32 = 4;

/// Links the report shader through the `workgroup` package dependency.
fn link() -> String {
    let mut options = wesl::CompileOptions::default();
    options.dependencies.push(&workgroup::workgroup::PACKAGE);
    options.features.set(POINTERS_FEATURE, true);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/gpu/exhaustion_report.wesl");
    wesl::Compiler::new(options)
        .compile(path)
        .unwrap()
        .syntax
        .to_string()
}

/// Runs one attempt with the given pool capacities and returns both reports.
fn attempt(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    wgsl: &str,
    reports: &ExhaustionReports,
    config: WorkgroupConfig,
) -> Vec<u32> {
    let storage = config
        .scratch_storage_bytes(Pools {
            ordinary: true,
            atomic: true,
        })
        .unwrap();
    check_limits(&config, storage, &device.limits()).unwrap();
    let constants = config.pipeline_constants(&EscapeMangler).unwrap();
    let constants: Vec<_> = constants
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("exhaustion report"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("exhaustion report"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &constants,
            ..Default::default()
        },
        cache: None,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("exhaustion reports"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: reports.buffer().as_entire_binding(),
        }],
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    reports.clear(&mut encoder);
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(WORKGROUPS, 1, 1);
    }
    reports.copy_to_readback(&mut encoder);
    let submission = queue.submit([encoder.finish()]);
    reports.read(device, submission).unwrap()
}

#[test]
fn reports_largest_shortfall_and_retry_succeeds() {
    pollster::block_on(async {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&Default::default())
            .await
            .expect("this test needs a GPU adapter");
        let (device, queue) = adapter.request_device(&Default::default()).await.unwrap();
        let wgsl = link();
        let reports = ExhaustionReports::new(&device, 2);

        // Ordinary requests 8, 10, 12, 14 against 7 words: largest shortfall 7.
        // Atomic requests 3, 4, 5, 6 against 3 words: largest shortfall 3; the
        // first workgroup fits and must not clear the others' reports.
        let first = WorkgroupConfig::linear(WORKGROUP_SIZE)
            .with_scratch_words(7)
            .with_atomic_scratch_words(3);
        assert_eq!(attempt(&device, &queue, &wgsl, &reports, first), [7, 3]);

        // Retrying with each pool grown by its shortfall fits every request,
        // and clearing the same buffer resets both slots.
        let ordinary = next_capacity(7, 7, 1024).unwrap();
        let atomic = next_capacity(3, 3, 1024).unwrap();
        assert_eq!((ordinary, atomic), (14, 6));
        let retry = WorkgroupConfig::linear(WORKGROUP_SIZE)
            .with_scratch_words(ordinary)
            .with_atomic_scratch_words(atomic);
        assert_eq!(attempt(&device, &queue, &wgsl, &reports, retry), [0, 0]);
    });
}
