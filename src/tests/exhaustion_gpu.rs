//! Tests allocation-failure reporting on a GPU: run out of scratch memory,
//! read the shortfalls with `ExhaustionReports`, then increase capacities and
//! retry. Running this test requires a GPU adapter.

use std::path::Path;
use wesl::mangler::EscapeMangler;
use crate::{config::WorkgroupConfig, wgpu::ExhaustionReports};

const WORKGROUP_SIZE: u32 = 8;
const WORKGROUPS: u32 = 4;

/// Links the report shader through the `workgroup` package dependency.
fn link() -> String {
    let mut options = wesl::CompileOptions::default();
    options.dependencies.push(&crate::workgroup::PACKAGE);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tests/exhaustion_report.wesl");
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
    reports: &ExhaustionReports<2>,
    config: WorkgroupConfig,
) -> [u32; 2] {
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

/// Checks that the linked report shader declares every override supplied by
/// the workgroup configuration, without requiring a GPU.
#[test]
fn report_shader_links_with_configurable_overrides() {
    let wgsl = link();
    let config = WorkgroupConfig::linear(WORKGROUP_SIZE)
        .with_scratch_words(7)
        .with_atomic_scratch_words(3);
    for (name, _) in config.pipeline_constants(&EscapeMangler).unwrap() {
        assert!(
            wgsl.contains(&format!("override {name}")),
            "missing override {name} in:\n{wgsl}"
        );
    }
}

#[test]
#[ignore = "needs Naga support for unrestricted_pointer_parameters"]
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
        let reports = ExhaustionReports::<2>::new(&device);

        // Four workgroups request 8, 10, 12, and 14 scratch words from buffers
        // holding 7 words each, so the largest shortfall is 7 words.
        // Their atomic requests are 3, 4, 5, and 6 words with capacity 3, giving
        // a largest shortfall of 3. The first workgroup's successful allocation
        // must not erase failures reported by the others.
        let first = WorkgroupConfig::linear(WORKGROUP_SIZE)
            .with_scratch_words(7)
            .with_atomic_scratch_words(3);
        let [scratch_missing, atomic_missing] = attempt(&device, &queue, &wgsl, &reports, first);
        assert_eq!([scratch_missing, atomic_missing], [7, 3]);

        // Capacities of 14 and 6 words fit every request in this shader.
        // The next attempt clears the previous reports, so both slots stay zero.
        let retry = WorkgroupConfig::linear(WORKGROUP_SIZE)
            .with_scratch_words(7 + scratch_missing)
            .with_atomic_scratch_words(3 + atomic_missing);
        assert_eq!(attempt(&device, &queue, &wgsl, &reports, retry), [0, 0]);
    });
}
