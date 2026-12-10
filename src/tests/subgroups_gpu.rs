//! Tests that `enable_subgroups` selects the right WESL feature setting for a
//! device and that the device accepts a shader compiled with that setting.
//! These tests require an available GPU adapter. The enabled-feature test is
//! skipped if the adapter does not support subgroups.

use crate::{SUBGROUPS_FEATURE, wgpu::enable_subgroups};
use wesl::{
    Feature,
    resolver::{PackageResolver, Router, VirtualResolver},
    syntax::ModulePath,
};

/// Requests a GPU adapter for the tests. Panics if no suitable adapter is
/// available.
async fn adapter() -> wgpu::Adapter {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    instance
        .request_adapter(&Default::default())
        .await
        .expect("this test needs a GPU adapter")
}

/// Checks that `enable_subgroups` sets the WESL feature flag to `expected` for
/// `device` and that a shader using the available context fields passes shader
/// module validation. Does not run the shader.
fn check(device: &wgpu::Device, expected: bool) {
    // Verify that the helper replaces a previous setting in either direction.
    let mut options = wesl::CompileOptions::default();
    options.features.set(SUBGROUPS_FEATURE, !expected);
    enable_subgroups(&mut options, device);
    assert_eq!(
        options.features.flags.get(SUBGROUPS_FEATURE),
        Some(&Feature::from(expected))
    );

    // Include subgroup context fields only when the feature is enabled.
    let source = "import workgroup::context::WorkgroupContext;
        @group(0) @binding(0) var<storage, read_write> result: array<u32>;
        @compute @workgroup_size(64)
        fn main(ctx: WorkgroupContext) {
            var value = ctx.index;
            @if(subgroups) {
                value += ctx.subgroup_id + ctx.num_subgroups + ctx.subgroup_size;
            }
            result[ctx.index] = value;
        }";
    let main: ModulePath = "package::main".parse().unwrap();
    let mut sources = VirtualResolver::new();
    sources.add_module(main.clone(), source.into());
    let mut packages = PackageResolver::new();
    packages.add_package(&crate::workgroup::PACKAGE);
    let mut router = Router::new();
    router.mount_resolver("package".parse().unwrap(), sources);
    router.mount_fallback_resolver(packages);
    let wgsl = wesl::Compiler::new_with_resolver(options, router)
        .compile_module(&main)
        .unwrap()
        .syntax
        .to_string();
    assert_eq!(wgsl.contains("@builtin(subgroup_id)"), expected);

    // Check that the compiled shader passes validation on this device.
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("enable_subgroups"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "{error:?}");
}

#[test]
fn disabled_without_device_feature() {
    pollster::block_on(async {
        let (device, _queue) = adapter().await.request_device(&Default::default()).await.unwrap();
        check(&device, false);
    });
}

#[test]
fn enabled_with_device_feature() {
    pollster::block_on(async {
        let adapter = adapter().await;
        if !adapter.features().contains(wgpu::Features::SUBGROUP) {
            eprintln!("skipped: the adapter does not support subgroups");
            return;
        }
        let descriptor = wgpu::DeviceDescriptor {
            required_features: wgpu::Features::SUBGROUP,
            ..Default::default()
        };
        let (device, _queue) = adapter.request_device(&descriptor).await.unwrap();
        check(&device, true);
    });
}
