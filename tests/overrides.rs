//! Pipeline specialization tests. They link small entry points against the
//! `workgroup` package, apply constants from `WorkgroupConfig`, and run Naga's
//! override evaluator, the same one wgpu uses, on the CPU. No GPU is needed.

use naga::back::{PipelineConstants, pipeline_constants::process_overrides};
use std::borrow::Cow;
use wesl::{
    Mangler, Resolver,
    error::ResolveError,
    mangler::EscapeMangler,
    resolver::{PackageResolver, Router},
    syntax::ModulePath,
};
use workgroup::{
    POINTERS_FEATURE, SUBGROUPS_FEATURE,
    config::{Pools, WorkgroupConfig},
};

/// Serves one in-memory module, `main`.
struct Main(String);

impl Resolver for Main {
    fn resolve_source<'a>(&'a self, path: &ModulePath) -> Result<Cow<'a, str>, ResolveError> {
        match path.components.as_slice() {
            [name] if name == "main" => Ok(Cow::Borrowed(&self.0)),
            _ => Err(ResolveError::ModuleNotFound(
                path.clone(),
                "only main exists".to_owned(),
            )),
        }
    }
}

/// Links `source` as `package::main` against the `workgroup` package, with
/// [`POINTERS_FEATURE`] on unless `features` turns it off.
fn link(source: &str, features: &[(&str, bool)]) -> String {
    let mut packages = PackageResolver::new();
    packages.add_package(&workgroup::workgroup::PACKAGE);
    let mut router = Router::new();
    router.mount_resolver("package".parse().unwrap(), Main(source.to_owned()));
    router.mount_fallback_resolver(packages);
    let mut options = wesl::CompileOptions::default();
    options.features.set(POINTERS_FEATURE, true);
    for &(name, enabled) in features {
        options.features.set(name, enabled);
    }
    wesl::Compiler::new_with_resolver(options, router)
        .compile_module(&"package::main".parse().unwrap())
        .unwrap()
        .syntax
        .to_string()
}

/// Links, validates and specializes `source` with raw `(linked name, value)`
/// constants. Fails if Naga rejects the constants or a requirement check.
fn specialize_raw(
    source: &str,
    constants: &[(String, f64)],
    features: &[(&str, bool)],
) -> Result<naga::Module, String> {
    let wgsl = link(source, features);
    let capabilities = match features.contains(&(SUBGROUPS_FEATURE, true)) {
        true => naga::valid::Capabilities::SUBGROUP,
        false => naga::valid::Capabilities::empty(),
    };
    let module = naga::front::wgsl::parse_str(&wgsl).map_err(|e| e.emit_to_string(&wgsl))?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
        .validate(&module)
        .map_err(|e| e.emit_to_string(&wgsl))?;
    let mut values = PipelineConstants::default();
    for (name, value) in constants {
        values.insert(name.clone(), *value);
    }
    let (resolved, _) = process_overrides(
        &module,
        &info,
        Some((naga::ShaderStage::Compute, "main")),
        &values,
    )
    .map_err(|e| e.to_string())?;
    Ok(resolved.into_owned())
}

/// Specializes `source` with the constants `config` produces.
fn specialize(source: &str, config: WorkgroupConfig) -> Result<naga::Module, String> {
    let constants = config.pipeline_constants(&EscapeMangler).unwrap();
    specialize_raw(source, &constants, &[])
}

/// One linked constant name in `workgroup::context`, for deliberately invalid values.
fn context_constant(item: &str, value: f64) -> (String, f64) {
    (
        EscapeMangler.mangle(&"workgroup::context".parse().unwrap(), item),
        value,
    )
}

/// Names and byte sizes of the workgroup variables left after specialization,
/// sorted. `workgroup::scratch` variables use their short names.
fn workgroup_variables(module: &naga::Module) -> Vec<(String, u32)> {
    let scratch_module = "workgroup::scratch".parse().unwrap();
    let mut variables: Vec<_> = module
        .global_variables
        .iter()
        .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
        .map(|(_, variable)| {
            let name = variable.name.as_deref().unwrap();
            let item = match EscapeMangler.unmangle(name) {
                Some((path, item)) if path == scratch_module => item,
                Some((path, item)) => format!("{path}::{item}"),
                None => name.to_owned(),
            };
            (item, module.types[variable.ty].inner.size(module.to_ctx()))
        })
        .collect();
    variables.sort();
    variables
}

/// Bytes of the entry point's `buffer` array, which holds `WORKGROUP_SIZE` words.
fn buffer_bytes(module: &naga::Module) -> u32 {
    let (_, buffer) = module
        .global_variables
        .iter()
        .find(|(_, v)| v.name.as_deref() == Some("buffer"))
        .unwrap();
    module.types[buffer.ty].inner.size(module.to_ctx())
}

/// A scalar-mode entry point with a `WORKGROUP_SIZE`-word buffer and `body`.
fn scalar(body: &str) -> String {
    format!(
        "public import workgroup::context::{{WORKGROUP_SIZE, require_dimensional_config, require_power_of_two_workgroup, require_workgroup_config}};
        var<workgroup> buffer: array<u32, WORKGROUP_SIZE>;
        @compute @workgroup_size(WORKGROUP_SIZE)
        fn main(@builtin(local_invocation_index) lane: u32) {{
            buffer[lane] = lane;
            {body}
        }}"
    )
}

#[test]
fn scalar_sizes_and_missing_configuration() {
    let source = scalar("");
    for size in [1, 7, 32, 64, 127, 256] {
        let module = specialize(&source, WorkgroupConfig::linear(size)).unwrap();
        assert_eq!(module.entry_points[0].workgroup_size, [size, 1, 1]);
        assert_eq!(buffer_bytes(&module), size * 4);
    }
    assert!(specialize_raw(&source, &[], &[]).is_err());
    assert!(specialize_raw(&source, &[context_constant("WORKGROUP_SIZE", 0.0)], &[]).is_err());
}

#[test]
fn dimensional_sizes_derive_total() {
    let source =
        "public import workgroup::context::{WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z};
        import workgroup::context::{WORKGROUP_SIZE, require_dimensional_config};
        var<workgroup> buffer: array<u32, WORKGROUP_SIZE>;
        @compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
        fn main(@builtin(local_invocation_index) lane: u32) {
            require_dimensional_config();
            buffer[lane] = lane;
        }";
    for [x, y, z] in [[7, 1, 1], [16, 8, 1], [8, 4, 4]] {
        let config = WorkgroupConfig::dims(x, y, z);
        let module = specialize(source, config).unwrap();
        assert_eq!(module.entry_points[0].workgroup_size, [x, y, z]);
        assert_eq!(buffer_bytes(&module), x * y * z * 4);
        assert_eq!(config.total(), Ok(x * y * z));
    }
    // Y and Z default to one when only X is supplied.
    let module = specialize_raw(source, &[context_constant("WORKGROUP_SIZE_X", 5.0)], &[]).unwrap();
    assert_eq!(module.entry_points[0].workgroup_size, [5, 1, 1]);
    assert!(specialize_raw(source, &[], &[]).is_err());
}

// The host checks agree with the shader's: each configuration the shader
// rejects, the host rejects too, and each one it accepts, the host accepts.
#[test]
fn host_requirements_match_shader_requirements() {
    let dimensional = scalar("require_dimensional_config();");
    assert!(specialize(&dimensional, WorkgroupConfig::linear(64)).is_err());
    assert!(WorkgroupConfig::linear(64).require_dimensional().is_err());

    let power_of_two = scalar("require_power_of_two_workgroup();");
    for (size, valid) in [(64, true), (1, true), (7, false), (96, false)] {
        let config = WorkgroupConfig::linear(size);
        assert_eq!(specialize(&power_of_two, config).is_ok(), valid, "{size}");
        assert_eq!(config.require_power_of_two().is_ok(), valid, "{size}");
    }
}

#[test]
fn repeated_nested_and_conditional_requirements_are_pipeline_wide() {
    let source = format!(
        "{}
        fn helper() {{ require_power_of_two_workgroup(); }}",
        scalar(
            "helper(); for (var i = 0u; i < 2u; i++) { helper(); require_power_of_two_workgroup(); }"
        )
    );
    specialize(&source, WorkgroupConfig::linear(32)).unwrap();
    assert!(specialize(&source, WorkgroupConfig::linear(7)).is_err());
    let conditional = scalar("if lane > 1000u { require_power_of_two_workgroup(); }");
    assert!(specialize(&conditional, WorkgroupConfig::linear(7)).is_err());
    // Merely importing the helpers must not impose their preconditions.
    specialize(&scalar(""), WorkgroupConfig::linear(7)).unwrap();
}

#[test]
fn workgroup_requirement_checks_total_without_entry_point_constraint() {
    let source = "public import workgroup::context::{WORKGROUP_SIZE, WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z};
        import workgroup::context::require_workgroup_config;
        @compute @workgroup_size(1)
        fn main() { require_workgroup_config(); }";
    for size in [1, 7, 64] {
        specialize(source, WorkgroupConfig::linear(size)).unwrap();
    }
    specialize(source, WorkgroupConfig::dims(3, 5, 1)).unwrap();
    assert!(specialize_raw(source, &[], &[]).is_err());
    assert!(specialize_raw(source, &[context_constant("WORKGROUP_SIZE", 0.0)], &[]).is_err());
    let zero_y = [
        context_constant("WORKGROUP_SIZE_X", 8.0),
        context_constant("WORKGROUP_SIZE_Y", 0.0),
    ];
    assert!(specialize_raw(source, &zero_y, &[]).is_err());
    assert!(WorkgroupConfig::dims(8, 0, 1).validate().is_err());
    let unused = source.replace("require_workgroup_config();", "");
    specialize_raw(&unused, &[], &[]).unwrap();
}

#[test]
fn context_fields_follow_the_subgroup_feature() {
    let source = "public import workgroup::context::WORKGROUP_SIZE;
        import workgroup::context::WorkgroupContext;
        @group(0) @binding(0) var<storage, read_write> result: array<u32>;
        @compute @workgroup_size(WORKGROUP_SIZE)
        fn main(ctx: WorkgroupContext) {
            result[ctx.index] = ctx.index;
        }";
    for enabled in [false, true] {
        let features = [(SUBGROUPS_FEATURE, enabled)];
        let linked = link(source, &features);
        assert_eq!(linked.contains("@builtin(subgroup_id)"), enabled);
        assert_eq!(linked.contains("@builtin(num_subgroups)"), enabled);
        assert_eq!(linked.contains("@builtin(subgroup_size)"), enabled);
        let constants = WorkgroupConfig::linear(64)
            .pipeline_constants(&EscapeMangler)
            .unwrap();
        let module = specialize_raw(source, &constants, &features).unwrap();
        // No subgroup-size override exists in either mode.
        assert!(module.overrides.iter().all(|(_, value)| {
            !value
                .name
                .as_deref()
                .unwrap_or_default()
                .contains("subgroup")
        }));
    }
}

#[test]
fn entry_points_retain_only_used_pools() {
    let source = "public import workgroup::context::WORKGROUP_SIZE;
        public import workgroup::scratch::SCRATCH_SIZE;
        import workgroup::arena::allocation_ok;
        import workgroup::context::WorkgroupContext;
        import workgroup::scratch::{scratch, scratch_acquire, scratch_release};
        @compute @workgroup_size(WORKGROUP_SIZE)
        fn main(ctx: WorkgroupContext) {
            let region = scratch_acquire(WORKGROUP_SIZE, ctx);
            if allocation_ok(region) {
                scratch[region.first + ctx.index] = ctx.index;
                workgroupBarrier();
                scratch_release(region, ctx);
            }
        }";
    let config = WorkgroupConfig::linear(7);
    let module = specialize(source, config).unwrap();
    assert_eq!(
        workgroup_variables(&module),
        [
            ("scratch".to_owned(), 112),
            ("scratch_arena".to_owned(), 32)
        ]
    );
    assert!(!link(source, &[]).contains("atomic_scratch"));

    // A constant for the removed atomic pool is rejected, so it must only be
    // set for pools the shader uses.
    let with_atomic = config
        .with_atomic_scratch_words(64)
        .pipeline_constants(&EscapeMangler)
        .unwrap();
    assert!(specialize_raw(source, &with_atomic, &[]).is_err());
    let with_ordinary = config
        .with_scratch_words(64)
        .pipeline_constants(&EscapeMangler)
        .unwrap();
    let module = specialize_raw(source, &with_ordinary, &[]).unwrap();
    assert_eq!(workgroup_variables(&module)[0], ("scratch".to_owned(), 256));
}

#[test]
fn scratch_pool_sizes_are_independent_and_measured_in_words() {
    let source = "public import workgroup::context::WORKGROUP_SIZE;
        public import workgroup::scratch::{SCRATCH_SIZE, ATOMIC_SCRATCH_SIZE};
        import workgroup::scratch::{scratch, atomic_scratch};
        @group(0) @binding(0) var<storage, read_write> result: u32;
        @compute @workgroup_size(WORKGROUP_SIZE)
        fn main() { result = scratch[0] + atomicLoad(&atomic_scratch[0]); }";
    let defaults = specialize(source, WorkgroupConfig::linear(3)).unwrap();
    assert_eq!(
        workgroup_variables(&defaults),
        [
            ("atomic_scratch".to_owned(), 128),
            ("scratch".to_owned(), 48)
        ]
    );
    let custom = WorkgroupConfig::linear(3)
        .with_scratch_words(47)
        .with_atomic_scratch_words(19);
    assert_eq!(
        workgroup_variables(&specialize(source, custom).unwrap()),
        [
            ("atomic_scratch".to_owned(), 76),
            ("scratch".to_owned(), 188)
        ]
    );
}

// `scratch_storage_bytes` must equal what the linked shader actually declares
// for both pools and their allocators, each rounded up to 16 bytes.
#[test]
fn storage_estimate_matches_linked_shader() {
    let source = "public import workgroup::context::WORKGROUP_SIZE;
        public import workgroup::scratch::{SCRATCH_SIZE, ATOMIC_SCRATCH_SIZE};
        import workgroup::context::WorkgroupContext;
        import workgroup::scratch::{scratch, scratch_acquire, atomic_scratch, atomic_scratch_acquire};
        @group(0) @binding(0) var<storage, read_write> result: u32;
        @compute @workgroup_size(WORKGROUP_SIZE)
        fn main(ctx: WorkgroupContext) {
            let a = scratch_acquire(1u, ctx);
            let b = atomic_scratch_acquire(1u, ctx);
            result = scratch[a.first] + atomicLoad(&atomic_scratch[b.first]);
        }";
    for config in [
        WorkgroupConfig::linear(5),
        WorkgroupConfig::linear(128),
        WorkgroupConfig::linear(64)
            .with_scratch_words(3)
            .with_atomic_scratch_words(9),
    ] {
        let module = specialize(source, config).unwrap();
        let linked: u64 = workgroup_variables(&module)
            .iter()
            .map(|(_, bytes)| u64::from(bytes.div_ceil(16) * 16))
            .sum();
        let pools = Pools {
            ordinary: true,
            atomic: true,
        };
        assert_eq!(config.scratch_storage_bytes(pools), Ok(linked));
    }
}
