//! Shared pipeline configuration and invocation context for compute shaders.
//!
//! Import from `workgroup::context` so your entry point and the libraries it
//! calls agree on one configuration.
//!
//! Choose one workgroup mode when creating the pipeline:
//! - Scalar: use `@workgroup_size(WORKGROUP_SIZE)` and supply `WORKGROUP_SIZE`.
//!   For example, `128` selects a one-dimensional workgroup of 128 invocations.
//! - Dimensional: use `@workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y,`
//!   `WORKGROUP_SIZE_Z)`, supply `X`, and optionally supply `Y` and `Z` (default: `1`).
//!   `WORKGROUP_SIZE` is then derived as `X * Y * Z`; do not also override it.
//!   For example, `X = 16` and `Y = 8` gives 128 invocations.
//!
//! `X` defaults to zero so missing workgroup configuration fails pipeline creation
//! when the entry point uses these dimensions. Scalar mode leaves `X` at zero;
//! libraries that need dimensional metadata must require dimensional mode.
//! All imports must resolve to the same module instance, and the host must keep
//! the entry point's dimensions consistent with the chosen configuration mode.
//!
//! Call `require_workgroup_config()`, `require_dimensional_config()`,
//! `require_power_of_two_workgroup()` in any function that needs the corresponding
//! guarantee. A reachable call makes the requirement apply at pipeline creation,
//! even inside a runtime branch. Unused helpers impose no requirements. Repeated
//! calls are safe; valid checks have no observable runtime effect and are
//! expected to be optimized away.
//!
//! Re-export host-configurable values from the entry point with `public import`.
//! WESL 0.6 still mangles imported override names, so host pipeline constants must
//! use the actual linked names. Never supply the internal `valid_*` overrides:
//! overriding them bypasses the requirement checks.
//!
//! Pipeline configuration values are fixed at pipeline creation.
//! `WorkgroupContext` instead receives runtime builtins: use `main(ctx: WorkgroupContext)`
//! and pass `ctx` to collectives. Its `index` member is `local_invocation_index`; with
//! `subgroups` enabled it also contains `subgroup_id`, `num_subgroups` and
//! `subgroup_size`. These values
//! describe actual execution and require no subgroup-size override. The current
//! Naga toolchain supports subgroup contexts only for one-dimensional workgroups.
//! See the integration guide in this package's book for a walkthrough.

/// Runtime compute inputs shared by entry points and workgroup collectives.
/// Use as an entry-point parameter so the implementation supplies the builtins,
/// then pass it unchanged to collectives. All callers must use the same WESL
/// `subgroups` feature setting. With `subgroups` enabled, the current Naga toolchain
/// requires a one-dimensional workgroup. No subgroup-size override is needed.
/// Naga's Metal backend can emit an undeclared `index` when another function's
/// parameter collides with this struct's `index` builtin. Rename that parameter
/// to avoid the collision; see "Naga Metal workgroup initialization name collision"
/// in this package's known issues.
public struct WorkgroupContext {
    /// This invocation's index within its workgroup, from `0` to `WORKGROUP_SIZE - 1`.
    @builtin(local_invocation_index) index: u32,

    /// Index of this invocation's subgroup, from `0` to `num_subgroups - 1`.
    /// Present only with the `subgroups` feature.
    @if(subgroups)
    @builtin(subgroup_id) subgroup_id: u32,

    /// Number of subgroups in this invocation's workgroup.
    /// Present only with the `subgroups` feature.
    @if(subgroups)
    @builtin(num_subgroups) num_subgroups: u32,

    /// Number of invocations in each subgroup: a [power of two](https://en.wikipedia.org/wiki/Power_of_two) from 4 to 128, the
    /// same for every invocation in the dispatch. The last subgroup of a workgroup
    /// may have fewer active invocations. Present only with the `subgroups` feature.
    @if(subgroups)
    @builtin(subgroup_size) subgroup_size: u32,
}

/// Workgroup width in dimensional mode. The host must supply a positive value.
/// The zero default deliberately rejects missing dimensional configuration.
public override WORKGROUP_SIZE_X: u32 = 0u;

/// Workgroup height in dimensional mode. Defaults to one.
public override WORKGROUP_SIZE_Y: u32 = 1u;

/// Workgroup depth in dimensional mode. Defaults to one.
public override WORKGROUP_SIZE_Z: u32 = 1u;

/// Total invocations per workgroup. Supply this directly in scalar mode.
/// In dimensional mode, leave it unset so it derives the total from `X`, `Y` and `Z`.
public override WORKGROUP_SIZE: u32 = WORKGROUP_SIZE_X * WORKGROUP_SIZE_Y * WORKGROUP_SIZE_Z;

// Internal validation values. Keep division in override initializers: Naga 30
// does not reject division by zero in the equivalent function-body expression.
// The host must never set these overrides; doing so bypasses the requirements.
// Unreferenced requirements are removed by the linker.
override valid_workgroup: u32 = 1u / u32(WORKGROUP_SIZE > 0u);
override valid_dimensions: u32 = 1u / u32(WORKGROUP_SIZE_X > 0u);
override valid_power_of_two_workgroup: u32 = 1u
    / u32(WORKGROUP_SIZE > 0u && (WORKGROUP_SIZE & (WORKGROUP_SIZE - 1u)) == 0u);

/// Require a positive `WORKGROUP_SIZE`, in either configuration mode.
/// A reachable call rejects missing or zero configuration at pipeline creation,
/// even when the entry point does not use `WORKGROUP_SIZE` in its attributes.
public fn require_workgroup_config() {
    _ = valid_workgroup;
}

/// Require dimensional configuration: `WORKGROUP_SIZE_X` must be positive.
/// Call in any function that needs `X`/`Y`/`Z` metadata, including internal helpers.
/// A reachable call rejects scalar-only configuration at pipeline creation.
public fn require_dimensional_config() {
    _ = valid_dimensions;
}

/// Require a positive power-of-two `WORKGROUP_SIZE`, in either configuration mode.
/// A reachable call rejects an incompatible total at pipeline creation.
public fn require_power_of_two_workgroup() {
    _ = valid_power_of_two_workgroup;
}
