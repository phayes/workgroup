//! Workgroup-size overrides and builtin inputs for functions called by a compute shader.
//! This lets all wesl modules, both kernels and dependencies, agree on a single workgroup shape.
//!
//! For examples of configuring a pipeline and passing `WorkgroupContext`, see
//! [workgroup size and context](../integration.md).
//!
//! ## Configuration
//!
//! For a one-dimensional workgroup, use `@workgroup_size(WORKGROUP_SIZE)` and
//! supply the total at pipeline creation. For a shaped workgroup, use
//! `@workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)` and
//! supply X, plus Y and Z if needed. Y and Z default to one. Leave the total
//! unset in this configuration so it derives from the dimensions.
//!
//! The entry point and all libraries must import the same module instance.
//! Keep the entry-point dimensions consistent with these values. Expose
//! host-configurable overrides with `public import`, then use their linked WGSL
//! names in the host's pipeline constants. Rust WESL 0.6 mangles imported names.
//!
//! ## Requirement checks
//!
//! Call a `require_*` function where your algorithm needs its guarantee. If the
//! shader can reach the call, the requirement applies at pipeline creation,
//! even when the call is in a runtime branch. Checks in unused functions have
//! no effect. Repeated and nested checks are safe; valid checks have no
//! observable runtime effect and can be optimized away.
//!
//! A failed requirement produces a division-by-zero pipeline error. Never set
//! the internal `valid_*` overrides on the host; that bypasses the checks.
//! On the host, `WorkgroupConfig` validation (Rust or TypeScript) reports a zero
//! or overflowing total with a readable error before creation. Other
//! requirements, such as a power-of-two total, are checked only at pipeline
//! creation.
//!
//! ## Invocation context
//!
//! Use `WorkgroupContext` as an entry-point parameter and pass each invocation's
//! context unchanged into library calls. With `subgroups` off, it contains only
//! the local invocation index. With the flag on, it also carries subgroup
//! builtins. See [toolchain support](../compatibility.md#subgroups) for the device
//! and compiler requirements.

/// Builtin inputs for one invocation. Use this type as a compute entry-point
/// parameter, then pass the received context unchanged to library functions.
///
/// All linked modules must use the same `subgroups` feature setting. When it is
/// enabled, Naga (wgpu's shader compiler) requires workgroup dimensions Y and Z
/// to be one, for example `@workgroup_size(64, 1, 1)`. Subgroup size comes from
/// the GPU and needs no override.
///
/// If Metal reports an undeclared `index`, check for a helper parameter of that
/// name. Renaming it avoids a Naga name collision; see
/// [troubleshooting](../known_issues.md#metal-reports-an-undeclared-index).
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

/// The workgroup's X dimension. Supply a positive value for an entry point
/// using the dimension overrides. The zero default makes a missing X fail
/// pipeline creation.
public override WORKGROUP_SIZE_X: u32 = 0u;

/// The workgroup's Y dimension. Defaults to one when omitted.
public override WORKGROUP_SIZE_Y: u32 = 1u;

/// The workgroup's Z dimension. Defaults to one when omitted.
public override WORKGROUP_SIZE_Z: u32 = 1u;

/// The total invocations in a workgroup. Set this directly for an entry point
/// using `@workgroup_size(WORKGROUP_SIZE)`. When configuring dimensions, leave
/// it unset so the total follows X × Y × Z.
public override WORKGROUP_SIZE: u32 = WORKGROUP_SIZE_X * WORKGROUP_SIZE_Y * WORKGROUP_SIZE_Z;

// Internal validation values. Keep division in override initializers: Naga 30
// does not reject division by zero in the equivalent function-body expression.
// The host must never set these overrides; doing so bypasses the requirements.
// Unreferenced requirements are removed by the linker.
override _valid_workgroup: u32 = 1u / u32(WORKGROUP_SIZE > 0u);
override _valid_dimensions: u32 = 1u / u32(WORKGROUP_SIZE_X > 0u);
override _valid_power_of_two_workgroup: u32 = 1u
    / u32(WORKGROUP_SIZE > 0u && (WORKGROUP_SIZE & (WORKGROUP_SIZE - 1u)) == 0u);

/// Checks that `WORKGROUP_SIZE` is positive, in either configuration mode.
/// Use it when your function needs a positive total, including when the entry
/// point does not reference the shared total in its attributes.
///
/// If the shader can reach this call, a zero total fails pipeline creation.
public fn require_workgroup_config() {
    _ = _valid_workgroup;
}

/// Checks that `WORKGROUP_SIZE_X` is positive. Call this in functions that
/// need the X/Y/Z configuration values, including internal helpers.
///
/// If the shader can reach this call, scalar-only configuration fails pipeline
/// creation because it leaves X at zero.
public fn require_dimensional_config() {
    _ = _valid_dimensions;
}

/// Checks that `WORKGROUP_SIZE` is positive and a power of two. Works with
/// either a directly supplied total or one derived from dimensions.
///
/// If the shader can reach this call, an incompatible total fails pipeline creation.
public fn require_power_of_two_workgroup() {
    _ = _valid_power_of_two_workgroup;
}
