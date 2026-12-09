//! Configure groups of GPU threads and share temporary (scratch) memory
//! across WESL compute-shader libraries.
//! Rust helpers let your application configure and run those shaders.
//!
//! Add [`workgroup::PACKAGE`] to your `wesl` compiler's dependencies, then
//! import its shader modules as `workgroup::context`, `workgroup::arena`,
//! and `workgroup::scratch`:
//!
//! ```
//! let mut options = wesl::CompileOptions::default();
//! options.dependencies.push(&workgroup::workgroup::PACKAGE);
//! ```
//!
//! In your Rust application:
//!
//! - [`config`] sets workgroup size and scratch memory capacity, checks the
//!   workgroup total, and prepares constants for pipeline creation. It also
//!   estimates how much workgroup storage the scratch buffers need.
//! - `wgpu`, available with the `wgpu` feature, reads GPU reports of failed
//!   scratch allocations to help your application choose a larger capacity
//!   and retry.

pub mod config;
#[cfg(test)]
mod tests;
#[cfg(feature = "wgpu")]
pub mod wgpu;

/// The WESL feature flag that selects subgroup code paths, as in
/// `options.features.set(SUBGROUPS_FEATURE, true)`.
///
/// Set it consistently for the whole linked shader. It selects code at link time
/// and requires subgroup support on the device.
pub const SUBGROUPS_FEATURE: &str = "subgroups";

/// The WESL feature flag that enables every function in `workgroup::scratch` and
/// `workgroup::arena`. Set it when a shader uses either module. It needs a Naga
/// that supports WGSL's `unrestricted_pointer_parameters` language feature.
pub const POINTERS_FEATURE: &str = "unrestricted_pointer_parameters";

wesl_core::wesl_pkg!(
    /// Bundled shaders for workgroup configuration and shared scratch memory.
    ///
    /// Add `PACKAGE` to `wesl::CompileOptions::dependencies` to make these
    /// shaders available for import. Each shader has a matching Rust module
    /// with a `MODULE` static containing its source.
    pub workgroup
);
