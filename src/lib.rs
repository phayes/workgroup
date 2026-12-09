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
//! - [`config`] validates workgroup and scratch memory sizes and prepares the
//!   constants used to configure the shader.
//! - [`exhaustion`] helps choose a larger capacity when a shader reports that
//!   it ran out of scratch memory.
//! - `wgpu`, available with the `wgpu` feature, checks GPU limits, reads scratch
//!   memory exhaustion reports, and configures subgroup support so smaller
//!   groups of GPU threads can cooperate.

pub mod config;
pub mod exhaustion;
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

/// The `workgroup` WESL package and its module tree.
pub mod workgroup {
    /// The `workgroup` WESL package. Add it to `wesl::CompileOptions::dependencies`,
    /// or register it with `add_package` on a `wesl` resolver.
    pub static PACKAGE: wesl::package::StaticPackage = wesl::package::StaticPackage {
        crate_name: "workgroup",
        root: &MODULE,
        dependencies: &[],
    };

    /// The package's root module, which only holds submodules.
    pub static MODULE: wesl::package::StaticPackageModule = wesl::package::StaticPackageModule {
        name: "workgroup",
        source: "",
        submodules: &[&context::MODULE, &arena::MODULE, &scratch::MODULE],
    };

    /// The WESL module `workgroup::context`.
    pub mod context {
        /// Source of the WESL module `workgroup::context`.
        pub static MODULE: wesl::package::StaticPackageModule =
            wesl::package::StaticPackageModule {
                name: "context",
                source: include_str!("../shaders/context.wesl"),
                submodules: &[],
            };
    }

    /// The WESL module `workgroup::arena`.
    pub mod arena {
        /// Source of the WESL module `workgroup::arena`.
        pub static MODULE: wesl::package::StaticPackageModule =
            wesl::package::StaticPackageModule {
                name: "arena",
                source: include_str!("../shaders/arena.wesl"),
                submodules: &[],
            };
    }

    /// The WESL module `workgroup::scratch`.
    pub mod scratch {
        /// Source of the WESL module `workgroup::scratch`.
        pub static MODULE: wesl::package::StaticPackageModule =
            wesl::package::StaticPackageModule {
                name: "scratch",
                source: include_str!("../shaders/scratch.wesl"),
                submodules: &[],
            };
    }
}
