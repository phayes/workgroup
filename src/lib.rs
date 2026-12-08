//! Shared workgroup configuration, scratch memory and dispatch helpers for WESL
//! compute shaders, plus the host-side helpers that go with them.
//!
//! The WESL package is [`workgroup::PACKAGE`]. Register it with a `wesl`
//! compiler and import its modules as `workgroup::context`, `workgroup::arena`,
//! `workgroup::scratch` and `workgroup::dispatch`:
//!
//! ```
//! let mut options = wesl::CompileOptions::default();
//! options.dependencies.push(&workgroup::workgroup::PACKAGE);
//! ```
//!
//! On the host side:
//!
//! - [`config`] turns workgroup and scratch sizes into pipeline constants and
//!   checks the same requirements as the shader's `require_*` helpers.
//! - [`dispatch`] sizes dispatches with the same results as the shader's
//!   `workgroup::dispatch` functions.
//! - [`exhaustion`] picks a larger scratch capacity after an exhaustion report.
//! - `wgpu` (feature `wgpu`) checks device limits, reads exhaustion reports back
//!   and sets up subgroups.
//! - `scratch_check` (feature `scratch-check`) verifies the `@scratch` tags of a
//!   library built on the scratch pools.

pub mod config;
pub mod dispatch;
pub mod exhaustion;
#[cfg(feature = "scratch-check")]
pub mod scratch_check;
#[cfg(feature = "wgpu")]
pub mod wgpu;

/// The WESL feature flag that selects subgroup code paths, as in
/// `options.features.set(SUBGROUPS_FEATURE, true)`.
///
/// Set it consistently for the whole linked shader. It selects code at link time
/// and does not detect hardware: the device must also support subgroups.
pub const SUBGROUPS_FEATURE: &str = "subgroups";

/// The WESL feature flag that enables functions taking pointers to storage, such
/// as `scratch_report_exhaustion`. It needs a Naga that supports WGSL's
/// `unrestricted_pointer_parameters` language feature.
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
        submodules: &[
            &context::MODULE,
            &arena::MODULE,
            &scratch::MODULE,
            &dispatch::MODULE,
            &internal::MODULE,
        ],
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

    /// The WESL module `workgroup::dispatch`.
    pub mod dispatch {
        /// Source of the WESL module `workgroup::dispatch`.
        pub static MODULE: wesl::package::StaticPackageModule =
            wesl::package::StaticPackageModule {
                name: "dispatch",
                source: include_str!("../shaders/dispatch.wesl"),
                submodules: &[],
            };
    }

    /// Internal helpers used by the other modules. Not part of the supported API.
    pub mod internal {
        /// The `workgroup::internal` module, which only holds submodules.
        pub static MODULE: wesl::package::StaticPackageModule =
            wesl::package::StaticPackageModule {
                name: "internal",
                source: "",
                submodules: &[&integer::MODULE],
            };

        /// The WESL module `workgroup::internal::integer`.
        pub mod integer {
            /// Source of the WESL module `workgroup::internal::integer`.
            pub static MODULE: wesl::package::StaticPackageModule =
                wesl::package::StaticPackageModule {
                    name: "integer",
                    source: include_str!("../shaders/internal/integer.wesl"),
                    submodules: &[],
                };
        }
    }
}
