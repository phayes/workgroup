# Host API

The `workgroup` crate's Rust API is for the host side of a pipeline that
links the WESL package. Run `cargo doc --all-features --open` for the full
reference; this page gives an overview.

| Item | Feature | What it does |
| --- | --- | --- |
| `workgroup::workgroup::PACKAGE` | — | The WESL package, for `wesl::CompileOptions::dependencies` or a `PackageResolver`. |
| `SUBGROUPS_FEATURE`, `POINTERS_FEATURE` | — | The WESL feature-flag names the package uses. |
| `config::WorkgroupConfig` | — | Workgroup size and scratch capacities; pipeline constants; requirement checks; storage estimate. |
| `dispatch::dispatch_size_1d`, `dispatch_invocation_count` | — | Dispatch sizing that agrees with the shader's `workgroup::dispatch`. |
| `exhaustion::next_capacity` | — | The capacity to retry with after an exhaustion report. |
| `wgpu::check_limits` | `wgpu` | Checks a configuration and storage size against `wgpu::Limits`. |
| `wgpu::ExhaustionReports` | `wgpu` | Report and readback buffers for the shader's `*_report_exhaustion` functions. |
| `wgpu::subgroups_supported`, `required_features` | `wgpu` | Subgroup support check and device features. |
| `scratch_check::ScratchChecker` | `scratch-check` | Verifies `@scratch` doc tags in a library built on the scratch pools. |

## WorkgroupConfig

```rust
use wesl::mangler::EscapeMangler;
use workgroup::config::{Pools, WorkgroupConfig};

let config = WorkgroupConfig::dims(16, 8, 1).with_scratch_words(1024);
config.require_power_of_two()?;              // as the shader's require_power_of_two_workgroup()
let constants = config.pipeline_constants(&EscapeMangler)?;
let bytes = config.scratch_storage_bytes(Pools { ordinary: true, atomic: false })?;
```

- `linear(total)` and `dims(x, y, z)` choose scalar or dimensional mode.
- `with_scratch_words` and `with_atomic_scratch_words` override the pool
  capacities, in 4-byte words. Unset capacities keep the shader's defaults:
  `4 * WORKGROUP_SIZE` and 32.
- `validate`, `require_dimensional` and `require_power_of_two` mirror the
  shader's `require_*` helpers.
- `pipeline_constants` returns `(linked name, value)` pairs. Scratch sizes are
  included only when set; set them only for pools the shader uses, because
  pipeline creation rejects constants for overrides that linking removed.
- `scratch_storage_bytes` counts the pools' arrays plus 16 bytes of allocator
  state per pool, each rounded up to 16 bytes.

## Dispatch sizing

`dispatch_size_1d(items, workgroup_size, max_per_dimension)` returns the
`[x, y, z]` workgroup counts the shader's `dispatch_size_1d` would return, or
`None` for a zero workgroup size or limit. `dispatch_invocation_count` returns
the exact total as a `u64`, where the shader version saturates at `u32::MAX`.

## Exhaustion and retry

`next_capacity(current, shortfall, max)` returns `current + shortfall`, or an
error if that exceeds `max`. Use it with the values `ExhaustionReports::read`
returns; see the [integration guide](integration.md#report-exhaustion-and-retry).

## Subgroups

`required_features(true)` returns `wgpu::Features::SUBGROUP`, which a device
needs for shaders linked with the `subgroups` feature on.
`subgroups_supported(&adapter)` tells you whether an adapter offers it.

## Scratch tag checking

See [writing libraries on the scratch pools](library-authors.md#check-your-scratch-tags).
