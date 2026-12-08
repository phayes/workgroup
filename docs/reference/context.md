# `workgroup::context`

Shared pipeline configuration and the per-invocation context. See the
[integration guide](../integration.md) for how to use it.

## Pipeline overrides

| Override | Default | Meaning |
| --- | --- | --- |
| `WORKGROUP_SIZE_X` | `0` | X dimension in dimensional mode. Zero makes missing configuration fail pipeline creation. |
| `WORKGROUP_SIZE_Y` | `1` | Y dimension in dimensional mode. |
| `WORKGROUP_SIZE_Z` | `1` | Z dimension in dimensional mode. |
| `WORKGROUP_SIZE` | `X * Y * Z` | Total invocations. Set it directly in scalar mode; leave it unset in dimensional mode. |

Never set the module's internal `valid_*` overrides: they implement the
requirement checks.

## Struct

**`WorkgroupContext`**: use it as a compute entry-point parameter and pass it
unchanged to library functions.

| Field | Present | Meaning |
| --- | --- | --- |
| `index` | always | `local_invocation_index`, from `0` to `WORKGROUP_SIZE - 1`. |
| `subgroup_id` | `subgroups` on | This invocation's subgroup, from `0` to `num_subgroups - 1`. |
| `num_subgroups` | `subgroups` on | Subgroups in the workgroup. |
| `subgroup_size` | `subgroups` on | A power of two from 4 to 128, the same across the dispatch. |

Every caller must link with the same `subgroups` setting. With `subgroups` on,
the pinned Naga toolchain needs a one-dimensional workgroup.

## Functions

| Function | Requires at pipeline creation |
| --- | --- |
| `require_workgroup_config()` | A positive total, in either mode. |
| `require_dimensional_config()` | Dimensional mode with a positive X. |
| `require_power_of_two_workgroup()` | A positive, power-of-two total. |

A reachable call applies its requirement to the whole pipeline, even inside a
runtime branch; unused helpers impose nothing. Valid checks have no runtime
effect.
