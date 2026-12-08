# `workgroup::dispatch`

Helpers for spreading a one-dimensional list of items across a compute
dispatch: choose workgroup counts, give each invocation an item index, or let a
fixed number of invocations loop over a larger job. The module's doc comment
has worked examples, including indirect dispatch and 2D or 3D grids.

## Functions

| Function | Meaning |
| --- | --- |
| `dispatch_size_1d(item_count, workgroup_size, max_per_dimension)` | Workgroup counts `vec3u(x, y, z)` that cover every item, spilling into Y and Z when X would exceed the limit. Zero items give `vec3u(0u)`. |
| `linear_invocation_index(workgroup_id, num_workgroups, local_index, workgroup_size)` | The calling invocation's item index: workgroups ordered X, then Y, then Z, each taking the next `workgroup_size` items. Saturates at `4294967295`. |
| `dispatch_invocation_count(num_workgroups, workgroup_size)` | Total invocations in the dispatch, saturating at `4294967295`. Use it as a grid-stride step. |
| `grid_stride_next(current, stride, count)` | The next index of a grid-stride loop, or `count` when the loop is done. Never wraps. |

Spilling into Y and Z can add extra workgroups, so always check
`index < item_count` before touching an item. The host function
`workgroup::dispatch::dispatch_size_1d` returns the same counts as the shader's.
