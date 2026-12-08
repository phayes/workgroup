//! Distribute a one-dimensional list of items across a compute dispatch.
//!
//! Use `workgroup::dispatch` to choose workgroup counts, give each invocation a
//! linear item index, or let a fixed number of invocations loop over a larger
//! job. The helpers calculate sizes and indices; your application supplies the
//! buffers and submits the dispatch.
//!
//! ### Choose how to process the items
//!
//! For independent work on a list, choose one of these patterns:
//!
//! - **One item per invocation.** Launch enough workgroups to cover the list,
//!   then use `linear_invocation_index` to find each invocation's item. If a
//!   preceding GPU pass produces the item count, use `dispatch_size_1d` to
//!   prepare an indirect dispatch.
//! - **Several items per invocation.** Launch a nonempty dispatch of a size you
//!   choose, then use `dispatch_invocation_count` and `grid_stride_next` to loop
//!   over the whole list. This is useful when you want to limit the number of
//!   workgroups independently of the number of items.
//!
//! For images or volumes where each invocation handles a grid coordinate, see
//! [Process a 2D or 3D grid](#process-a-2d-or-3d-grid) below.
//!
//! ### Process one item per invocation
//!
//! A dispatch size counts **workgroups**. The entry point's `@workgroup_size`
//! sets the number of **invocations in each workgroup**. For example, 1,000
//! items with 128 invocations per workgroup need 8 workgroups. That launches
//! 1,024 invocations, so the last 24 must skip their work.
//!
//! This shader doubles the first `item_count` elements of `items`. Bind a buffer
//! with at least that many elements, and keep `item_count` unchanged during the
//! dispatch. Set `WORKGROUP_SIZE` when creating the pipeline; with a value of
//! 128 and an item count of 1,000, dispatch `(8, 1, 1)` workgroups.
//!
//! ```wesl
//! public import workgroup::context::WORKGROUP_SIZE;
//! import workgroup::dispatch::linear_invocation_index;
//!
//! @group(0) @binding(0) var<storage, read_write> items: array<u32>;
//! @group(0) @binding(1) var<storage, read> item_count: u32;
//!
//! @compute @workgroup_size(WORKGROUP_SIZE)
//! fn process(
//!     @builtin(workgroup_id) workgroup_id: vec3u,
//!     @builtin(num_workgroups) num_workgroups: vec3u,
//!     @builtin(local_invocation_index) local_index: u32,
//! ) {
//!     let i = linear_invocation_index(workgroup_id, num_workgroups, local_index, WORKGROUP_SIZE);
//!     if i < item_count {
//!         items[i] = items[i] * 2u;
//!     }
//! }
//! ```
//!
//! `linear_invocation_index` gives each workgroup a consecutive block of items.
//! It orders workgroups along `x` first, then `y`, then `z`; within each block,
//! items follow `local_invocation_index`. This also works when a large list
//! needs workgroups on more than one dispatch axis. Using only
//! `global_invocation_id.x` in that case would repeat indices across rows.
//!
//! Pass the entry point's total invocations per workgroup as `workgroup_size`.
//! The examples use the shared `WORKGROUP_SIZE` override from
//! `workgroup::context`; a fixed size works too. For a workgroup shaped `(8, 8,
//! 1)`, pass `64`, not `8`. See [workgroup integration](../workgroup.md) for
//! configuring the shared overrides.
//!
//! ### Let the GPU size an indirect dispatch
//!
//! When an earlier pass produces `item_count`, the GPU can calculate the next
//! dispatch's dimensions without a CPU readback. `dispatch_size_1d` rounds the
//! item count up to whole workgroups and returns their counts as `vec3u(x, y,
//! z)`. It fills `x` first, spilling into `y` and then `z` when necessary.
//! Those extra dimensions still describe one linear list of items.
//!
//! Add this sizing entry point and binding to the preceding example:
//!
//! ```wesl
//! import workgroup::dispatch::dispatch_size_1d;
//!
//! @group(0) @binding(2) var<storage, read_write> indirect_args: array<u32, 3>;
//!
//! @compute @workgroup_size(1)
//! fn size_dispatch() {
//!     let groups = dispatch_size_1d(item_count, WORKGROUP_SIZE, 65535u);
//!     indirect_args[0] = groups.x;
//!     indirect_args[1] = groups.y;
//!     indirect_args[2] = groups.z;
//! }
//! ```
//!
//! The final argument is the maximum number of workgroups allowed on each
//! dispatch axis. The example uses `65535`; use a positive value supported by
//! your device. `WORKGROUP_SIZE` here is the size of the later `process`
//! workgroup, even though `size_dispatch` itself runs with one invocation.
//!
//! On the host:
//!
//! 1. Create both pipelines with the same `WORKGROUP_SIZE` value.
//! 2. Allocate the indirect arguments as three consecutive `u32` words: `x`,
//!    `y`, and `z` at byte offsets 0, 4, and 8. Give the buffer both storage and
//!    indirect usage, such as `STORAGE | INDIRECT` in WebGPU or wgpu.
//! 3. Run the pass that writes `item_count`, then dispatch `size_dispatch` with
//!    `(1, 1, 1)` workgroups. Order these dispatches so the sizing pass reads the
//!    completed count.
//! 4. Dispatch `process` indirectly from byte offset 0 of the arguments buffer,
//!    after the sizing pass's writes are available. In WebGPU this is
//!    `dispatchWorkgroupsIndirect(indirectBuffer, 0)`; in wgpu it is
//!    `dispatch_workgroups_indirect(&indirect_buffer, 0)`.
//!
//! Keep the bounds check in `process`: rounding can add both extra invocations
//! in the final workgroup and extra workgroups when the count spills onto
//! another axis. An item count of zero produces `vec3u(0u)`, so the indirect
//! dispatch launches nothing.
//!
//! ### Process a list with a grid-stride loop
//!
//! A grid-stride loop lets the dispatch size stay fixed as the list grows.
//! Each invocation starts at its linear index, then advances by the total
//! number of invocations in the dispatch. With 256 invocations, for example,
//! invocation 3 processes items 3, 259, 515, and so on until it reaches the end.
//!
//! This is a separate, complete shader. It doubles every element in the bound
//! `items` array. Choose a positive `WORKGROUP_SIZE` and launch any nonzero
//! number of workgroups within your device's limits.
//!
//! ```wesl
//! public import workgroup::context::WORKGROUP_SIZE;
//! import workgroup::dispatch::{
//!     dispatch_invocation_count,
//!     grid_stride_next,
//!     linear_invocation_index
//! };
//!
//! @group(0) @binding(0) var<storage, read_write> items: array<u32>;
//!
//! @compute @workgroup_size(WORKGROUP_SIZE)
//! fn process_all(
//!     @builtin(workgroup_id) workgroup_id: vec3u,
//!     @builtin(num_workgroups) num_workgroups: vec3u,
//!     @builtin(local_invocation_index) local_index: u32,
//! ) {
//!     let count = arrayLength(&items);
//!     let stride = dispatch_invocation_count(num_workgroups, WORKGROUP_SIZE);
//!     var i = linear_invocation_index(workgroup_id, num_workgroups, local_index, WORKGROUP_SIZE);
//!     for (; i < count; i = grid_stride_next(i, stride, count)) {
//!         items[i] = items[i] * 2u;
//!     }
//! }
//! ```
//!
//! The three helpers work together: `linear_invocation_index` chooses the first
//! item, `dispatch_invocation_count` gives the stride, and `grid_stride_next`
//! advances to the next item or returns `count` to end the loop. Together they
//! visit every item exactly once, even when there are fewer invocations than
//! items. Invocations whose starting index is already at or beyond `count` do
//! no work.
//!
//! Use `grid_stride_next` instead of an unchecked `i += stride`: near the end
//! of the `u32` range, ordinary addition can wrap to a small index and keep the
//! loop running. The stride must be positive; a zero stride never advances an
//! in-range index.
//!
//! ### Handle bounds and collective participation
//!
//! Both patterns require a check before accessing an item. A one-item dispatch
//! uses `i < item_count`; the grid-stride loop uses `i < count` as its loop
//! condition. The count must describe valid elements in the buffers you access.
//!
//! These examples do independent work. If you add a workgroup collective or a
//! barrier, every invocation in the workgroup must reach it in uniform control
//! flow. Keep it outside the per-item bounds check and the grid-stride loop,
//! whose iteration counts can differ between invocations. For a reduction over
//! a partially filled workgroup, load only valid items, supply the reduction's
//! neutral value for unused invocations, and have every invocation call it.
//!
//! ### Respect size limits
//!
//! The helpers accept item counts up to `4294967295`. Indices and invocation
//! counts that exceed that value saturate instead of wrapping. The bounds
//! checks above reject saturated indices, and grid-stride iteration still
//! terminates. This arithmetic support does not remove device limits on buffer
//! sizes, workgroup sizes, or dispatch dimensions.
//!
//! `dispatch_size_1d` requires positive `workgroup_size` and
//! `max_per_dimension`. It always keeps `x` and `y` within that dimension limit.
//! If you supply a limit below `1626`, a sufficiently large job can require a
//! `z` count above the limit. Check the returned `z` before launching; if it is
//! too large, use a legal nonempty dispatch with the grid-stride pattern.
//!
//! ### Process a 2D or 3D grid
//!
//! For an image or volume, size the dispatch independently along each data axis
//! and use the `global_invocation_id` builtin as the item coordinate. For
//! example, a 100 by 50 image with `(8, 8, 1)` workgroups needs `(13, 7, 1)`
//! workgroups: the ceiling of each data size divided by the matching workgroup
//! dimension.
//!
//! Before accessing an item, check `all(global_invocation_id.xy < item_dims)`
//! in 2D or `all(global_invocation_id < item_dims)` in 3D. If the grid lives in
//! a flat buffer, convert a valid coordinate to its buffer index, for example
//! `y * width + x` in 2D.
//!
//! Check the coordinates before flattening. In the 100-wide image, a padding
//! coordinate `(100, 0)` flattens to index 100, the same index as the valid
//! coordinate `(0, 1)`. A linear bounds check alone would accept both and let
//! two invocations access the same item.

import workgroup::internal::integer::{div_ceil_u32, saturating_add_u32, saturating_mul_u32};

/// Returns workgroup counts `vec3u(x, y, z)` that give each of `item_count`
/// items its own invocation.
///
/// - `workgroup_size`: invocations per workgroup, normally `WORKGROUP_SIZE`.
///   Must be positive.
/// - `max_per_dimension`: the device's limit on workgroups per dimension, such
///   as WebGPU's default `65535`. Must be positive.
///
/// Results:
///
/// - An `item_count` of `0` returns `vec3u(0u)`, which launches nothing.
/// - The job needs `ceil(item_count / workgroup_size)` workgroups. When that
///   count fits on one axis, the result is `vec3u(count, 1u, 1u)`.
/// - Counts that don't fit in `x` spill into `y`, then `z`. This can add extra
///   workgroups: fewer than `x` when `z == 1`, fewer than `x * y` otherwise.
///   Find each invocation's item with `linear_invocation_index` and skip
///   indices at or above `item_count`.
/// - `x` and `y` never exceed `max_per_dimension`. `z` can, but only when
///   `max_per_dimension` is below `1626`; check `z` before dispatching then.
/// - Every `item_count` works, up to `4294967295`, without overflow.
@must_use
public fn dispatch_size_1d(item_count: u32, workgroup_size: u32, max_per_dimension: u32) -> vec3u {
    let groups = div_ceil_u32(item_count, workgroup_size);
    if groups == 0u {
        return vec3u(0u);
    }

    // Fill `x`, then `y`, then `z` without overflowing a product of limits.
    let x = min(groups, max_per_dimension);
    let rows = div_ceil_u32(groups, x);
    let y = min(rows, max_per_dimension);
    return vec3u(x, y, div_ceil_u32(rows, y));
}

/// Returns the item index of the calling invocation. Each workgroup takes the
/// next `workgroup_size` items, with workgroups ordered `x` fastest, then `y`,
/// then `z`. Within a workgroup, indices follow `local_index`.
///
/// - `workgroup_id`, `num_workgroups`: the builtins of the same names; requires
///   `workgroup_id < num_workgroups` on every axis.
/// - `local_index`: the `local_invocation_index` builtin, or `ctx.index` from
///   `WorkgroupContext`; requires `local_index < workgroup_size`.
/// - `workgroup_size`: invocations per workgroup, normally `WORKGROUP_SIZE`.
///
/// Works for any workgroup shape. The builtins satisfy these bounds when
/// `workgroup_size` matches the entry point's total invocations per workgroup.
///
/// In a dispatch sized by `dispatch_size_1d`, every item below `item_count`
/// gets exactly one invocation; check `index < item_count` before using it. An
/// index above `4294967295` returns `4294967295`, which that check rejects, so
/// extra invocations never land on a real item.
@must_use
public fn linear_invocation_index(
    workgroup_id: vec3u,
    num_workgroups: vec3u,
    local_index: u32,
    workgroup_size: u32,
) -> u32 {
    // Flatten the workgroup position and lane, saturating instead of wrapping.
    let slab = saturating_add_u32(
            workgroup_id.y,
            saturating_mul_u32(num_workgroups.y, workgroup_id.z),
        );
    let group = saturating_add_u32(workgroup_id.x, saturating_mul_u32(num_workgroups.x, slab));
    return saturating_add_u32(saturating_mul_u32(group, workgroup_size), local_index);
}

/// Returns the total number of invocations in the dispatch, for use as the
/// `stride` of `grid_stride_next`.
///
/// - `num_workgroups`: the builtin of the same name.
/// - `workgroup_size`: invocations per workgroup, normally `WORKGROUP_SIZE`.
///
/// Returns `0` if any count is zero. A total above
/// `4294967295` returns `4294967295`; a grid-stride loop starting at
/// `linear_invocation_index` with that stride still visits every item exactly once.
@must_use public fn dispatch_invocation_count(num_workgroups: vec3u, workgroup_size: u32) -> u32 {
    let groups = saturating_mul_u32(
            saturating_mul_u32(num_workgroups.x, num_workgroups.y),
            num_workgroups.z,
        );
    return saturating_mul_u32(groups, workgroup_size);
}

/// Returns the next index of a grid-stride loop over `count` items:
/// `current + stride` if that is below `count`, otherwise `count`.
///
/// Use as the update of a loop that runs while `current < count`, with a positive
/// `stride` from `dispatch_invocation_count`. It never wraps past `4294967295`
/// back to a small index, so a positive stride always ends the loop.
///
/// Edge cases:
///
/// - A `current` at or beyond `count` returns `count`.
/// - A `stride` of `0` leaves `current` unchanged while `current < count`, so the
///   loop never ends.
@must_use public fn grid_stride_next(current: u32, stride: u32, count: u32) -> u32 {
    // Check the remaining distance so a wrapped sum is never chosen.
    let in_range = current < count && stride < count - current;
    return select(count, current + stride, in_range);
}
