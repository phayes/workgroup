import workgroup::context::WORKGROUP_SIZE;
import workgroup::dispatch::{
    dispatch_invocation_count,
    dispatch_size_1d,
    grid_stride_next,
    linear_invocation_index
};

// Returns `vec2u(n / d, n % d)` for a nonzero `d` by binary long division. It
// uses only shifts, comparisons and subtraction, so it does not share any
// arithmetic with the `/` and `%` results it is compared with.
fn long_division(n: u32, d: u32) -> vec2u {
    var quotient = 0u;
    var remainder = 0u;
    for (var bit = 31i; bit >= 0i; bit--) {
        // Bring down the next bit of `n`. A bit shifted out of `remainder`
        // means it already exceeds any 32-bit divisor.
        let carry = remainder >> 31u;
        remainder = (remainder << 1u) | ((n >> u32(bit)) & 1u);
        if carry != 0u || remainder >= d {
            remainder -= d;
            quotient |= 1u << u32(bit);
        }
    }
    return vec2u(quotient, remainder);
}

// Returns `ceil(n / d)` for a nonzero `d`, from `long_division`.
fn long_div_ceil(n: u32, d: u32) -> u32 {
    let split = long_division(n, d);
    return split.x + min(split.y, 1u);
}

// A constant `item_count` with `workgroup_size`, then `max_per_dimension`,
// known only at run time. With a small limit `d`, the counts spill into `y`
// and `z`: `x = d`, `y = d` and `z = ceil(ceil(count / d) / d)`.
@expects(vec2<bool>(true))
fn test_dispatch_size_1d_constant_2147483649_by_lane(lane: u32) -> vec2<bool> {
    let d = lane + 1u;
    let by_size = all(dispatch_size_1d(2147483649u, d, 4294967295u) == vec3u(long_div_ceil(2147483649u, d), 1u, 1u));
    let rows = long_div_ceil(2147483649u, d);
    let by_limit = all(dispatch_size_1d(2147483649u, 1u, d) == vec3u(d, d, long_div_ceil(rows, d)));
    return vec2(by_size, by_limit);
}

// A constant `item_count` with `workgroup_size`, then `max_per_dimension`,
// known only at run time. With a small limit `d`, the counts spill into `y`
// and `z`: `x = d`, `y = d` and `z = ceil(ceil(count / d) / d)`.
@expects(vec2<bool>(true))
fn test_dispatch_size_1d_constant_4294967168_by_lane(lane: u32) -> vec2<bool> {
    let d = lane + 1u;
    let by_size = all(dispatch_size_1d(4294967168u, d, 4294967295u) == vec3u(long_div_ceil(4294967168u, d), 1u, 1u));
    let rows = long_div_ceil(4294967168u, d);
    let by_limit = all(dispatch_size_1d(4294967168u, 1u, d) == vec3u(d, d, long_div_ceil(rows, d)));
    return vec2(by_size, by_limit);
}

// A constant `item_count` with `workgroup_size`, then `max_per_dimension`,
// known only at run time. With a small limit `d`, the counts spill into `y`
// and `z`: `x = d`, `y = d` and `z = ceil(ceil(count / d) / d)`.
@expects(vec2<bool>(true))
fn test_dispatch_size_1d_constant_4294967291_by_lane(lane: u32) -> vec2<bool> {
    let d = lane + 1u;
    let by_size = all(dispatch_size_1d(4294967291u, d, 4294967295u) == vec3u(long_div_ceil(4294967291u, d), 1u, 1u));
    let rows = long_div_ceil(4294967291u, d);
    let by_limit = all(dispatch_size_1d(4294967291u, 1u, d) == vec3u(d, d, long_div_ceil(rows, d)));
    return vec2(by_size, by_limit);
}

// A constant `item_count` with `workgroup_size`, then `max_per_dimension`,
// known only at run time. With a small limit `d`, the counts spill into `y`
// and `z`: `x = d`, `y = d` and `z = ceil(ceil(count / d) / d)`.
@expects(vec2<bool>(true))
fn test_dispatch_size_1d_constant_4294967295_by_lane(lane: u32) -> vec2<bool> {
    let d = lane + 1u;
    let by_size = all(dispatch_size_1d(4294967295u, d, 4294967295u) == vec3u(long_div_ceil(4294967295u, d), 1u, 1u));
    let rows = long_div_ceil(4294967295u, d);
    let by_limit = all(dispatch_size_1d(4294967295u, 1u, d) == vec3u(d, d, long_div_ceil(rows, d)));
    return vec2(by_size, by_limit);
}

@expects(vec3u(0u, 0u, 0u))
fn test_dispatch_size_1d_empty() -> vec3u {
    return dispatch_size_1d(0u, 64u, 65535u);
}

@expects(vec3u(1u, 1u, 1u))
fn test_dispatch_size_1d_one_item() -> vec3u {
    return dispatch_size_1d(1u, 64u, 65535u);
}

@expects(vec3u(1u, 1u, 1u))
fn test_dispatch_size_1d_exact_group() -> vec3u {
    return dispatch_size_1d(64u, 64u, 65535u);
}

@expects(vec3u(2u, 1u, 1u))
fn test_dispatch_size_1d_partial_group() -> vec3u {
    return dispatch_size_1d(65u, 64u, 65535u);
}

@expects(vec3u(8u, 1u, 1u))
fn test_dispatch_size_1d_non_multiple() -> vec3u {
    return dispatch_size_1d(1000u, 128u, 65535u);
}

@expects(vec3u(65535u, 1u, 1u))
fn test_dispatch_size_1d_fills_x() -> vec3u {
    return dispatch_size_1d(4194240u, 64u, 65535u);
}

@expects(vec3u(65535u, 2u, 1u))
fn test_dispatch_size_1d_folds_into_y() -> vec3u {
    return dispatch_size_1d(4194241u, 64u, 65535u);
}

@expects(vec3u(4u, 4u, 7u))
fn test_dispatch_size_1d_folds_into_z() -> vec3u {
    return dispatch_size_1d(100u, 1u, 4u);
}

@expects(vec3u(2u, 2u, 2u))
fn test_dispatch_size_1d_odd_fold() -> vec3u {
    return dispatch_size_1d(13u, 3u, 2u);
}

@expects(vec3u(1u, 1u, 5u))
fn test_dispatch_size_1d_unit_limit() -> vec3u {
    return dispatch_size_1d(5u, 1u, 1u);
}

@expects(vec3u(65535u, 65535u, 2u))
fn test_dispatch_size_1d_u32_max_items() -> vec3u {
    return dispatch_size_1d(4294967295u, 1u, 65535u);
}

@expects(vec3u(65535u, 257u, 1u))
fn test_dispatch_size_1d_u32_max_items_256() -> vec3u {
    return dispatch_size_1d(4294967295u, 256u, 65535u);
}

@expects(vec3u(65535u, 65u, 1u))
fn test_dispatch_size_1d_u32_max_items_1024() -> vec3u {
    return dispatch_size_1d(4294967295u, 1024u, 65535u);
}

@expects(vec3u(1u, 1u, 1u))
fn test_dispatch_size_1d_u32_max_group() -> vec3u {
    return dispatch_size_1d(4294967295u, 4294967295u, 65535u);
}

@expects(vec3u(4294967295u, 1u, 1u))
fn test_dispatch_size_1d_u32_max_limit() -> vec3u {
    return dispatch_size_1d(4294967295u, 1u, 4294967295u);
}

@expects(vec3u(1626u, 1626u, 1625u))
fn test_dispatch_size_1d_smallest_safe_limit() -> vec3u {
    return dispatch_size_1d(4294967295u, 1u, 1626u);
}

@expects(vec3u(1625u, 1625u, 1627u))
fn test_dispatch_size_1d_z_over_limit() -> vec3u {
    return dispatch_size_1d(4294967295u, 1u, 1625u);
}

@expects(0u)
fn test_linear_invocation_index_origin() -> u32 {
    return linear_invocation_index(
        vec3u(0u, 0u, 0u),
        vec3u(1u, 1u, 1u),
        0u,
        64u,
    );
}

@expects(261u)
fn test_linear_invocation_index_x_only() -> u32 {
    return linear_invocation_index(
        vec3u(2u, 0u, 0u),
        vec3u(8u, 1u, 1u),
        5u,
        128u,
    );
}

@expects(119u)
fn test_linear_invocation_index_row() -> u32 {
    return linear_invocation_index(
        vec3u(3u, 1u, 0u),
        vec3u(4u, 2u, 1u),
        7u,
        16u,
    );
}

@expects(719u)
fn test_linear_invocation_index_slab() -> u32 {
    return linear_invocation_index(
        vec3u(1u, 2u, 3u),
        vec3u(5u, 4u, 6u),
        9u,
        10u,
    );
}

@expects(4294836224u)
fn test_linear_invocation_index_large_row() -> u32 {
    return linear_invocation_index(
        vec3u(65534u, 65534u, 0u),
        vec3u(65535u, 65535u, 2u),
        0u,
        1u,
    );
}

@expects(4294967294u)
fn test_linear_invocation_index_last_item() -> u32 {
    return linear_invocation_index(
        vec3u(65534u, 1u, 1u),
        vec3u(65535u, 65535u, 2u),
        0u,
        1u,
    );
}

@expects(4294967295u)
fn test_linear_invocation_index_exact_max() -> u32 {
    return linear_invocation_index(
        vec3u(0u, 2u, 1u),
        vec3u(65535u, 65535u, 2u),
        0u,
        1u,
    );
}

@expects(4294967295u)
fn test_linear_invocation_index_saturates_group() -> u32 {
    return linear_invocation_index(
        vec3u(65534u, 2u, 1u),
        vec3u(65535u, 65535u, 2u),
        0u,
        1u,
    );
}

@expects(4294967294u)
fn test_linear_invocation_index_last_lane() -> u32 {
    return linear_invocation_index(
        vec3u(16777215u, 0u, 0u),
        vec3u(16777216u, 1u, 1u),
        254u,
        256u,
    );
}

@expects(4294967295u)
fn test_linear_invocation_index_lane_reaches_max() -> u32 {
    return linear_invocation_index(
        vec3u(16777215u, 0u, 0u),
        vec3u(16777216u, 1u, 1u),
        255u,
        256u,
    );
}

@expects(65536u)
fn test_linear_invocation_index_wide_rows() -> u32 {
    return linear_invocation_index(
        vec3u(0u, 1u, 0u),
        vec3u(65536u, 65536u, 2u),
        0u,
        1u,
    );
}

@expects(4294967295u)
fn test_linear_invocation_index_saturates_slab() -> u32 {
    return linear_invocation_index(
        vec3u(0u, 0u, 1u),
        vec3u(65536u, 65536u, 2u),
        5u,
        8u,
    );
}

@expects(4294967295u)
fn test_linear_invocation_index_saturates_lane() -> u32 {
    return linear_invocation_index(
        vec3u(16777216u, 0u, 0u),
        vec3u(16777217u, 1u, 1u),
        3u,
        256u,
    );
}

@expects(4294967295u)
fn test_linear_invocation_index_saturates_inner_add() -> u32 {
    return linear_invocation_index(
        vec3u(0u, 1u, 65535u),
        vec3u(1u, 65537u, 65536u),
        0u,
        1u,
    );
}

@expects(1u)
fn test_dispatch_invocation_count_single() -> u32 {
    return dispatch_invocation_count(vec3u(1u, 1u, 1u), 1u);
}

@expects(1024u)
fn test_dispatch_invocation_count_x_only() -> u32 {
    return dispatch_invocation_count(vec3u(8u, 1u, 1u), 128u);
}

@expects(6720u)
fn test_dispatch_invocation_count_all_axes() -> u32 {
    return dispatch_invocation_count(vec3u(3u, 5u, 7u), 64u);
}

@expects(4294836225u)
fn test_dispatch_invocation_count_large() -> u32 {
    return dispatch_invocation_count(vec3u(65535u, 65535u, 1u), 1u);
}

@expects(4294967295u)
fn test_dispatch_invocation_count_exact_max() -> u32 {
    return dispatch_invocation_count(vec3u(65535u, 65537u, 1u), 1u);
}

@expects(4294967040u)
fn test_dispatch_invocation_count_below_max() -> u32 {
    return dispatch_invocation_count(vec3u(16777215u, 1u, 1u), 256u);
}

@expects(4294967295u)
fn test_dispatch_invocation_count_saturates_groups() -> u32 {
    return dispatch_invocation_count(vec3u(65536u, 65536u, 1u), 1u);
}

@expects(4294967295u)
fn test_dispatch_invocation_count_saturates_z() -> u32 {
    return dispatch_invocation_count(vec3u(65535u, 65535u, 2u), 1u);
}

@expects(4294967295u)
fn test_dispatch_invocation_count_saturates_size() -> u32 {
    return dispatch_invocation_count(vec3u(16777216u, 1u, 1u), 256u);
}

@expects(0u)
fn test_dispatch_invocation_count_saturated_then_zero() -> u32 {
    return dispatch_invocation_count(vec3u(65536u, 65536u, 0u), 1u);
}

@expects(0u)
fn test_dispatch_invocation_count_zero_size() -> u32 {
    return dispatch_invocation_count(vec3u(8u, 1u, 1u), 0u);
}

@expects(4294967295u)
fn test_dispatch_invocation_count_all_max() -> u32 {
    return dispatch_invocation_count(vec3u(4294967295u, 4294967295u, 4294967295u), 4294967295u);
}

@expects(10u)
fn test_grid_stride_next_first_step() -> u32 {
    return grid_stride_next(0u, 10u, 25u);
}

@expects(20u)
fn test_grid_stride_next_middle_step() -> u32 {
    return grid_stride_next(10u, 10u, 25u);
}

@expects(25u)
fn test_grid_stride_next_past_end() -> u32 {
    return grid_stride_next(20u, 10u, 25u);
}

@expects(24u)
fn test_grid_stride_next_unit_to_last() -> u32 {
    return grid_stride_next(23u, 1u, 25u);
}

@expects(25u)
fn test_grid_stride_next_unit_to_end() -> u32 {
    return grid_stride_next(24u, 1u, 25u);
}

@expects(25u)
fn test_grid_stride_next_already_out() -> u32 {
    return grid_stride_next(30u, 10u, 25u);
}

@expects(0u)
fn test_grid_stride_next_zero_count() -> u32 {
    return grid_stride_next(0u, 1u, 0u);
}

@expects(7u)
fn test_grid_stride_next_zero_stride() -> u32 {
    return grid_stride_next(7u, 0u, 25u);
}

@expects(25u)
fn test_grid_stride_next_zero_stride_out() -> u32 {
    return grid_stride_next(30u, 0u, 25u);
}

@expects(4294967294u)
fn test_grid_stride_next_near_max_in_range() -> u32 {
    return grid_stride_next(4294967200u, 94u, 4294967295u);
}

@expects(4294967295u)
fn test_grid_stride_next_near_max_to_end() -> u32 {
    return grid_stride_next(4294967200u, 95u, 4294967295u);
}

@expects(4294967295u)
fn test_grid_stride_next_wraps_small() -> u32 {
    return grid_stride_next(4294967290u, 100u, 4294967295u);
}

@expects(4294967295u)
fn test_grid_stride_next_wraps_large() -> u32 {
    return grid_stride_next(4294967294u, 4294967295u, 4294967295u);
}

@expects(4294967100u)
fn test_grid_stride_next_wraps_below_count() -> u32 {
    return grid_stride_next(4294967000u, 301u, 4294967100u);
}

// Counts items visited from `start`, advancing by `stride` each time.
// Stop after 16 iterations so a broken termination condition fails the test
// instead of leaving it running indefinitely.
fn grid_stride_visits(start: u32, stride: u32, count: u32) -> u32 {
    var visits = 0u;
    for (var i = start; i < count && visits < 16u; i = grid_stride_next(i, stride, count)) {
        visits += 1u;
    }
    return visits;
}

// The loop must stop after visiting `4294967000`, `4294967100`, and
// `4294967200`. A wrapping addition would instead jump to `4` and continue.
@expects(3u)
fn test_grid_stride_loop_ends_near_u32_max() -> u32 {
    return grid_stride_visits(4294967000u, 100u, 4294967295u);
}

// Starting at `3` with stride `7` must visit exactly `3`, `10`, `17`, and `24`
// in a job of 25 items.
@expects(4u)
fn test_grid_stride_loop_visits_items() -> u32 {
    return grid_stride_visits(3u, 7u, 25u);
}

// The builtins the module examples pass to these functions. The test harness
// dispatches one workgroup, so `num_workgroups` is `vec3u(1u)` and
// `workgroup_id` is `vec3u(0u)`.
struct DispatchBuiltins {
    @builtin(workgroup_id) workgroup_id: vec3u,
    @builtin(num_workgroups) num_workgroups: vec3u,
    @builtin(local_invocation_index) local_index: u32,
}

// Runs the module's grid-stride example over `2 * WORKGROUP_SIZE + 1` items
// with real builtins. Lane `0` handles items `0`, `WORKGROUP_SIZE`, and
// `2 * WORKGROUP_SIZE`; every other lane handles two items.
@expects(true)
fn test_grid_stride_example_sequence(builtins: DispatchBuiltins) -> bool {
    let count = 2u * WORKGROUP_SIZE + 1u;
    let stride = dispatch_invocation_count(builtins.num_workgroups, WORKGROUP_SIZE);
    let first = linear_invocation_index(
        builtins.workgroup_id,
        builtins.num_workgroups,
        builtins.local_index,
        WORKGROUP_SIZE,
    );
    var visits = 0u;
    var i = first;
    for (; i < count && visits < 16u; i = grid_stride_next(i, stride, count)) {
        visits += 1u;
    }
    return visits == select(2u, 3u, builtins.local_index == 0u);
}