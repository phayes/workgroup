//! Host-side dispatch sizing that matches the shader's `workgroup::dispatch`.
//!
//! Size a one-dimensional job on the host with [`dispatch_size_1d`], dispatch
//! the returned workgroup counts, and find each invocation's item in the shader
//! with `linear_invocation_index`. Both sides then agree on which invocations
//! map to real items.
//!
//! ```
//! use workgroup::dispatch::dispatch_size_1d;
//!
//! // 1,000 items in 128-invocation workgroups: eight workgroups, 24 spare lanes.
//! assert_eq!(dispatch_size_1d(1000, 128, 65535), Some([8, 1, 1]));
//! ```

/// Returns workgroup counts `[x, y, z]` that give each of `item_count` items its
/// own invocation, exactly as the shader's `dispatch_size_1d` does.
///
/// - `workgroup_size`: invocations per workgroup.
/// - `max_per_dimension`: the device's limit on workgroups per dimension, such
///   as `wgpu::Limits::max_compute_workgroups_per_dimension` (WebGPU's default
///   is `65535`).
///
/// Returns `None` if `workgroup_size` or `max_per_dimension` is zero.
/// Otherwise:
///
/// - An `item_count` of `0` returns `[0, 0, 0]`, which launches nothing.
/// - The job needs `ceil(item_count / workgroup_size)` workgroups. When that
///   count fits on one axis, the result is `[count, 1, 1]`.
/// - Counts that don't fit in `x` spill into `y`, then `z`. This can add extra
///   workgroups, so the shader must skip indices at or above `item_count`.
/// - `x` and `y` never exceed `max_per_dimension`. `z` can, but only when
///   `max_per_dimension` is below `1626`; check `z` before dispatching then.
pub fn dispatch_size_1d(
    item_count: u32,
    workgroup_size: u32,
    max_per_dimension: u32,
) -> Option<[u32; 3]> {
    if workgroup_size == 0 || max_per_dimension == 0 {
        return None;
    }
    let groups = item_count.div_ceil(workgroup_size);
    if groups == 0 {
        return Some([0, 0, 0]);
    }

    // Fill `x`, then `y`, then `z`.
    let x = groups.min(max_per_dimension);
    let rows = groups.div_ceil(x);
    let y = rows.min(max_per_dimension);
    Some([x, y, rows.div_ceil(y)])
}

/// Returns the exact number of invocations in a dispatch of `num_workgroups`
/// workgroups with `workgroup_size` invocations each, or `None` if it does not
/// fit in a `u64`.
///
/// The shader's `dispatch_invocation_count` saturates at `4294967295` instead;
/// the two agree whenever the total is below that.
pub fn dispatch_invocation_count(num_workgroups: [u32; 3], workgroup_size: u32) -> Option<u64> {
    let [x, y, z] = num_workgroups.map(u64::from);
    x.checked_mul(y)?
        .checked_mul(z)?
        .checked_mul(u64::from(workgroup_size))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The same cases as the shader's `dispatch_size_1d` tests, with the same
    // expected counts, so host and shader sizing agree.
    #[test]
    fn size_1d_matches_shader_cases() {
        let cases: [(u32, u32, u32, [u32; 3]); 17] = [
            (0, 64, 65535, [0, 0, 0]),
            (1, 64, 65535, [1, 1, 1]),
            (64, 64, 65535, [1, 1, 1]),
            (65, 64, 65535, [2, 1, 1]),
            (1000, 128, 65535, [8, 1, 1]),
            (4194240, 64, 65535, [65535, 1, 1]),
            (4194241, 64, 65535, [65535, 2, 1]),
            (100, 1, 4, [4, 4, 7]),
            (13, 3, 2, [2, 2, 2]),
            (5, 1, 1, [1, 1, 5]),
            (4294967295, 1, 65535, [65535, 65535, 2]),
            (4294967295, 256, 65535, [65535, 257, 1]),
            (4294967295, 1024, 65535, [65535, 65, 1]),
            (4294967295, 4294967295, 65535, [1, 1, 1]),
            (4294967295, 1, 4294967295, [4294967295, 1, 1]),
            (4294967295, 1, 1626, [1626, 1626, 1625]),
            (4294967295, 1, 1625, [1625, 1625, 1627]),
        ];
        for (items, size, limit, expected) in cases {
            assert_eq!(
                dispatch_size_1d(items, size, limit),
                Some(expected),
                "items {items}, size {size}, limit {limit}"
            );
        }
    }

    #[test]
    fn size_1d_rejects_zero_divisors() {
        assert_eq!(dispatch_size_1d(10, 0, 65535), None);
        assert_eq!(dispatch_size_1d(10, 64, 0), None);
    }

    #[test]
    fn invocation_count_is_exact() {
        assert_eq!(dispatch_invocation_count([1, 1, 1], 1), Some(1));
        assert_eq!(dispatch_invocation_count([3, 5, 7], 64), Some(6720));
        assert_eq!(
            dispatch_invocation_count([65535, 65535, 1], 1),
            Some(4294836225)
        );
        // Totals the shader would clamp to 4294967295.
        assert_eq!(
            dispatch_invocation_count([65536, 65536, 1], 1),
            Some(4294967296)
        );
        assert_eq!(
            dispatch_invocation_count([65535, 65535, 2], 1),
            Some(8589672450)
        );
        assert_eq!(dispatch_invocation_count([8, 1, 1], 0), Some(0));
        assert_eq!(dispatch_invocation_count([u32::MAX; 3], u32::MAX), None);
    }
}
