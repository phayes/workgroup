// Tests for `workgroup::internal::integer`. The cases are the `u32` cases of
// Nibe's `saturating_add`, `saturating_mul`, `div_ceil` and `mul_hi` tests,
// with the same hand-calculated expected values.
import workgroup::internal::integer::{div_ceil_u32, mul_hi_u32, saturating_add_u32, saturating_mul_u32};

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

// `saturating_add_u32`

@expects(true)
fn test_saturating_add_small() -> bool {
    return saturating_add_u32(0u, 0u) == 0u && saturating_add_u32(1u, 1u) == 2u;
}

@expects(true)
fn test_saturating_add_with_zero() -> bool {
    return saturating_add_u32(4294967295u, 0u) == 4294967295u && saturating_add_u32(0u, 4294967295u) == 4294967295u;
}

@expects(true)
fn test_saturating_add_near_max() -> bool {
    return saturating_add_u32(4294967293u, 1u) == 4294967294u
        && saturating_add_u32(4294967294u, 1u) == 4294967295u
        && saturating_add_u32(2147483648u, 2147483647u) == 4294967295u;
}

@expects(true)
fn test_saturating_add_past_max() -> bool {
    return saturating_add_u32(4294967294u, 2u) == 4294967295u
        && saturating_add_u32(4294967295u, 1u) == 4294967295u
        && saturating_add_u32(1u, 4294967295u) == 4294967295u
        && saturating_add_u32(2147483648u, 2147483648u) == 4294967295u
        && saturating_add_u32(4294967295u, 4294967295u) == 4294967295u;
}

// `saturating_mul_u32`

@expects(true)
fn test_saturating_mul_small() -> bool {
    return saturating_mul_u32(0u, 0u) == 0u && saturating_mul_u32(1u, 1u) == 1u && saturating_mul_u32(5u, 7u) == 35u;
}

@expects(true)
fn test_saturating_mul_with_zero_and_one() -> bool {
    return saturating_mul_u32(4294967295u, 0u) == 0u
        && saturating_mul_u32(0u, 4294967295u) == 0u
        && saturating_mul_u32(4294967295u, 1u) == 4294967295u
        && saturating_mul_u32(1u, 4294967295u) == 4294967295u;
}

@expects(true)
fn test_saturating_mul_at_or_below_max() -> bool {
    return saturating_mul_u32(65536u, 65535u) == 4294901760u
        && saturating_mul_u32(65535u, 65537u) == 4294967295u
        && saturating_mul_u32(3u, 1431655765u) == 4294967295u
        && saturating_mul_u32(2147483647u, 2u) == 4294967294u;
}

@expects(true)
fn test_saturating_mul_past_max() -> bool {
    return saturating_mul_u32(3u, 1431655766u) == 4294967295u
        && saturating_mul_u32(65536u, 65536u) == 4294967295u
        && saturating_mul_u32(2147483648u, 2u) == 4294967295u
        && saturating_mul_u32(4294967295u, 2u) == 4294967295u
        && saturating_mul_u32(4294967295u, 4294967295u) == 4294967295u;
}

// `div_ceil_u32`

@expects(4u)
fn test_div_ceil_rounds_up() -> u32 {
    return div_ceil_u32(10u, 3u);
}

@expects(true)
fn test_div_ceil_exact_and_zero() -> bool {
    return div_ceil_u32(9u, 3u) == 3u && div_ceil_u32(0u, 7u) == 0u;
}

@expects(true)
fn test_div_ceil_max_does_not_overflow() -> bool {
    return div_ceil_u32(4294967295u, 2u) == 2147483648u;
}

// A constant dividend with a divisor known only at run time, the case Apple's
// Metal compiler gets wrong; see `floor_quotient_u32`.
@expects(vec4<bool>(true))
fn test_div_ceil_large_constants_by_lane(lane: u32) -> vec4<bool> {
    let d = lane + 1u;
    let a = long_division(2147483649u, d);
    let b = long_division(4294967168u, d);
    let c = long_division(4294967291u, d);
    let e = long_division(4294967295u, d);
    return vec4(
        div_ceil_u32(2147483649u, d) == a.x + min(a.y, 1u),
        div_ceil_u32(4294967168u, d) == b.x + min(b.y, 1u),
        div_ceil_u32(4294967291u, d) == c.x + min(c.y, 1u),
        div_ceil_u32(4294967295u, d) == e.x + min(e.y, 1u),
    );
}

// `mul_hi_u32`. Reference values are the high words of exact 64-bit products.

@expects(vec4u(4294967294u, 3u, 184609358u, 65534u))
fn test_mul_hi() -> vec4u {
    // `(2^32 - 1)^2`, `(2^17 - 1)^2`, `0x12345678 * 0x9ABCDEF0`, `0xFFFF0000 * 0xFFFF`.
    return vec4u(
        mul_hi_u32(4294967295u, 4294967295u),
        mul_hi_u32(131071u, 131071u),
        mul_hi_u32(305419896u, 2596069104u),
        mul_hi_u32(4294901760u, 65535u),
    );
}

@expects(vec4u(0u, 1u, 0u, 65534u))
fn test_mul_hi_small() -> vec4u {
    // `1 * (2^32 - 1)`, `2^16 * 2^16`, `0xFFFF * 0xFFFF`, `0xFFFF * 0xFFFF8001`.
    return vec4u(
        mul_hi_u32(1u, 4294967295u),
        mul_hi_u32(65536u, 65536u),
        mul_hi_u32(65535u, 65535u),
        mul_hi_u32(65535u, 4294934529u),
    );
}
