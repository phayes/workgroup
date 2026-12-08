//! Internal `u32` arithmetic helpers used by `workgroup::dispatch`.
//!
//! These functions are not part of the package's supported API and may change or
//! disappear in any release. For general integer arithmetic, use a math library
//! such as Nibe's `math::integer` modules.

// Returns `value / divisor` for a nonzero `divisor`, the same result as the
// `/` operator, while never dividing a value of 2^31 or more.
//
// Workaround for an Apple Metal shader compiler defect. On Apple Silicon, `/`
// and `%` on `u32` return wrong results when the dividend is a constant the
// compiler can see, from `4294967168` upward, and the divisor is known only
// when the shader runs. For example, `4294967291u / d` with `d == 1u` returns
// `4294967294`. A constant reaches this function whenever a caller passes a
// literal and the call is inlined. The defect is in Apple's GPU compiler, not
// in wgpu or Naga. It was observed on an Apple M1 Max with macOS 26.5.2 and
// 26.7.3. See "Unsigned division of large constants on Apple Silicon" in
// docs/known_issues.md.
//
// Halving the dividend keeps the division away from the affected range:
// dividends below 2^31 have given correct results in every probe. Write
// `value = 2m + b`, where `m = value >> 1` and `b` is the low bit, and let
// `m = q1 * divisor + r1` with `r1 < divisor`. Then
// `value = 2 * q1 * divisor + (2 * r1 + b)`, and `2 * r1 + b < 2 * divisor`,
// so the true quotient is `2 * q1` or `2 * q1 + 1`. One comparison of the
// leftover against `divisor` picks between them. `2 * q1 * divisor` is at most
// `value`, so neither the product nor the subtraction overflows.
fn floor_quotient_u32(value: u32, divisor: u32) -> u32 {
    let even_quotient = ((value >> 1u) / divisor) << 1u;
    let leftover = value - even_quotient * divisor;
    return even_quotient + select(0u, 1u, leftover >= divisor);
}

/// Ceiling division: `value / divisor`, rounded up toward positive infinity,
/// without the overflow of the usual `(value + divisor - 1) / divisor` trick.
///
/// Preconditions: `divisor` must be nonzero.
@must_use public fn div_ceil_u32(value: u32, divisor: u32) -> u32 {
    // `floor_quotient_u32` works around an Apple Metal compiler defect; see there.
    let quotient = floor_quotient_u32(value, divisor);
    return quotient + select(0u, 1u, value - quotient * divisor != 0u);
}

/// Returns the high 32 bits of the full 64-bit product `a * b`, the part that `a * b` discards.
@must_use public fn mul_hi_u32(a: u32, b: u32) -> u32 {
    // Split each operand into 16-bit halves so every partial product fits in
    // 32 bits: `a * b = p3 * 2^32 + (p1 + p2) * 2^16 + p0`.
    let half_mask = 65535u;
    let half_shift = 16u;
    let a_lo = a & half_mask;
    let a_hi = a >> half_shift;
    let b_lo = b & half_mask;
    let b_hi = b >> half_shift;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;

    // Sum the terms landing in bits `16..31`; at most `3 * 0xFFFF`, so it cannot
    // overflow. Its bits from `16` up carry into the high word.
    let mid = (p0 >> half_shift) + (p1 & half_mask) + (p2 & half_mask);
    return p3 + (p1 >> half_shift) + (p2 >> half_shift) + (mid >> half_shift);
}

/// Returns `a + b`, clamped to `4294967295` instead of wrapping around.
@must_use public fn saturating_add_u32(a: u32, b: u32) -> u32 {
    // `~a` is the room left above `a`, so limiting `b` to it stops the sum at the maximum.
    return a + min(b, ~a);
}

/// Returns `a * b`, clamped to `4294967295` instead of wrapping around.
@must_use public fn saturating_mul_u32(a: u32, b: u32) -> u32 {
    // Overflow occurs exactly when the upper half of the full 64-bit product is nonzero.
    return select(a * b, 4294967295u, mul_hi_u32(a, b) != 0u);
}
