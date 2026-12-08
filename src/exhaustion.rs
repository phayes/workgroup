//! Choosing a larger scratch capacity after an exhaustion report.
//!
//! Each scratch pool and custom arena records its largest **shortfall**: how
//! many more words (or elements) its largest failed request needed. Shaders
//! publish it with the `*_report_exhaustion` functions; the host reads it back
//! and retries with more capacity. The shortfall is a lower bound: a failed
//! attempt may have skipped later allocations, so a retry can report again.

use std::fmt;

/// Why a larger capacity could not be chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapacityError {
    /// `current + shortfall` exceeds the caller's `max`.
    ExceedsLimit {
        /// The capacity the shortfall calls for.
        needed: u64,
        /// The caller's limit.
        max: u32,
    },
}

impl fmt::Display for CapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self::ExceedsLimit { needed, max } = self;
        write!(f, "the required capacity {needed} exceeds the limit {max}")
    }
}

impl std::error::Error for CapacityError {}

/// Returns the capacity to retry with after an attempt with `current` capacity
/// reported `shortfall`: `current + shortfall`. Both are in the pool's units,
/// 4-byte words for the built-in scratch pools.
///
/// A `shortfall` of zero means the attempt succeeded and returns `current`.
///
/// `max` is the largest capacity the caller can use, for example what fits in
/// the device's workgroup storage limit after the shader's other workgroup
/// variables. Fails if the new capacity exceeds `max`.
///
/// ```
/// use workgroup::exhaustion::next_capacity;
///
/// // A 512-word pool with 480 words live failed a 96-word request: 64 missing.
/// assert_eq!(next_capacity(512, 64, 4096), Ok(576));
/// ```
pub fn next_capacity(current: u32, shortfall: u32, max: u32) -> Result<u32, CapacityError> {
    let needed = u64::from(current) + u64::from(shortfall);
    // `needed <= max` also guarantees it fits in a `u32`.
    u32::try_from(needed)
        .ok()
        .filter(|&capacity| capacity <= max)
        .ok_or(CapacityError::ExceedsLimit { needed, max })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds_shortfall_within_limit() {
        assert_eq!(next_capacity(512, 0, 512), Ok(512));
        assert_eq!(next_capacity(512, 64, 576), Ok(576));
        assert_eq!(
            next_capacity(512, 65, 576),
            Err(CapacityError::ExceedsLimit {
                needed: 577,
                max: 576
            })
        );
        assert_eq!(
            next_capacity(u32::MAX, 1, u32::MAX),
            Err(CapacityError::ExceedsLimit {
                needed: 4294967296,
                max: u32::MAX
            })
        );
        assert_eq!(next_capacity(u32::MAX - 1, 1, u32::MAX), Ok(u32::MAX));
    }
}
