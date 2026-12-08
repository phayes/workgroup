//! Choose a scratch capacity for retrying after an allocation failure.
//!
//! Each scratch buffer or custom arena records its largest allocation
//! shortfall: the extra words (or array elements) a failed request needed.
//! Have the shader report it, read it back after GPU completion, and pass it
//! to [`next_capacity`] to choose a larger capacity within your limit.
//!
//! Discard results that depend on failed allocations. A larger capacity does
//! not guarantee a successful retry: the attempt may have skipped later
//! requests, and pool allocations also depend on contiguous free blocks,
//! block size, and the 64-block limit.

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

/// Returns `current + shortfall` as a capacity to try next, or
/// [`CapacityError::ExceedsLimit`] if that sum exceeds `max`.
/// All three arguments use the same units: four-byte words for the built-in
/// scratch buffers, or array elements for a custom arena.
///
/// A zero shortfall leaves the capacity unchanged, provided `current <= max`.
/// It means no nonzero allocation failure was reported; it does not by itself
/// confirm that the computation succeeded.
///
/// Choose `max` from the capacity you can afford after accounting for the
/// shader's other workgroup storage. A retry can still fail and report another
/// shortfall; see the module documentation for pool allocation limits.
///
/// ```
/// use workgroup::exhaustion::next_capacity;
///
/// // With 480 of 512 words in use, a 96-word stack request is 64 words short.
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
