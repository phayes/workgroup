//! Temporary memory shared by a compute workgroup and the libraries it calls.
//! Acquire a region before using it, then release it so another operation can
//! reuse the space. Each workgroup has its own buffers, with no host buffer or
//! bind-group entry required for the scratch memory itself.
//!
//! Use of shared scratch buffers is *optional*. They will be compiled out by an
//! optimizing compiler if unused.
//!
//! ## Example: Exchanging neighboring values
//!
//! Each invocation calls this helper with its own value and entry-point context.
//! It returns the next invocation's value, wrapping around at the workgroup's
//! end, and needs `WORKGROUP_SIZE` free words at the ordinary buffer's stack end.
//!
//! ```wesl
//! import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
//! import workgroup::arena::ARENA_EXHAUSTED;
//! import workgroup::scratch::{scratch, scratch_acquire, scratch_release};
//!
//! public fn next_value(value: u32, ctx: WorkgroupContext) -> u32 {
//!     let first = scratch_acquire(WORKGROUP_SIZE, ctx);
//!     if first == ARENA_EXHAUSTED {
//!         return 0u;
//!     }
//!
//!     scratch[first + ctx.index] = value;
//!     workgroupBarrier();
//!     let neighbor = (ctx.index + 1u) % WORKGROUP_SIZE;
//!     let result = scratch[first + neighbor];
//!     scratch_release(first, ctx);
//!     return result;
//! }
//! ```
//!
//! The barrier lets each invocation read its neighbor's completed write.
//! Release waits for all invocations to finish reading before reusing the region.
//! On allocation failure, the helper returns a placeholder zero. Check
//! `scratch_max_missing(ctx)` before using results from this helper. The
//! [scratch-memory chapter](../scratch-memory.md) shows an entry point with
//! output bindings and failure reporting.
//!
//! ## The two buffers
//!
//! - `scratch` stores `u32` words and defaults to `4 * WORKGROUP_SIZE` words.
//!   Use bitcasts to store other four-byte values, such as `f32`.
//! - `atomic_scratch` stores `atomic<u32>` words and defaults to
//!   `max(32, WORKGROUP_SIZE)` words. Initialize and access it with atomic operations.
//!
//! Capacities are independent pipeline overrides, measured in four-byte words.
//! Both buffers start with no allocations in each workgroup; no setup call is needed.
//! Size each buffer for the regions that must stay live at the same time. For
//! example, two stack regions of 128 and 256 words need 384 words if both stay
//! live, or just 256 if the first is released before acquiring the second.
//!
//! For device limits, count each used buffer's array size rounded up to 16 bytes,
//! plus 32 bytes of allocator state. Add the shader's other workgroup variables.
//! Linking removes unused buffers and their capacity overrides.
//!
//! ## Stack and pool ends
//!
//! Each buffer shares its free space between two ends, like a
//! [double-ended arena](arena.md):
//!
//! - The **stack end** grows up from word `0`. Use `scratch_acquire` or
//!   `atomic_scratch_acquire` for temporary regions released in reverse order.
//! - The **pool end** grows down from the last word in fixed-size blocks. Use
//!   `scratch_pool_acquire` or `atomic_scratch_pool_acquire` for regions that
//!   need to be released in any order.
//!
//! Pool requests round up to whole blocks. Each buffer's pool end has at most
//! 64 blocks. Its block size defaults to the buffer capacity divided by 64,
//! rounded up; set the block size to `0` to disable that end. Only whole blocks
//! fit, so any leftover words at the start remain available to the stack end.
//! Free gaps between live pool regions can be reused by pool requests, but the
//! stack end cannot grow past the nearest live pool region.
//!
//! ## Participation and memory lifetime
//!
//! Every public function here is a compute-stage workgroup collective: all
//! invocations must call it in the same order and in uniform control flow
//! (that is, every invocation takes the branch containing the call).
//!
//! - Pass identical lengths, offsets, and report destinations. Each invocation
//!   passes its own entry-point `ctx` unchanged.
//! - Initialize words before reading them; acquiring a region does not clear it.
//! - Use barriers when sharing data between invocations, both before reading
//!   another invocation's writes and before overwriting words it may still read.
//! - Finish all accesses before releasing a region, and release it exactly once.
//!   Stack regions must be released most recent first; pool regions in any order.
//!
//! You may keep a region across library calls or lend its offset to a helper.
//! Leave enough free space for those calls. Borrowed offsets stop being valid
//! when the owner releases the region.
//!
//! ## When an allocation does not fit
//!
//! Acquisition returns `ARENA_EXHAUSTED` for zero length or a request that cannot
//! fit, without changing live allocations. Never use that value as an index or
//! pass it to a release function.
//!
//! A failed nonzero request records a shortfall in words. A stack request for
//! 96 words with only 32 available records 64 missing words. A pool request
//! records the extra whole blocks needed beyond the longest available run,
//! converted to words and capped at `0xffffffffu`. A disabled pool end records
//! the requested length. Zero-length requests do not record a shortfall.
//!
//! Call the buffer's `*_max_missing(ctx)` before using allocation-dependent
//! results, especially as indices or values that control later calls. It returns
//! the largest shortfall from either end during this workgroup's lifetime, or
//! zero if no nonzero request failed. Releases and reports do not clear it.
//!
//! Use `*_report_exhaustion` to merge shortfalls into host-readable storage.
//! These helpers require `unrestricted_pointer_parameters`. Without that
//! feature, read the shortfall collectively, then have invocation zero merge it
//! into a storage atomic with `atomicMax`. Give each buffer a separate slot,
//! zero it before dispatch, and ensure all invocations reach reporting even on
//! failure paths. See [allocation failures and retries](../exhaustion.md).
//!
//! A shortfall guides the next capacity choice but does not guarantee that the
//! retry will succeed: later requests may have been skipped, free blocks may be
//! fragmented, or the pool end may need a larger block size to fit within 64 blocks.


import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext, require_workgroup_config};
import workgroup::arena::{ARENA_EXHAUSTED, ARENA_POOL_MAX_BLOCKS, Arena};

/// Ordinary capacity in four-byte words. Defaults to four words per invocation.
public override SCRATCH_SIZE: u32 = 4u * WORKGROUP_SIZE;

/// Capacity of `atomic_scratch` in four-byte words. Defaults to
/// `max(32, WORKGROUP_SIZE)`: at least 32 words and at least one per invocation.
public override ATOMIC_SCRATCH_SIZE: u32 = max(32u, WORKGROUP_SIZE);

/// Block size, in words, for the pool end of `scratch`. Defaults to
/// `ceil(SCRATCH_SIZE / 64)`. Requests round up to whole blocks, with at most
/// 64 blocks available. Words that do not fill a block remain available to the
/// stack end. Set to `0` to disable the pool end.
public override SCRATCH_POOL_BLOCK_WORDS: u32 = SCRATCH_SIZE / 64u
    + select(0u, 1u, SCRATCH_SIZE % 64u != 0u);

/// Block size, in words, for the pool end of `atomic_scratch`. Defaults to
/// `ceil(ATOMIC_SCRATCH_SIZE / 64)`. Requests round up to whole blocks, with at
/// most 64 blocks available. Words that do not fill a block remain available
/// to the stack end. Set to `0` to disable the pool end.
public override ATOMIC_SCRATCH_POOL_BLOCK_WORDS: u32 = ATOMIC_SCRATCH_SIZE / 64u
    + select(0u, 1u, ATOMIC_SCRATCH_SIZE % 64u != 0u);

/// Ordinary scratch words. Access only a live region you acquired or borrowed.
/// Use bitcasts to store other four-byte values, such as `f32`.
public var<workgroup> scratch: array<u32, SCRATCH_SIZE>;

/// Atomic scratch words. Access only a live region you acquired or borrowed.
/// Initialize with `atomicStore` and use atomic operations for every access.
public var<workgroup> atomic_scratch: array<atomic<u32>, ATOMIC_SCRATCH_SIZE>;

var<workgroup> scratch_arena: Arena;
var<workgroup> atomic_scratch_arena: Arena;

// Tests whether block `b` is occupied. `used` stores one bit per block; `b` must be below 64.
fn arena_pool_block_used(used: vec2u, b: u32) -> bool {
    let word = select(used.x, used.y, b >= 32u);
    return (word & (1u << (b & 31u))) != 0u;
}

// Marks block `b` occupied when `value` is true, or free otherwise. `b` must be below 64.
fn arena_pool_mark(used: vec2u, b: u32, value: bool) -> vec2u {
    let bit = 1u << (b & 31u);
    var result = used;
    if b < 32u {
        result.x = select(used.x & ~bit, used.x | bit, value);
    } else {
        result.y = select(used.y & ~bit, used.y | bit, value);
    }
    return result;
}

// Returns the extent through the highest-numbered occupied block, including gaps, or zero if empty.
fn arena_pool_extent(used: vec2u) -> u32 {
    if used.y != 0u {
        return 33u + firstLeadingBit(used.y);
    }
    if used.x != 0u {
        return 1u + firstLeadingBit(used.x);
    }
    return 0u;
}

// Rounds `length` up to a count of blocks, each holding `block` words.
// Requires a nonzero block size. Division before rounding avoids overflow.
fn arena_pool_blocks_for(length: u32, block: u32) -> u32 {
    return length / block + select(0u, 1u, length % block != 0u);
}

/// Reserves `length` contiguous words at the stack end of `scratch` and
/// returns the first word's offset. Initialize the words before reading them.
///
/// Returns `ARENA_EXHAUSTED` for zero length or insufficient space between the
/// two ends. Failure leaves live regions unchanged; only nonzero failures
/// record a shortfall. The result is workgroup-uniform, so it can guard a
/// branch containing collective calls.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// Uses two workgroup barriers. Release successful regions with
/// [`scratch_release`](#scratch_release) in reverse acquisition order.
public fn scratch_acquire(length: u32, ctx: WorkgroupContext) -> u32 {
    require_workgroup_config();
    // Wait until every invocation has read the previous allocation result before replacing it.
    workgroupBarrier();
    if ctx.index == 0u {
        scratch_arena.result = ARENA_EXHAUSTED;
        // Stop the stack at the nearest live pool block; gaps beyond it are not stack space.
        let limit = SCRATCH_SIZE - scratch_arena.pool_blocks * SCRATCH_POOL_BLOCK_WORDS;
        // Compare against free space without adding a potentially overflowing length.
        let remaining = limit - scratch_arena.top;
        if length > remaining {
            scratch_arena.max_missing = max(scratch_arena.max_missing, length - remaining);
        } else if length > 0u {
            scratch_arena.result = scratch_arena.top;
            scratch_arena.top += length;
        }
    }
    return workgroupUniformLoad(&scratch_arena.result);
}

/// Releases the most recent live stack region in `scratch`.
/// Pass the offset returned by a successful `scratch_acquire` call,
/// after releasing all later stack regions and finishing all accesses.
/// Never pass `ARENA_EXHAUSTED`. Pool regions remain live.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// Uses two workgroup barriers so the region can be reused safely. Does not
/// clear words, check ownership or release order, or synchronize storage-buffer
/// accesses.
public fn scratch_release(first: u32, ctx: WorkgroupContext) {
    require_workgroup_config();
    workgroupBarrier();
    if ctx.index == 0u {
        scratch_arena.top = first;
    }
    workgroupBarrier();
}

/// Reserves at least `length` contiguous words at the pool end of `scratch`
/// and returns the first word's offset. The region is rounded up to whole
/// blocks. Initialize the words before reading them.
///
/// Returns `ARENA_EXHAUSTED` for zero length, a disabled pool end, or no free
/// run of blocks that fits above the stack end. Failure leaves live regions
/// unchanged; only nonzero failures record a shortfall. The result is
/// workgroup-uniform and can guard a branch containing collective calls.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// Uses two workgroup barriers. Release successful regions in any order with
/// [`scratch_pool_release`](#scratch_pool_release), keeping the original requested length.
public fn scratch_pool_acquire(length: u32, ctx: WorkgroupContext) -> u32 {
    require_workgroup_config();
    // Wait until every invocation has read the previous allocation result before replacing it.
    workgroupBarrier();
    if ctx.index == 0u {
        scratch_arena.result = ARENA_EXHAUSTED;
        let block = SCRATCH_POOL_BLOCK_WORDS;
        if length > 0u && block == 0u {
            // Record the full request as missing when the pool end is disabled.
            scratch_arena.max_missing = max(scratch_arena.max_missing, length);
        } else if length > 0u {
            let needed = arena_pool_blocks_for(length, block);
            // Count whole blocks that fit without overlapping the stack, up to the 64-block limit.
            let reachable = min(ARENA_POOL_MAX_BLOCKS, (SCRATCH_SIZE - scratch_arena.top) / block);
            var used = vec2u(scratch_arena.used_lo, scratch_arena.used_hi);

            // Search from the buffer's last word for the first free run that fits.
            // If none fits, keep the longest run for the shortfall report.
            var run = 0u;
            var longest = 0u;
            var found = ARENA_EXHAUSTED;
            for(var b = 0u; b < reachable && found == ARENA_EXHAUSTED; b++) {
                if arena_pool_block_used(used, b) {
                    run = 0u;
                } else {
                    run += 1u;
                    longest = max(longest, run);
                    if run == needed {
                        found = b + 1u - needed;
                    }
                }
            }

            if found == ARENA_EXHAUSTED {
                // Convert the missing whole blocks to words, capped at the largest u32 value.
                let short_blocks = needed - longest;
                let missing = select(
                        short_blocks * block,
                        0xffffffffu,
                        short_blocks > 0xffffffffu / block,
                    );
                scratch_arena.max_missing = max(scratch_arena.max_missing, missing);
            } else {
                for(var b = found; b < found + needed; b++) {
                    used = arena_pool_mark(used, b, true);
                }
                scratch_arena.used_lo = used.x;
                scratch_arena.used_hi = used.y;
                scratch_arena.pool_blocks = max(scratch_arena.pool_blocks, found + needed);
                scratch_arena.result = SCRATCH_SIZE - (found + needed) * block;
            }
        }
    }
    return workgroupUniformLoad(&scratch_arena.result);
}

/// Releases a live pool region in `scratch`, in any order.
/// Pass a successful, unreleased `scratch_pool_acquire` offset and the
/// original requested `length`, before rounding to blocks. All invocations
/// must finish accessing the region first. Never pass `ARENA_EXHAUSTED`.
/// Other regions remain live; freed blocks next to the stack end become
/// available to that end again.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// Uses two workgroup barriers. Does not clear words, check ownership, or
/// synchronize storage-buffer accesses.
public fn scratch_pool_release(first: u32, length: u32, ctx: WorkgroupContext) {
    require_workgroup_config();
    workgroupBarrier();
    if ctx.index == 0u {
        let block = SCRATCH_POOL_BLOCK_WORDS;
        let count = arena_pool_blocks_for(length, block);
        // Convert the starting word offset back to the lowest block number in the region.
        let low = (SCRATCH_SIZE - first) / block - count;
        var used = vec2u(scratch_arena.used_lo, scratch_arena.used_hi);
        for(var b = low; b < low + count; b++) {
            used = arena_pool_mark(used, b, false);
        }
        scratch_arena.used_lo = used.x;
        scratch_arena.used_hi = used.y;
        // Shrink the pool extent so the stack can reuse space up to the nearest live block.
        scratch_arena.pool_blocks = arena_pool_extent(used);
    }
    workgroupBarrier();
}

/// Returns the largest allocation shortfall for `scratch`, in four-byte
/// words, from either end during this workgroup's lifetime. Zero means no
/// nonzero request failed. Reading, releasing, and reporting do not clear it.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// Uses one workgroup barrier. The result is workgroup-uniform, so it can
/// guard a branch containing collective calls.
public fn scratch_max_missing(ctx: WorkgroupContext) -> u32 {
    require_workgroup_config();
    return workgroupUniformLoad(&scratch_arena.max_missing);
}

/// Merges `scratch`'s largest shortfall into `destination` with `atomicMax`.
/// Requires the `unrestricted_pointer_parameters` WESL feature.
///
/// Use a separate storage atomic for each buffer, initialized to zero before
/// dispatch. Workgroups sharing a slot must use the same buffer capacity.
/// Read the slot after GPU completion; a nonzero report means results that
/// depend on the failed allocations must be discarded.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// All invocations must reach this call, including on failure paths. Repeated
/// reports are safe and clear neither the local record nor the destination.
/// Uses one workgroup barrier and at most one storage atomic operation;
/// it does not publish other storage writes or signal dispatch completion.
@if(unrestricted_pointer_parameters)
public fn scratch_report_exhaustion(
    destination: ptr<storage, atomic<u32>, read_write>,
    ctx: WorkgroupContext,
) {
    let missing = scratch_max_missing(ctx);
    if ctx.index == 0u && missing != 0u {
        atomicMax(destination, missing);
    }
}

/// Reserves `length` contiguous words at the stack end of `atomic_scratch` and
/// returns the first word's offset. Initialize and access the words with atomic operations.
///
/// Returns `ARENA_EXHAUSTED` for zero length or insufficient space between the
/// two ends. Failure leaves live regions unchanged; only nonzero failures
/// record a shortfall. The result is workgroup-uniform, so it can guard a
/// branch containing collective calls.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// Uses two workgroup barriers. Release successful regions with
/// [`atomic_scratch_release`](#atomic_scratch_release) in reverse acquisition order.
public fn atomic_scratch_acquire(length: u32, ctx: WorkgroupContext) -> u32 {
    require_workgroup_config();
    // Wait until every invocation has read the previous allocation result before replacing it.
    workgroupBarrier();
    if ctx.index == 0u {
        atomic_scratch_arena.result = ARENA_EXHAUSTED;
        // Stop the stack at the nearest live pool block; gaps beyond it are not stack space.
        let limit = ATOMIC_SCRATCH_SIZE
            - atomic_scratch_arena.pool_blocks * ATOMIC_SCRATCH_POOL_BLOCK_WORDS;
        // Compare against free space without adding a potentially overflowing length.
        let remaining = limit - atomic_scratch_arena.top;
        if length > remaining {
            atomic_scratch_arena.max_missing = max(
                    atomic_scratch_arena.max_missing,
                    length - remaining,
                );
        } else if length > 0u {
            atomic_scratch_arena.result = atomic_scratch_arena.top;
            atomic_scratch_arena.top += length;
        }
    }
    return workgroupUniformLoad(&atomic_scratch_arena.result);
}

/// Releases the most recent live stack region in `atomic_scratch`.
/// Pass the offset returned by a successful `atomic_scratch_acquire` call,
/// after releasing all later stack regions and finishing all accesses.
/// Never pass `ARENA_EXHAUSTED`. Pool regions remain live.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// Uses two workgroup barriers so the region can be reused safely. Does not
/// clear words, check ownership or release order, or synchronize storage-buffer
/// accesses.
public fn atomic_scratch_release(first: u32, ctx: WorkgroupContext) {
    require_workgroup_config();
    workgroupBarrier();
    if ctx.index == 0u {
        atomic_scratch_arena.top = first;
    }
    workgroupBarrier();
}

/// Reserves at least `length` contiguous words at the pool end of `atomic_scratch`
/// and returns the first word's offset. The region is rounded up to whole
/// blocks. Initialize and access the words with atomic operations.
///
/// Returns `ARENA_EXHAUSTED` for zero length, a disabled pool end, or no free
/// run of blocks that fits above the stack end. Failure leaves live regions
/// unchanged; only nonzero failures record a shortfall. The result is
/// workgroup-uniform and can guard a branch containing collective calls.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// Uses two workgroup barriers. Release successful regions in any order with
/// [`atomic_scratch_pool_release`](#atomic_scratch_pool_release), keeping the original requested length.
public fn atomic_scratch_pool_acquire(length: u32, ctx: WorkgroupContext) -> u32 {
    require_workgroup_config();
    // Wait until every invocation has read the previous allocation result before replacing it.
    workgroupBarrier();
    if ctx.index == 0u {
        atomic_scratch_arena.result = ARENA_EXHAUSTED;
        let block = ATOMIC_SCRATCH_POOL_BLOCK_WORDS;
        if length > 0u && block == 0u {
            // Record the full request as missing when the pool end is disabled.
            atomic_scratch_arena.max_missing = max(atomic_scratch_arena.max_missing, length);
        } else if length > 0u {
            let needed = arena_pool_blocks_for(length, block);
            // Count whole blocks that fit without overlapping the stack, up to the 64-block limit.
            let reachable = min(
                    ARENA_POOL_MAX_BLOCKS,
                    (ATOMIC_SCRATCH_SIZE - atomic_scratch_arena.top) / block,
                );
            var used = vec2u(atomic_scratch_arena.used_lo, atomic_scratch_arena.used_hi);

            // Search from the buffer's last word for the first free run that fits.
            // If none fits, keep the longest run for the shortfall report.
            var run = 0u;
            var longest = 0u;
            var found = ARENA_EXHAUSTED;
            for(var b = 0u; b < reachable && found == ARENA_EXHAUSTED; b++) {
                if arena_pool_block_used(used, b) {
                    run = 0u;
                } else {
                    run += 1u;
                    longest = max(longest, run);
                    if run == needed {
                        found = b + 1u - needed;
                    }
                }
            }

            if found == ARENA_EXHAUSTED {
                // Convert the missing whole blocks to words, capped at the largest u32 value.
                let short_blocks = needed - longest;
                let missing = select(
                        short_blocks * block,
                        0xffffffffu,
                        short_blocks > 0xffffffffu / block,
                    );
                atomic_scratch_arena.max_missing = max(atomic_scratch_arena.max_missing, missing);
            } else {
                for(var b = found; b < found + needed; b++) {
                    used = arena_pool_mark(used, b, true);
                }
                atomic_scratch_arena.used_lo = used.x;
                atomic_scratch_arena.used_hi = used.y;
                atomic_scratch_arena.pool_blocks = max(
                        atomic_scratch_arena.pool_blocks,
                        found + needed,
                    );
                atomic_scratch_arena.result = ATOMIC_SCRATCH_SIZE - (found + needed) * block;
            }
        }
    }
    return workgroupUniformLoad(&atomic_scratch_arena.result);
}

/// Releases a live pool region in `atomic_scratch`, in any order.
/// Pass a successful, unreleased `atomic_scratch_pool_acquire` offset and the
/// original requested `length`, before rounding to blocks. All invocations
/// must finish accessing the region first. Never pass `ARENA_EXHAUSTED`.
/// Other regions remain live; freed blocks next to the stack end become
/// available to that end again.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// Uses two workgroup barriers. Does not clear words, check ownership, or
/// synchronize storage-buffer accesses.
public fn atomic_scratch_pool_release(first: u32, length: u32, ctx: WorkgroupContext) {
    require_workgroup_config();
    workgroupBarrier();
    if ctx.index == 0u {
        let block = ATOMIC_SCRATCH_POOL_BLOCK_WORDS;
        let count = arena_pool_blocks_for(length, block);
        // Convert the starting word offset back to the lowest block number in the region.
        let low = (ATOMIC_SCRATCH_SIZE - first) / block - count;
        var used = vec2u(atomic_scratch_arena.used_lo, atomic_scratch_arena.used_hi);
        for(var b = low; b < low + count; b++) {
            used = arena_pool_mark(used, b, false);
        }
        atomic_scratch_arena.used_lo = used.x;
        atomic_scratch_arena.used_hi = used.y;
        // Shrink the pool extent so the stack can reuse space up to the nearest live block.
        atomic_scratch_arena.pool_blocks = arena_pool_extent(used);
    }
    workgroupBarrier();
}

/// Returns the largest allocation shortfall for `atomic_scratch`, in four-byte
/// words, from either end during this workgroup's lifetime. Zero means no
/// nonzero request failed. Reading, releasing, and reporting do not clear it.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// Uses one workgroup barrier. The result is workgroup-uniform, so it can
/// guard a branch containing collective calls.
public fn atomic_scratch_max_missing(ctx: WorkgroupContext) -> u32 {
    require_workgroup_config();
    return workgroupUniformLoad(&atomic_scratch_arena.max_missing);
}

/// Merges `atomic_scratch`'s largest shortfall into `destination` with `atomicMax`.
/// Requires the `unrestricted_pointer_parameters` WESL feature.
///
/// Use a separate storage atomic for each buffer, initialized to zero before
/// dispatch. Workgroups sharing a slot must use the same buffer capacity.
/// Read the slot after GPU completion; a nonzero report means results that
/// depend on the failed allocations must be discarded.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// All invocations must reach this call, including on failure paths. Repeated
/// reports are safe and clear neither the local record nor the destination.
/// Uses one workgroup barrier and at most one storage atomic operation;
/// it does not publish other storage writes or signal dispatch completion.
@if(unrestricted_pointer_parameters)
public fn atomic_scratch_report_exhaustion(
    destination: ptr<storage, atomic<u32>, read_write>,
    ctx: WorkgroupContext,
) {
    let missing = atomic_scratch_max_missing(ctx);
    if ctx.index == 0u && missing != 0u {
        atomicMax(destination, missing);
    }
}
