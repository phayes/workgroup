//! Share general-purpose temporary workgroup storage across applications and libraries.
//!
//! Applications and libraries, such as Nibe's collectives, can cooperatively
//! acquire and release regions of the same buffers to minimize workgroup memory
//! pressure.
//!
//! `scratch` holds ordinary 4-byte words; `atomic_scratch` holds atomic 4-byte
//! words. Their capacities are independent pipeline overrides, measured in
//! words, not bytes. Each buffer has its own stack allocator. Both start empty
//! automatically for each workgroup; no initialization call is needed.
//!
//! Acquire a region collectively, initialize its contents, then release it in
//! reverse acquisition order after every lane has finished using it. Pass the
//! same length or first offset on every lane, in workgroup-uniform control flow,
//! with the entry point's `ctx` unchanged. Acquisition returns `ARENA_EXHAUSTED`
//! for zero length or insufficient space without changing existing claims.
//! Regions are uninitialized. Synchronization within a region is the caller's job.
//!
//! Callers can retain regions across nested library calls, leaving each callee's
//! required capacity free. A library that borrows a region and finds the pool
//! exhausted should skip accesses to the failed region and let the shortfall
//! stand as the record of failure; its results must then be discarded. Check
//! `scratch_max_missing` before using such results for indexing, controlling
//! execution or another operation's preconditions. Functions that take a buffer
//! pointer can borrow regions of `atomic_scratch`, keeping counters live across
//! calls. Small algorithm-local variables are separate from these pools.
//!
//! Each arena retains its largest shortfall for the workgroup's lifetime.
//! Read it collectively with `scratch_max_missing` or `atomic_scratch_max_missing`.
//! The matching `*_report_exhaustion` helpers merge it into caller-owned storage
//! atomics for host readback. Use separate zero-initialized slots for the two
//! pools; reporting and release never clear them. All lanes must reach reporting,
//! including on failure paths. No storage bindings are declared by this module.
//!
//! ```wesl
//! import workgroup::scratch::{scratch, scratch_acquire, scratch_release};
//! import workgroup::arena::ARENA_EXHAUSTED;
//! // Inside an entry point, with every lane participating:
//! let first = scratch_acquire(WORKGROUP_SIZE, ctx);
//! if first != ARENA_EXHAUSTED {
//!     scratch[first + ctx.index] = ctx.index;
//!     // Use the region, with barriers for cross-lane reads.
//!     scratch_release(first, ctx);
//! }
//! ```
//!
//! Each retained buffer costs four bytes per word, rounded up to 16 bytes for
//! the device limit, plus 16 bytes for its arena metadata. Only statically used
//! buffers and metadata are retained. At 1024 lanes the default ordinary buffer
//! alone is 16 KiB: raise the device's workgroup-storage limit or override the
//! capacity. Account separately for algorithm-local and application storage.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext, require_workgroup_config};
import workgroup::arena::{ARENA_EXHAUSTED, Arena};

/// Ordinary scratch capacity in 4-byte words. Defaults to four words per lane.
public override SCRATCH_SIZE: u32 = 4u * WORKGROUP_SIZE;

/// Atomic scratch capacity in 4-byte words. Defaults to 32 words.
public override ATOMIC_SCRATCH_SIZE: u32 = 32u;

/// Ordinary workgroup words. Access only inside a live acquired region.
public var<workgroup> scratch: array<u32, SCRATCH_SIZE>;

/// Atomic workgroup words. Access only inside a live acquired region, using atomic operations.
public var<workgroup> atomic_scratch: array<atomic<u32>, ATOMIC_SCRATCH_SIZE>;

var<workgroup> scratch_arena: Arena;
var<workgroup> atomic_scratch_arena: Arena;

/// Reserves `length` contiguous 4-byte words, returning the first
/// offset or `ARENA_EXHAUSTED`. Workgroup collective; compute stage only.
/// All lanes pass the same length and entry-point `ctx`. Zero length or
/// exhaustion leaves existing regions unchanged. Contents are uninitialized.
/// Nonzero failures retain the largest shortfall; zero requests do not.
/// Uses two workgroup barriers. Release successful claims in reverse order.
/// @scratch bits
public fn scratch_acquire(length: u32, ctx: WorkgroupContext) -> u32 {
    require_workgroup_config();
    // Finish earlier result reads before publishing another claim.
    workgroupBarrier();
    if ctx.index == 0u {
        scratch_arena.result = ARENA_EXHAUSTED;
        // Subtract first so oversized requests cannot wrap into the arena.
        let remaining = SCRATCH_SIZE - scratch_arena.top;
        if length > remaining {
            scratch_arena.max_missing = max(scratch_arena.max_missing, length - remaining);
        } else if length > 0u {
            scratch_arena.result = scratch_arena.top;
            scratch_arena.top += length;
        }
    }
    return workgroupUniformLoad(&scratch_arena.result);
}

/// Releases the most recently acquired region at `first`.
/// Workgroup collective; compute stage only. All lanes pass the same successful,
/// unreleased offset and entry-point `ctx`, after finishing their accesses.
/// Uses two workgroup barriers. Does not clear storage or check ownership.
/// @scratch bits
public fn scratch_release(first: u32, ctx: WorkgroupContext) {
    require_workgroup_config();
    workgroupBarrier();
    if ctx.index == 0u {
        scratch_arena.top = first;
    }
    workgroupBarrier();
}

/// Returns the largest ordinary allocation shortfall in 4-byte words,
/// or zero when no nonzero request has failed in this workgroup. Releases do
/// not clear it. Workgroup collective; compute stage only. Every lane passes
/// the entry-point `ctx` in uniform control flow. Uses one workgroup barrier;
/// the result is workgroup-uniform and may guard a branch containing collectives.
/// @scratch bits
public fn scratch_max_missing(ctx: WorkgroupContext) -> u32 {
    require_workgroup_config();
    return workgroupUniformLoad(&scratch_arena.max_missing);
}

/// Merges the ordinary pool's largest shortfall into `destination` with
/// `atomicMax`. Workgroup collective; compute stage only. All lanes pass the
/// same storage atomic and entry-point `ctx` in uniform control flow. Uses one
/// workgroup barrier and at most one storage atomic operation. Initialize the
/// destination to zero before dispatch; read it after GPU completion. Only
/// reporters using the same pool capacity may share this slot. Repeatable;
/// clears neither value and does not publish other storage writes or completion.
/// @scratch bits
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

/// Reserves `length` contiguous atomic 4-byte words, returning the first
/// offset or `ARENA_EXHAUSTED`. Workgroup collective; compute stage only.
/// All lanes pass the same length and entry-point `ctx`. Zero length or
/// exhaustion leaves existing regions unchanged. Contents are uninitialized.
/// Nonzero failures retain the largest shortfall; zero requests do not.
/// Uses two workgroup barriers. Release successful claims in reverse order.
/// @scratch atomic
public fn atomic_scratch_acquire(length: u32, ctx: WorkgroupContext) -> u32 {
    require_workgroup_config();
    // Finish earlier result reads before publishing another claim.
    workgroupBarrier();
    if ctx.index == 0u {
        atomic_scratch_arena.result = ARENA_EXHAUSTED;
        // Subtract first so oversized requests cannot wrap into the arena.
        let remaining = ATOMIC_SCRATCH_SIZE - atomic_scratch_arena.top;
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

/// Releases the most recently acquired atomic region at `first`.
/// Workgroup collective; compute stage only. All lanes pass the same successful,
/// unreleased offset and entry-point `ctx`, after finishing their accesses.
/// Uses two workgroup barriers. Does not clear storage or check ownership.
/// @scratch atomic
public fn atomic_scratch_release(first: u32, ctx: WorkgroupContext) {
    require_workgroup_config();
    workgroupBarrier();
    if ctx.index == 0u {
        atomic_scratch_arena.top = first;
    }
    workgroupBarrier();
}

/// Returns the largest atomic allocation shortfall in 4-byte words,
/// or zero when no nonzero request has failed in this workgroup. Releases do
/// not clear it. Workgroup collective; compute stage only. Every lane passes
/// the entry-point `ctx` in uniform control flow. Uses one workgroup barrier;
/// the result is workgroup-uniform and may guard a branch containing collectives.
/// @scratch atomic
public fn atomic_scratch_max_missing(ctx: WorkgroupContext) -> u32 {
    require_workgroup_config();
    return workgroupUniformLoad(&atomic_scratch_arena.max_missing);
}

/// Merges the atomic pool's largest shortfall into `destination` with
/// `atomicMax`. Workgroup collective; compute stage only. All lanes pass the
/// same storage atomic and entry-point `ctx` in uniform control flow. Uses one
/// workgroup barrier and at most one storage atomic operation. Initialize the
/// destination to zero before dispatch; read it after GPU completion. Only
/// reporters using the same pool capacity may share this slot. Repeatable;
/// clears neither value and does not publish other storage writes or completion.
/// @scratch atomic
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
