//! Temporary memory shared by a compute workgroup and the libraries it calls.
//! Acquire a region before using it, then release it so another operation can
//! reuse the space. Each workgroup has its own buffers, with no host buffer or
//! bind-group entry required for the scratch memory itself.
//!
//! Use of shared scratch buffers is *optional*. They will be compiled out by an
//! optimizing compiler if unused.
//!
//! Every function here requires the WESL `unrestricted_pointer_parameters`
//! flag and a compiler supporting that WGSL language feature. Without the
//! flag, the module provides only the buffers and their capacity overrides.
//!
//! ## Example: Exchanging neighboring values
//!
//! Each invocation calls this helper with its own value and entry-point context.
//! It returns the next invocation's value, wrapping around at the workgroup's
//! end, and needs `WORKGROUP_SIZE` free words at the ordinary buffer's stack end.
//!
//! ```wesl
//! import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
//! import workgroup::arena::allocation_ok;
//! import workgroup::scratch::{scratch, scratch_acquire, scratch_release};
//!
//! public fn next_value(value: u32, ctx: WorkgroupContext) -> u32 {
//!     let region = scratch_acquire(WORKGROUP_SIZE, ctx);
//!     if !allocation_ok(region) {
//!         return 0u;
//!     }
//!
//!     scratch[region.first + ctx.index] = value;
//!     workgroupBarrier();
//!     let neighbor = (ctx.index + 1u) % WORKGROUP_SIZE;
//!     let result = scratch[region.first + neighbor];
//!     scratch_release(region, ctx);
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
//! A successful pool request reserves whole blocks. The returned allocation's
//! `length` includes the extra words from rounding up; you may use them all.
//! Each buffer's pool end has at most
//! 64 blocks. Its block size defaults to the buffer capacity divided by 64,
//! rounded up; set the block size to `0` to disable that end. Only whole blocks
//! fit, so any leftover words at the start remain available to the stack end.
//! Pool requests can reuse free gaps between live pool regions. The nearest
//! live pool region bounds the space available to the stack end.
//!
//! ## Participation and memory lifetime
//!
//! Every public function here is a compute-stage workgroup collective: all
//! invocations must call it in the same order and in uniform control flow
//! (that is, every invocation takes the branch containing the call).
//!
//! - All invocations pass the same length, `Allocation`, or report
//!   destination for each call. Each invocation passes its own entry-point
//!   `ctx` unchanged.
//! - Initialize acquired words before reading them.
//! - Use barriers when sharing data between invocations, both before reading
//!   another invocation's writes and before overwriting words it may still
//!   read.
//! - After all accesses finish, pass the returned `Allocation` to the
//!   matching release function exactly once. Release stack regions most
//!   recent first; release pool regions in any order. Never release a failed
//!   allocation.
//!
//! A region can stay allocated across library calls. You may let a helper use
//! all or part of it, but the helper must finish before you release it. The
//! code that acquired the region retains responsibility for releasing it.
//! Leave enough free space for any
//! additional allocations those calls need.
//!
//! ## When an allocation does not fit
//!
//! Every acquire function returns an `Allocation` from `workgroup::arena`. On
//! success, `first` is the starting word index and `length` is the number of
//! words reserved, which is at least the requested length. A zero-length
//! request or one that cannot fit returns a failed allocation with zero
//! length. Check
//! `allocation_ok(allocation)` from `workgroup::arena` before using the
//! result. Never access memory through a failed allocation or pass it to
//! release.
//!
//! A failed nonzero request records a shortfall in words. A stack request for
//! 96 words with only 32 available records 64 missing words. A pool request
//! records the extra whole blocks needed beyond the longest available run,
//! converted to words and capped at `0xffffffffu`. A disabled pool end records
//! the requested length. Zero-length requests preserve the shortfall record.
//!
//! Call the buffer's `*_max_missing(ctx)` before using allocation-dependent
//! results, especially as indices or values that control later calls. It returns
//! the largest shortfall from either end during this workgroup's lifetime, or
//! zero if no `*_acquire` request failed; failed `*_try_acquire` requests are
//! excluded. Releases and reports preserve it.
//!
//! The `*_try_acquire` functions reserve a region while preserving the shortfall
//! record on failure. Use them to take a larger region when there is room and
//! fall back to a smaller one otherwise. Use `*_acquire` for required allocations
//! so their failures are recorded.
//!
//! Use `*_report_exhaustion` to merge shortfalls into host-readable storage.
//! Give each buffer a separate slot, zero it before dispatch, and ensure all
//! invocations reach reporting even on failure paths. See
//! [allocation failures and retries](../exhaustion.md).
//!
//! A shortfall guides the next capacity choice. A retry may still fail on
//! previously skipped requests or fragmented free blocks. The pool end may
//! also need a larger block size to fit within 64 blocks.


import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::arena::Arena;
@if(unrestricted_pointer_parameters)
import workgroup::arena::{
    Allocation,
    arena_stack_claim, arena_release, arena_pool_claim, arena_pool_free, arena_max_missing,
    arena_report_exhaustion,
};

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

// Allocation state of the two buffers. Their capacities and block sizes come
// from the overrides above, so the arenas need no `arena_init` call.
var<workgroup> scratch_arena: Arena;
var<workgroup> atomic_scratch_arena: Arena;

/// Reserves contiguous words at the stack end of `scratch` and returns an
/// `Allocation` with their starting index and reserved length. On success,
/// `allocation.length` is exactly the requested `length`. Initialize words
/// before reading them.
///
/// Zero length or insufficient space between the stack and pool causes
/// failure. Check `allocation_ok(allocation)` before use. Failed nonzero
/// requests record a shortfall. Zero-length requests preserve the record.
/// The result is workgroup-uniform, so a success check can guard collective calls.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with the same length, passing
/// their own entry-point `ctx` unchanged.
///
/// Uses two workgroup barriers. Pass a successful allocation to
/// [`scratch_release`](#scratch_release) in reverse stack acquisition order.
@if(unrestricted_pointer_parameters)
public fn scratch_acquire(length: u32, ctx: WorkgroupContext) -> Allocation {
    return arena_stack_claim(
        &scratch_arena,
        SCRATCH_SIZE,
        SCRATCH_POOL_BLOCK_WORDS,
        length,
        true,
        ctx,
    );
}

/// Reserves contiguous words at the stack end of `scratch` and returns an
/// `Allocation` with their starting index and reserved length. On success,
/// `allocation.length` is exactly the requested `length`. Initialize words
/// before reading them.
///
/// Zero length or insufficient space between the stack and pool causes
/// failure. Check `allocation_ok(allocation)` before use. The exhaustion
/// record read by `scratch_max_missing` is unchanged. Use this variant to try
/// a larger request before falling back to a smaller one. The result is
/// workgroup-uniform, so a success check can guard collective calls.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with the same length, passing
/// their own entry-point `ctx` unchanged.
///
/// Uses two workgroup barriers. Pass a successful allocation to
/// [`scratch_release`](#scratch_release) in reverse stack acquisition order.
@if(unrestricted_pointer_parameters)
public fn scratch_try_acquire(length: u32, ctx: WorkgroupContext) -> Allocation {
    return arena_stack_claim(
        &scratch_arena,
        SCRATCH_SIZE,
        SCRATCH_POOL_BLOCK_WORDS,
        length,
        false,
        ctx,
    );
}

/// Releases the most recent live stack allocation in `scratch`. Release all
/// later stack allocations first. Earlier stack regions and pool regions
/// remain live.
///
/// Pass the successful `Allocation` returned by
/// [`scratch_acquire`](#scratch_acquire) or `scratch_try_acquire`. All
/// invocations must finish accessing the region first. Release it exactly
/// once; never pass a failed allocation.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with the same allocation, passing
/// their own entry-point `ctx` unchanged.
///
/// Uses two workgroup barriers so the region can be reused safely and preserves
/// its contents. The caller must enforce ownership and release order and
/// synchronize storage-buffer accesses separately.
@if(unrestricted_pointer_parameters)
public fn scratch_release(allocation: Allocation, ctx: WorkgroupContext) {
    arena_release(&scratch_arena, allocation, ctx);
}

/// Reserves contiguous words at the pool end of `scratch` and returns an
/// `Allocation` with their starting index and reserved length. On success,
/// `allocation.length` is the request rounded up to whole blocks. You may use
/// every reserved word. Initialize words before reading them.
///
/// Zero length, a disabled pool, or insufficient contiguous free blocks
/// causes failure. Check `allocation_ok(allocation)` before use. Failed
/// nonzero requests record a shortfall. Zero-length requests preserve the record.
/// The result is workgroup-uniform, so a success check can guard collective calls.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with the same length, passing
/// their own entry-point `ctx` unchanged.
///
/// Uses two workgroup barriers. Pass a successful allocation to
/// [`scratch_pool_release`](#scratch_pool_release) in any order.
@if(unrestricted_pointer_parameters)
public fn scratch_pool_acquire(length: u32, ctx: WorkgroupContext) -> Allocation {
    return arena_pool_claim(
        &scratch_arena,
        SCRATCH_SIZE,
        SCRATCH_POOL_BLOCK_WORDS,
        length,
        true,
        ctx,
    );
}

/// Reserves contiguous words at the pool end of `scratch` and returns an
/// `Allocation` with their starting index and reserved length. On success,
/// `allocation.length` is the request rounded up to whole blocks. You may use
/// every reserved word. Initialize words before reading them.
///
/// Zero length, a disabled pool, or insufficient contiguous free blocks
/// causes failure. Check `allocation_ok(allocation)` before use. The
/// exhaustion record read by `scratch_max_missing` is unchanged. Use this
/// variant to try a larger request before falling back to a smaller one. The
/// result is workgroup-uniform, so a success check can guard collective calls.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with the same length, passing
/// their own entry-point `ctx` unchanged.
///
/// Uses two workgroup barriers. Pass a successful allocation to
/// [`scratch_pool_release`](#scratch_pool_release) in any order.
@if(unrestricted_pointer_parameters)
public fn scratch_pool_try_acquire(length: u32, ctx: WorkgroupContext) -> Allocation {
    return arena_pool_claim(
        &scratch_arena,
        SCRATCH_SIZE,
        SCRATCH_POOL_BLOCK_WORDS,
        length,
        false,
        ctx,
    );
}

/// Releases all blocks reserved by a live pool allocation in `scratch`. Pool
/// allocations may be released in any order. Other regions remain live, and
/// freed blocks next to the stack become available to it again.
///
/// Pass the successful `Allocation` returned by
/// [`scratch_pool_acquire`](#scratch_pool_acquire) or
/// `scratch_pool_try_acquire`. All invocations
/// must finish accessing the region first. Release it exactly once; never
/// pass a failed allocation.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with the same allocation, passing
/// their own entry-point `ctx` unchanged.
///
/// Uses two workgroup barriers so the region can be reused safely and preserves
/// its contents. The caller must enforce ownership and synchronize
/// storage-buffer accesses separately.
@if(unrestricted_pointer_parameters)
public fn scratch_pool_release(allocation: Allocation, ctx: WorkgroupContext) {
    arena_pool_free(&scratch_arena, SCRATCH_SIZE, SCRATCH_POOL_BLOCK_WORDS, allocation, ctx);
}

/// Returns the largest allocation shortfall for `scratch`, in four-byte
/// words, from either end during this workgroup's lifetime. Zero means no
/// `*_acquire` request failed; failed `*_try_acquire` requests are never
/// recorded. Reading, releasing, and reporting preserve it.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// Uses one workgroup barrier. The result is workgroup-uniform, so it can
/// guard a branch containing collective calls.
@if(unrestricted_pointer_parameters)
public fn scratch_max_missing(ctx: WorkgroupContext) -> u32 {
    return arena_max_missing(&scratch_arena, ctx);
}

/// Merges `scratch`'s largest shortfall into `destination` with `atomicMax`.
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
/// reports are safe and preserve both accumulated values.
/// Uses one workgroup barrier and at most one storage atomic operation.
/// Synchronize other storage writes and track dispatch completion separately.
@if(unrestricted_pointer_parameters)
public fn scratch_report_exhaustion(
    destination: ptr<storage, atomic<u32>, read_write>,
    ctx: WorkgroupContext,
) {
    arena_report_exhaustion(&scratch_arena, destination, ctx);
}

/// Reserves contiguous words at the stack end of `atomic_scratch` and returns
/// an `Allocation` with their starting index and reserved length. On success,
/// `allocation.length` is exactly the requested `length`. Initialize with
/// `atomicStore` and use atomic operations for every access.
///
/// Zero length or insufficient space between the stack and pool causes
/// failure. Check `allocation_ok(allocation)` before use. Failed nonzero
/// requests record a shortfall. Zero-length requests preserve the record.
/// The result is workgroup-uniform, so a success check can guard collective calls.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with the same length, passing
/// their own entry-point `ctx` unchanged.
///
/// Uses two workgroup barriers. Pass a successful allocation to
/// [`atomic_scratch_release`](#atomic_scratch_release) in reverse stack
/// acquisition order.
@if(unrestricted_pointer_parameters)
public fn atomic_scratch_acquire(length: u32, ctx: WorkgroupContext) -> Allocation {
    return arena_stack_claim(
        &atomic_scratch_arena,
        ATOMIC_SCRATCH_SIZE,
        ATOMIC_SCRATCH_POOL_BLOCK_WORDS,
        length,
        true,
        ctx,
    );
}

/// Reserves contiguous words at the stack end of `atomic_scratch` and returns
/// an `Allocation` with their starting index and reserved length. On success,
/// `allocation.length` is exactly the requested `length`. Initialize with
/// `atomicStore` and use atomic operations for every access.
///
/// Zero length or insufficient space between the stack and pool causes
/// failure. Check `allocation_ok(allocation)` before use. The exhaustion
/// record read by `atomic_scratch_max_missing` is unchanged. Use this variant
/// to try a larger request before falling back to a smaller one. The result
/// is workgroup-uniform, so a success check can guard collective calls.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with the same length, passing
/// their own entry-point `ctx` unchanged.
///
/// Uses two workgroup barriers. Pass a successful allocation to
/// [`atomic_scratch_release`](#atomic_scratch_release) in reverse stack
/// acquisition order.
@if(unrestricted_pointer_parameters)
public fn atomic_scratch_try_acquire(length: u32, ctx: WorkgroupContext) -> Allocation {
    return arena_stack_claim(
        &atomic_scratch_arena,
        ATOMIC_SCRATCH_SIZE,
        ATOMIC_SCRATCH_POOL_BLOCK_WORDS,
        length,
        false,
        ctx,
    );
}

/// Releases the most recent live stack allocation in `atomic_scratch`.
/// Release all later stack allocations first. Earlier stack regions and pool
/// regions remain live.
///
/// Pass the successful `Allocation` returned by
/// [`atomic_scratch_acquire`](#atomic_scratch_acquire) or
/// `atomic_scratch_try_acquire`. All invocations
/// must finish accessing the region first. Release it exactly once; never
/// pass a failed allocation.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with the same allocation, passing
/// their own entry-point `ctx` unchanged.
///
/// Uses two workgroup barriers so the region can be reused safely and preserves
/// its contents. The caller must enforce ownership and release order and
/// synchronize storage-buffer accesses separately.
@if(unrestricted_pointer_parameters)
public fn atomic_scratch_release(allocation: Allocation, ctx: WorkgroupContext) {
    arena_release(&atomic_scratch_arena, allocation, ctx);
}

/// Reserves contiguous words at the pool end of `atomic_scratch` and returns
/// an `Allocation` with their starting index and reserved length. On success,
/// `allocation.length` is the request rounded up to whole blocks. You may use
/// every reserved word. Initialize with `atomicStore` and use atomic
/// operations for every access.
///
/// Zero length, a disabled pool, or insufficient contiguous free blocks
/// causes failure. Check `allocation_ok(allocation)` before use. Failed
/// nonzero requests record a shortfall. Zero-length requests preserve the record.
/// The result is workgroup-uniform, so a success check can guard collective calls.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with the same length, passing
/// their own entry-point `ctx` unchanged.
///
/// Uses two workgroup barriers. Pass a successful allocation to
/// [`atomic_scratch_pool_release`](#atomic_scratch_pool_release) in any
/// order.
@if(unrestricted_pointer_parameters)
public fn atomic_scratch_pool_acquire(length: u32, ctx: WorkgroupContext) -> Allocation {
    return arena_pool_claim(
        &atomic_scratch_arena,
        ATOMIC_SCRATCH_SIZE,
        ATOMIC_SCRATCH_POOL_BLOCK_WORDS,
        length,
        true,
        ctx,
    );
}

/// Reserves contiguous words at the pool end of `atomic_scratch` and returns
/// an `Allocation` with their starting index and reserved length. On success,
/// `allocation.length` is the request rounded up to whole blocks. You may use
/// every reserved word. Initialize with `atomicStore` and use atomic
/// operations for every access.
///
/// Zero length, a disabled pool, or insufficient contiguous free blocks
/// causes failure. Check `allocation_ok(allocation)` before use. The
/// exhaustion record read by `atomic_scratch_max_missing` is unchanged. Use
/// this variant to try a larger request before falling back to a smaller one.
/// The result is workgroup-uniform, so a success check can guard collective
/// calls.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with the same length, passing
/// their own entry-point `ctx` unchanged.
///
/// Uses two workgroup barriers. Pass a successful allocation to
/// [`atomic_scratch_pool_release`](#atomic_scratch_pool_release) in any
/// order.
@if(unrestricted_pointer_parameters)
public fn atomic_scratch_pool_try_acquire(length: u32, ctx: WorkgroupContext) -> Allocation {
    return arena_pool_claim(
        &atomic_scratch_arena,
        ATOMIC_SCRATCH_SIZE,
        ATOMIC_SCRATCH_POOL_BLOCK_WORDS,
        length,
        false,
        ctx,
    );
}

/// Releases all blocks reserved by a live pool allocation in
/// `atomic_scratch`. Pool allocations may be released in any order. Other
/// regions remain live, and freed blocks next to the stack become available
/// to it again.
///
/// Pass the successful `Allocation` returned by
/// [`atomic_scratch_pool_acquire`](#atomic_scratch_pool_acquire) or
/// `atomic_scratch_pool_try_acquire`. All
/// invocations must finish accessing the region first. Release it exactly
/// once; never pass a failed allocation.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with the same allocation, passing
/// their own entry-point `ctx` unchanged.
///
/// Uses two workgroup barriers so the region can be reused safely and preserves
/// its contents. The caller must enforce ownership and synchronize
/// storage-buffer accesses separately.
@if(unrestricted_pointer_parameters)
public fn atomic_scratch_pool_release(allocation: Allocation, ctx: WorkgroupContext) {
    arena_pool_free(
        &atomic_scratch_arena,
        ATOMIC_SCRATCH_SIZE,
        ATOMIC_SCRATCH_POOL_BLOCK_WORDS,
        allocation,
        ctx,
    );
}

/// Returns the largest allocation shortfall for `atomic_scratch`, in four-byte
/// words, from either end during this workgroup's lifetime. Zero means no
/// `*_acquire` request failed; failed `*_try_acquire` requests are never
/// recorded. Reading, releasing, and reporting preserve it.
///
/// Follow the [participation rules](#participation-and-memory-lifetime): all
/// invocations call in uniform control flow with identical arguments, except
/// for each invocation's unchanged entry-point `ctx`.
/// Uses one workgroup barrier. The result is workgroup-uniform, so it can
/// guard a branch containing collective calls.
@if(unrestricted_pointer_parameters)
public fn atomic_scratch_max_missing(ctx: WorkgroupContext) -> u32 {
    return arena_max_missing(&atomic_scratch_arena, ctx);
}

/// Merges `atomic_scratch`'s largest shortfall into `destination` with `atomicMax`.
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
/// reports are safe and preserve both accumulated values.
/// Uses one workgroup barrier and at most one storage atomic operation.
/// Synchronize other storage writes and track dispatch completion separately.
@if(unrestricted_pointer_parameters)
public fn atomic_scratch_report_exhaustion(
    destination: ptr<storage, atomic<u32>, read_write>,
    ctx: WorkgroupContext,
) {
    arena_report_exhaustion(&atomic_scratch_arena, destination, ctx);
}
