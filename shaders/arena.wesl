//! Allocation of reusable regions in a caller-owned workgroup array. Cooperating
//! functions can share the array instead of each declaring separate storage.
//! `workgroup::scratch` provides built-in arrays and arenas when caller-owned
//! storage is not needed.
//!
//! An arena supports two allocation lifetimes in the same array:
//!
//! - Stack: temporary regions, released in reverse acquisition order.
//! - Pool (heap): runs of fixed-size blocks, released in any order.
//!
//! The stack grows from the start of the buffer; the pool grows from the end.
//! They share the available space without overlapping live allocations. With no
//! pool claims, the stack can use the entire buffer.
//!
//! ![Stack and pool growing toward each other in a shared buffer](../assets/workgroup-arena.svg)
//!
//! ### Backing storage and participation
//!
//! The caller owns an `Arena` and a separate backing array in workgroup memory.
//! `arena_init` initializes the allocation state; it does not own or clear the
//! array. Allocation, release and reporting require an initialized arena.
//!
//! - Capacity, lengths and offsets are measured in array elements, not bytes.
//!   The array may hold `u32`, `atomic<u32>`, or another element type.
//! - Each buffer has one arena. Its 32 bytes of metadata must be outside the
//!   managed space; the backing array must contain at least `capacity` elements.
//! - `WORKGROUP_SIZE` must match the entry point's total invocation count.
//!   The API requires the WESL `unrestricted_pointer_parameters` flag and a
//!   compiler supporting that WGSL language feature.
//! - Every arena operation is a workgroup collective for the compute stage.
//!   All invocations call in the same order, in workgroup-uniform control flow,
//!   with identical arguments and the entry point's `WorkgroupContext` unchanged.
//!
//! Both acquire functions return the region's first index, or `ARENA_EXHAUSTED`
//! for a zero-length request or a request that cannot fit. Failure leaves live
//! claims unchanged. The result is uniform, including for WGSL's uniformity
//! analysis, so it can guard a branch containing collective calls.
//! `arena_try_acquire` and `arena_pool_try_acquire` do the same but leave the
//! exhaustion record unchanged on failure, for callers that fall back to a
//! smaller request.
//!
//! ### Allocation lifetime
//!
//! A successful allocation reserves an uninitialized region. The caller must
//! initialize elements before reading them and provide barriers for data
//! exchanged between invocations. Helpers may borrow the region, but all
//! accesses must finish before its owner releases it exactly once. Offsets and
//! `BufferSlice` copies become invalid on release. `ARENA_EXHAUSTED` is not a
//! live allocation and must never be released.
//!
//! Release synchronizes workgroup memory before reuse; it does not synchronize
//! storage-buffer writes. Ownership, release order and buffer accesses are caller
//! responsibilities, not runtime checks. Arenas do not allocate per invocation or
//! coordinate different workgroups.
//!
//! ### Stack allocation
//!
//! The stack suits temporary storage whose lifetimes nest, such as a helper's
//! workspace released before the helper returns. `arena_acquire` reserves
//! `length` elements starting at the returned index, with no alignment padding.
//! `arena_release` releases the most recent live stack claim.
//! `BufferSlice(first, length)` describes a region for helpers that borrow it.
//!
//! In this example, each invocation reads its neighbour's value through a
//! temporary shared region, wrapping the last invocation to the first. The
//! example requires one dispatched workgroup, `WORKGROUP_SIZE` output elements,
//! and a host-supplied `WORKGROUP_SIZE`. A block size of `0u` disables the pool.
//!
//! ```wesl
//! public import workgroup::context::WORKGROUP_SIZE;
//! import workgroup::context::WorkgroupContext;
//! import workgroup::arena::{
//!     Arena, ARENA_EXHAUSTED, arena_init, arena_acquire, arena_release,
//! };
//!
//! var<workgroup> arena: Arena;
//! var<workgroup> buffer: array<u32, WORKGROUP_SIZE>;
//! @group(0) @binding(0) var<storage, read_write> output: array<u32>;
//!
//! @compute @workgroup_size(WORKGROUP_SIZE)
//! fn main(ctx: WorkgroupContext) {
//!     arena_init(&arena, WORKGROUP_SIZE, 0u, ctx);
//!     let first = arena_acquire(&arena, WORKGROUP_SIZE, ctx);
//!     if first != ARENA_EXHAUSTED {
//!         buffer[first + ctx.index] = 10u + ctx.index;
//!         workgroupBarrier();
//!         output[ctx.index] = buffer[first + (ctx.index + 1u) % WORKGROUP_SIZE];
//!         arena_release(&arena, first, ctx);
//!     }
//! }
//! ```
//!
//! Nested calls may acquire more space while the caller's region stays live.
//! An inner claim must be released before its outer claim; their combined
//! lengths count toward the required free capacity.
//!
//! ### Pool allocation
//!
//! The pool suits regions whose lifetimes do not follow stack order. For example,
//! two collections may share an arena while either one can be destroyed first.
//! `arena_pool_acquire` reserves a region; `arena_pool_release` releases it.
//!
//! - Requests round up to whole blocks of `block_words` elements, as set by
//!   `arena_init`. Even a one-element claim uses a whole block.
//! - The pool holds at most `ARENA_POOL_MAX_BLOCKS` (64) blocks. Any remaining
//!   capacity is available only to the stack. A block size of zero disables it.
//! - Blocks are numbered from the buffer's end: block `0` holds its last
//!   `block_words` elements. Allocation chooses the lowest-numbered free run
//!   that fits above the stack.
//! - Release requires the original offset and requested length. Pool claims may
//!   be released in any order, independently of stack claims. Free space at the
//!   pool's edge becomes available to the stack again.
//!
//! The following example demonstrates out-of-order release: `older` is released
//! while `newer` stays live, and `reused` occupies the freed space. The output
//! combines values from the two remaining regions. Each block holds one value
//! per invocation. The example requires one dispatched workgroup,
//! `WORKGROUP_SIZE` output elements, and a host-supplied `WORKGROUP_SIZE`.
//!
//! ```wesl
//! public import workgroup::context::WORKGROUP_SIZE;
//! import workgroup::context::WorkgroupContext;
//! import workgroup::arena::{
//!     Arena, ARENA_EXHAUSTED, arena_init, arena_pool_acquire, arena_pool_release,
//! };
//!
//! var<workgroup> arena: Arena;
//! var<workgroup> buffer: array<u32, 2u * WORKGROUP_SIZE>;
//! @group(0) @binding(0) var<storage, read_write> output: array<u32>;
//!
//! @compute @workgroup_size(WORKGROUP_SIZE)
//! fn main(ctx: WorkgroupContext) {
//!     arena_init(&arena, 2u * WORKGROUP_SIZE, WORKGROUP_SIZE, ctx);
//!     let older = arena_pool_acquire(&arena, WORKGROUP_SIZE, ctx);
//!     if older != ARENA_EXHAUSTED {
//!         let newer = arena_pool_acquire(&arena, WORKGROUP_SIZE, ctx);
//!         if newer != ARENA_EXHAUSTED {
//!             buffer[newer + ctx.index] = 10u + ctx.index;
//!             arena_pool_release(&arena, older, WORKGROUP_SIZE, ctx);
//!
//!             let reused = arena_pool_acquire(&arena, WORKGROUP_SIZE, ctx);
//!             if reused != ARENA_EXHAUSTED {
//!                 buffer[reused + ctx.index] = 20u + ctx.index;
//!                 workgroupBarrier();
//!                 let next = (ctx.index + 1u) % WORKGROUP_SIZE;
//!                 output[ctx.index] = buffer[newer + next] + buffer[reused + next];
//!                 arena_pool_release(&arena, reused, WORKGROUP_SIZE, ctx);
//!             }
//!             arena_pool_release(&arena, newer, WORKGROUP_SIZE, ctx);
//!         } else {
//!             arena_pool_release(&arena, older, WORKGROUP_SIZE, ctx);
//!         }
//!     }
//! }
//! ```
//!
//! ### Exhaustion reporting
//!
//! An arena records the largest shortfall from failed nonzero requests, in
//! backing-array elements:
//!
//! - Stack: requested length minus available space.
//! - Pool: requested blocks minus the longest reachable free run, measured in
//!   whole blocks. A disabled pool records the full requested length.
//!
//! `arena_max_missing` reads the value collectively; `arena_report_exhaustion`
//! merges it into a storage atomic so the host can detect allocation failures.
//! Zero means no nonzero request has failed since initialization. Releases and
//! reporting keep the record; `arena_init` clears it, so reporting must precede
//! reinitialization when the previous record is needed.
//! Zero-length requests do not affect the record.
//!
//! Each independently sized arena needs its own report slot, initialized to zero
//! before dispatch. Workgroups with the same capacity and element units may share
//! a slot. The host can read the report after GPU completion.
//!
//! The report measures observed shortfalls, not allocations skipped after a
//! failure. Adding that much capacity may still be insufficient: pool free space
//! can be fragmented, and the 64-block limit still applies.
//!
import workgroup::context::{WorkgroupContext, require_workgroup_config};

/// A contiguous region of a caller-owned buffer, measured in elements.
/// This descriptor holds no buffer reference and performs no bounds checks.
public struct BufferSlice {
    /// Index of the first element in the backing buffer.
    first: u32,
    /// Number of elements in the region.
    length: u32,
}

/// Returned by `arena_acquire` and `arena_pool_acquire` when the requested
/// length is zero or does not fit. Never a successful allocation offset, even
/// at capacity `0xffffffffu`.
public const ARENA_EXHAUSTED: u32 = 0xffffffffu;

/// The most blocks a pool can hand out at once, whatever the arena's capacity.
public const ARENA_POOL_MAX_BLOCKS: u32 = 64u;

/// Caller-owned workgroup allocation state. Declare `var<workgroup> arena: Arena;`
/// and initialize with `arena_init`. Do not read or modify its fields directly.
public struct Arena {
    /// Internal capacity in backing-buffer elements.
    capacity: u32,
    /// Internal end of the most recently acquired stack region.
    top: u32,
    /// Internal publication slot for the collective acquisition result.
    result: u32,
    /// Largest failed nonzero request's shortfall, in backing-buffer elements.
    max_missing: u32,
    /// Internal pool block size in backing-buffer elements; zero disables the pool.
    block_words: u32,
    /// Internal number of blocks from the top up to the highest used block.
    pool_blocks: u32,
    /// Internal used flags of pool blocks `0` to `31`, one bit per block.
    used_lo: u32,
    /// Internal used flags of pool blocks `32` to `63`, one bit per block.
    used_hi: u32,
}

// Whether block `b` (below 64) is marked used in the bitmap `used`.
fn arena_pool_block_used(used: vec2u, b: u32) -> bool {
    let word = select(used.x, used.y, b >= 32u);
    return (word & (1u << (b & 31u))) != 0u;
}

// Returns `used` with block `b` (below 64) set to `value`.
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

// The number of blocks up to and including the highest used block, or zero.
fn arena_pool_extent(used: vec2u) -> u32 {
    if used.y != 0u {
        return 33u + firstLeadingBit(used.y);
    }
    if used.x != 0u {
        return 1u + firstLeadingBit(used.x);
    }
    return 0u;
}

// The number of `block`-element blocks needed to hold `length` elements.
// Requires `block > 0`; does not overflow.
fn arena_pool_blocks_for(length: u32, block: u32) -> u32 {
    return length / block + select(0u, 1u, length % block != 0u);
}

/// Initializes an empty arena with `capacity` backing-array elements.
/// Set `block_words` to the pool block size in elements, or `0u` to disable the
/// pool. Capacity may be zero. Clears the exhaustion record, not the array.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// arena, capacity and block size in uniform control flow, with the entry point's
/// `ctx` unchanged. `WORKGROUP_SIZE` must match the entry point's total invocations.
///
/// - The backing array must have at least `capacity` elements and must not overlap
///   the arena metadata.
/// - Release all live claims before reinitializing.
/// - Uses two workgroup barriers.
@if(unrestricted_pointer_parameters)
public fn arena_init(
    arena: ptr<workgroup, Arena>,
    capacity: u32,
    block_words: u32,
    ctx: WorkgroupContext,
) {
    require_workgroup_config();
    workgroupBarrier();
    if ctx.index == 0u {
        (*arena).capacity = capacity;
        (*arena).top = 0u;
        (*arena).result = ARENA_EXHAUSTED;
        (*arena).max_missing = 0u;
        (*arena).block_words = block_words;
        (*arena).pool_blocks = 0u;
        (*arena).used_lo = 0u;
        (*arena).used_hi = 0u;
    }
    workgroupBarrier();
}

/// Reserves `length` contiguous stack elements and returns their first index.
/// Returns `ARENA_EXHAUSTED` for zero length or insufficient space between the
/// stack and pool. Failure leaves existing claims and the cursor unchanged.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// initialized arena and length in uniform control flow, with the entry point's
/// `ctx` unchanged.
///
/// - The result is workgroup-uniform and may guard collective calls.
/// - The region is uninitialized and does not overlap live claims. Release it
///   with `arena_release` in reverse stack acquisition order.
/// - Arithmetic does not wrap, even at capacity `0xffffffffu`.
/// - Failed nonzero requests update the exhaustion record; zero length does not.
/// - Uses two workgroup barriers.
@if(unrestricted_pointer_parameters)
public fn arena_acquire(arena: ptr<workgroup, Arena>, length: u32, ctx: WorkgroupContext) -> u32 {
    return arena_stack_claim(arena, (*arena).capacity, (*arena).block_words, length, true, ctx);
}

/// Reserves `length` contiguous stack elements when they are free and returns
/// their first index, as `arena_acquire` does, but leaves the exhaustion record
/// unchanged when they are not. Returns `ARENA_EXHAUSTED` for zero length or
/// insufficient space between the stack and pool. Use it to take a larger
/// region when there is room and fall back to a smaller one otherwise.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// initialized arena and length in uniform control flow, with the entry point's
/// `ctx` unchanged.
///
/// - The result is workgroup-uniform and may guard collective calls.
/// - The region is uninitialized and does not overlap live claims. Release it
///   with `arena_release` in reverse stack acquisition order.
/// - Failure leaves existing claims and the cursor unchanged.
/// - Uses two workgroup barriers.
@if(unrestricted_pointer_parameters)
public fn arena_try_acquire(
    arena: ptr<workgroup, Arena>,
    length: u32,
    ctx: WorkgroupContext,
) -> u32 {
    return arena_stack_claim(arena, (*arena).capacity, (*arena).block_words, length, false, ctx);
}

/// Reserves `length` contiguous stack elements in an arena whose capacity and
/// pool block size you pass on every call, and returns their first index.
/// Use it, with `arena_pool_claim` and `arena_pool_free`, for an arena whose
/// size is a constant such as a pipeline override: a zero-initialized `Arena`
/// then needs no `arena_init` call. `workgroup::scratch` manages its buffers
/// this way. Otherwise prefer `arena_acquire` and `arena_try_acquire`.
///
/// Returns `ARENA_EXHAUSTED` for zero length or insufficient space between the
/// stack and pool. Failure leaves existing claims and the cursor unchanged.
/// With `record` true, a failed nonzero request updates the exhaustion record,
/// as `arena_acquire` does; with `record` false it does not, as
/// `arena_try_acquire`.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// arena and arguments in uniform control flow, with the entry point's `ctx`
/// unchanged.
///
/// - Pass the same `capacity` and `block_words` to every call on this arena.
///   The arena's own capacity and block size, as set by `arena_init`, are not
///   read; do not mix these functions with the ones that read them.
/// - The backing array must have at least `capacity` elements.
/// - The result is workgroup-uniform and may guard collective calls.
/// - The region is uninitialized and does not overlap live claims. Release it
///   with `arena_release` in reverse stack acquisition order.
/// - Uses two workgroup barriers.
@if(unrestricted_pointer_parameters)
public fn arena_stack_claim(
    arena: ptr<workgroup, Arena>,
    capacity: u32,
    block_words: u32,
    length: u32,
    record: bool,
    ctx: WorkgroupContext,
) -> u32 {
    require_workgroup_config();
    // Finish earlier result reads before publishing another claim.
    workgroupBarrier();
    if ctx.index == 0u {
        (*arena).result = ARENA_EXHAUSTED;
        // The stack may grow up to the lowest word of the pool's highest block.
        let limit = capacity - (*arena).pool_blocks * block_words;
        // Subtract first so oversized requests cannot wrap into the arena.
        let remaining = limit - (*arena).top;
        if length > remaining {
            if record {
                (*arena).max_missing = max((*arena).max_missing, length - remaining);
            }
        } else if length > 0u {
            (*arena).result = (*arena).top;
            (*arena).top += length;
        }
    }
    return workgroupUniformLoad(&(*arena).result);
}

/// Releases the most recently acquired live stack region at `first`.
/// Earlier stack regions and all pool claims remain live.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// initialized arena and first index in uniform control flow, with the entry
/// point's `ctx` unchanged.
///
/// Caller preconditions, not runtime checks:
///
/// - `first` is a successful, unreleased `arena_acquire` result from this arena.
///   Never pass `ARENA_EXHAUSTED`.
/// - All later stack claims have been released.
/// - Every invocation has finished accessing the region.
///
/// Uses two workgroup barriers to protect the last accesses and publish the
/// freed space. Does not clear the array or synchronize storage-buffer accesses.
@if(unrestricted_pointer_parameters)
public fn arena_release(arena: ptr<workgroup, Arena>, first: u32, ctx: WorkgroupContext) {
    require_workgroup_config();
    workgroupBarrier();
    if ctx.index == 0u {
        (*arena).top = first;
    }
    workgroupBarrier();
}

/// Reserves enough whole pool blocks for `length` elements and returns their
/// first index. Returns `ARENA_EXHAUSTED` for zero length, a disabled pool, or
/// no contiguous free run that fits above the stack.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// initialized arena and length in uniform control flow, with the entry point's
/// `ctx` unchanged.
///
/// - The result is workgroup-uniform and may guard collective calls.
/// - The claim owns `length` rounded up to a multiple of the block size, starting
///   at the returned index. It is uninitialized and does not overlap live claims.
/// - Release with `arena_pool_release` in any order, using the original length.
/// - Failure leaves all claims unchanged. Failed nonzero requests update the
///   record described under "Exhaustion reporting"; zero length does not.
/// - Uses two workgroup barriers.
@if(unrestricted_pointer_parameters)
public fn arena_pool_acquire(
    arena: ptr<workgroup, Arena>,
    length: u32,
    ctx: WorkgroupContext,
) -> u32 {
    return arena_pool_claim(arena, (*arena).capacity, (*arena).block_words, length, true, ctx);
}

/// Reserves enough whole pool blocks for `length` elements when a run of them
/// is free and returns their first index, as `arena_pool_acquire` does, but
/// leaves the exhaustion record unchanged when none is. Returns
/// `ARENA_EXHAUSTED` for zero length, a disabled pool, or no contiguous free
/// run that fits above the stack.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// initialized arena and length in uniform control flow, with the entry point's
/// `ctx` unchanged.
///
/// - The result is workgroup-uniform and may guard collective calls.
/// - The claim owns `length` rounded up to a multiple of the block size, starting
///   at the returned index. It is uninitialized and does not overlap live claims.
/// - Release with `arena_pool_release` in any order, using the original length.
/// - Failure leaves all claims unchanged.
/// - Uses two workgroup barriers.
@if(unrestricted_pointer_parameters)
public fn arena_pool_try_acquire(
    arena: ptr<workgroup, Arena>,
    length: u32,
    ctx: WorkgroupContext,
) -> u32 {
    return arena_pool_claim(arena, (*arena).capacity, (*arena).block_words, length, false, ctx);
}

/// Reserves enough whole pool blocks for `length` elements in an arena whose
/// capacity and pool block size you pass on every call, and returns their
/// first index. See `arena_stack_claim` for when to use this form; otherwise
/// prefer `arena_pool_acquire` and `arena_pool_try_acquire`.
///
/// Returns `ARENA_EXHAUSTED` for zero length, a `block_words` of zero, or no
/// contiguous free run that fits above the stack. Failure leaves all claims
/// unchanged. With `record` true, a failed nonzero request updates the
/// exhaustion record, as `arena_pool_acquire` does; with `record` false it
/// does not, as `arena_pool_try_acquire`.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// arena and arguments in uniform control flow, with the entry point's `ctx`
/// unchanged.
///
/// - Pass the same `capacity` and `block_words` to every call on this arena.
/// - The result is workgroup-uniform and may guard collective calls.
/// - The claim owns `length` rounded up to a multiple of the block size, starting
///   at the returned index. It is uninitialized and does not overlap live claims.
/// - Release with `arena_pool_free` in any order, using the original length.
/// - Uses two workgroup barriers.
@if(unrestricted_pointer_parameters)
public fn arena_pool_claim(
    arena: ptr<workgroup, Arena>,
    capacity: u32,
    block_words: u32,
    length: u32,
    record: bool,
    ctx: WorkgroupContext,
) -> u32 {
    require_workgroup_config();
    // Finish earlier result reads before publishing another claim.
    workgroupBarrier();
    if ctx.index == 0u {
        (*arena).result = ARENA_EXHAUSTED;
        let block = block_words;
        if length > 0u && block == 0u {
            // A disabled pool can hold nothing.
            if record {
                (*arena).max_missing = max((*arena).max_missing, length);
            }
        } else if length > 0u {
            let needed = arena_pool_blocks_for(length, block);
            // Blocks whose words lie wholly above the stack.
            let reachable = min(ARENA_POOL_MAX_BLOCKS, (capacity - (*arena).top) / block);
            var used = vec2u((*arena).used_lo, (*arena).used_hi);

            // Find the lowest run of `needed` clear blocks, and the longest run.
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
                if record {
                    // Words still missing from the longest run, saturating at u32.
                    let short_blocks = needed - longest;
                    let missing = select(
                            short_blocks * block,
                            0xffffffffu,
                            short_blocks > 0xffffffffu / block,
                        );
                    (*arena).max_missing = max((*arena).max_missing, missing);
                }
            } else {
                for(var b = found; b < found + needed; b++) {
                    used = arena_pool_mark(used, b, true);
                }
                (*arena).used_lo = used.x;
                (*arena).used_hi = used.y;
                (*arena).pool_blocks = max((*arena).pool_blocks, found + needed);
                (*arena).result = capacity - (found + needed) * block;
            }
        }
    }
    return workgroupUniformLoad(&(*arena).result);
}

/// Releases the pool claim at `first`, acquired with `length` elements.
/// Other pool and stack claims may remain live. Free blocks at the pool's edge
/// become available to the stack again.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// initialized arena, first index and length in uniform control flow, with the
/// entry point's `ctx` unchanged.
///
/// Caller preconditions, not runtime checks:
///
/// - `first` is a successful, unreleased `arena_pool_acquire` result from this
///   arena. Never pass `ARENA_EXHAUSTED`.
/// - `length` is the original requested length, before rounding to whole blocks.
/// - Every invocation has finished accessing the region.
///
/// Uses two workgroup barriers. Does not clear the array or synchronize
/// storage-buffer accesses.
@if(unrestricted_pointer_parameters)
public fn arena_pool_release(
    arena: ptr<workgroup, Arena>,
    first: u32,
    length: u32,
    ctx: WorkgroupContext,
) {
    arena_pool_free(arena, (*arena).capacity, (*arena).block_words, first, length, ctx);
}

/// Releases the pool claim at `first`, acquired with `length` elements by
/// `arena_pool_claim`, in an arena whose capacity and pool block size you pass
/// on every call. Other pool and stack claims may remain live. Free blocks at
/// the pool's edge become available to the stack again.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// arena and arguments in uniform control flow, with the entry point's `ctx`
/// unchanged.
///
/// Caller preconditions, not runtime checks:
///
/// - `capacity` and `block_words` are the values passed when the claim was made.
/// - `first` is a successful, unreleased `arena_pool_claim` result from this
///   arena. Never pass `ARENA_EXHAUSTED`.
/// - `length` is the original requested length, before rounding to whole blocks.
/// - Every invocation has finished accessing the region.
///
/// Uses two workgroup barriers. Does not clear the array or synchronize
/// storage-buffer accesses.
@if(unrestricted_pointer_parameters)
public fn arena_pool_free(
    arena: ptr<workgroup, Arena>,
    capacity: u32,
    block_words: u32,
    first: u32,
    length: u32,
    ctx: WorkgroupContext,
) {
    require_workgroup_config();
    workgroupBarrier();
    if ctx.index == 0u {
        let block = block_words;
        let count = arena_pool_blocks_for(length, block);
        // The returned word is the low end of the run's highest block.
        let low = (capacity - first) / block - count;
        var used = vec2u((*arena).used_lo, (*arena).used_hi);
        for(var b = low; b < low + count; b++) {
            used = arena_pool_mark(used, b, false);
        }
        (*arena).used_lo = used.x;
        (*arena).used_hi = used.y;
        // Free blocks at the edge return to the stack.
        (*arena).pool_blocks = arena_pool_extent(used);
    }
    workgroupBarrier();
}

/// Returns the largest allocation shortfall since `arena_init`, measured in
/// backing-array elements. Returns zero if no nonzero request has failed.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// initialized arena in uniform control flow, with the entry point's `ctx`
/// unchanged. Uses one workgroup barrier and returns a workgroup-uniform value.
/// Does not clear the record.
@if(unrestricted_pointer_parameters)
public fn arena_max_missing(arena: ptr<workgroup, Arena>, ctx: WorkgroupContext) -> u32 {
    require_workgroup_config();
    return workgroupUniformLoad(&(*arena).max_missing);
}

/// Merges the arena's largest shortfall into `destination` using `atomicMax`.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// initialized arena and storage atomic in uniform control flow, with the entry
/// point's `ctx` unchanged. Uses one workgroup barrier and at most one storage
/// atomic operation.
///
/// - Initialize `destination` to zero before dispatch; read it after GPU completion.
/// - Reporters sharing a destination must use the same capacity and element units.
/// - Repeated reports are safe and clear neither value.
/// - Reporting does not publish other storage writes or signal dispatch completion.
@if(unrestricted_pointer_parameters)
public fn arena_report_exhaustion(
    arena: ptr<workgroup, Arena>,
    destination: ptr<storage, atomic<u32>, read_write>,
    ctx: WorkgroupContext,
) {
    let missing = arena_max_missing(arena, ctx);
    if ctx.index == 0u && missing != 0u {
        atomicMax(destination, missing);
    }
}
