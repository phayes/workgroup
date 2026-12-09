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
//! Stack and pool acquire functions return an `Allocation` with a `first`
//! index and a `length`, both measured in array elements. On success,
//! `length` is the number of elements reserved: exactly the request for the
//! stack, or rounded up to whole blocks for the pool. You may use the entire
//! returned region.
//!
//! Check the result with `allocation_ok(allocation)` before using it.
//! Every invocation receives the same result, which WGSL treats as uniform,
//! so a success check can guard collective calls. The `arena_try_acquire` and
//! `arena_pool_try_acquire` variants also leave the exhaustion record
//! unchanged on failure; use them when you can fall back to a smaller request.
//!
//! ### Allocation lifetime
//!
//! Acquiring a region does not initialize its contents. Write each element
//! before reading it, and use barriers when exchanging data between
//! invocations.
//!
//! Once all invocations and any helpers have finished using the region, pass
//! the returned `Allocation` to the matching release function exactly once. After release, no one may access the region through
//! that allocation, a copy, or an offset into it: the space may be reused.
//! Never release a failed allocation.
//!
//! Release synchronizes workgroup memory before reuse, but does not
//! synchronize storage-buffer writes. The caller must follow the release
//! order and access only live regions; these rules are not checked at
//! runtime. An arena shares memory within one workgroup, not between
//! workgroups or as separate allocations for each invocation.
//!
//! ### Stack allocation
//!
//! Use the stack for temporary storage that is released in reverse
//! acquisition order. For example, a helper can acquire workspace and release
//! it before returning to its caller. `arena_acquire` reserves exactly
//! `length` elements with no alignment padding. Pass the most recent live
//! stack allocation to `arena_release`.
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
//!     Arena, allocation_ok, arena_init, arena_acquire, arena_release,
//! };
//!
//! var<workgroup> arena: Arena;
//! var<workgroup> buffer: array<u32, WORKGROUP_SIZE>;
//! @group(0) @binding(0) var<storage, read_write> output: array<u32>;
//!
//! @compute @workgroup_size(WORKGROUP_SIZE)
//! fn main(ctx: WorkgroupContext) {
//!     arena_init(&arena, WORKGROUP_SIZE, 0u, ctx);
//!     let region = arena_acquire(&arena, WORKGROUP_SIZE, ctx);
//!     if allocation_ok(region) {
//!         buffer[region.first + ctx.index] = 10u + ctx.index;
//!         workgroupBarrier();
//!         output[ctx.index] = buffer[region.first + (ctx.index + 1u) % WORKGROUP_SIZE];
//!         arena_release(&arena, region, ctx);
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
//!   `arena_init`. For example, requesting 5 elements with a block size of 4
//!   reserves 8. The returned allocation's `length` includes all reserved
//!   elements, and you may use all of them.
//! - The pool holds at most `ARENA_POOL_MAX_BLOCKS` (64) blocks. Any remaining
//!   capacity is available only to the stack. A block size of zero disables it.
//! - Blocks are numbered from the buffer's end: block `0` holds its last
//!   `block_words` elements. Allocation chooses the lowest-numbered free run
//!   that fits above the stack.
//! - Pass the returned `Allocation` to `arena_pool_release`. Pool
//!   allocations may be released in any order, independently of stack
//!   allocations. Freed blocks next to the stack become available to it
//!   again.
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
//!     Arena, allocation_ok, arena_init, arena_pool_acquire, arena_pool_release,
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
//!     if allocation_ok(older) {
//!         let newer = arena_pool_acquire(&arena, WORKGROUP_SIZE, ctx);
//!         if allocation_ok(newer) {
//!             buffer[newer.first + ctx.index] = 10u + ctx.index;
//!             arena_pool_release(&arena, older, ctx);
//!
//!             let reused = arena_pool_acquire(&arena, WORKGROUP_SIZE, ctx);
//!             if allocation_ok(reused) {
//!                 buffer[reused.first + ctx.index] = 20u + ctx.index;
//!                 workgroupBarrier();
//!                 let next = (ctx.index + 1u) % WORKGROUP_SIZE;
//!                 output[ctx.index] = buffer[newer.first + next] + buffer[reused.first + next];
//!                 arena_pool_release(&arena, reused, ctx);
//!             }
//!             arena_pool_release(&arena, newer, ctx);
//!         } else {
//!             arena_pool_release(&arena, older, ctx);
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
//! Zero means no `*_acquire` request has failed since initialization; failed
//! `*_try_acquire` requests are never recorded. Releases and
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

/// The result of reserving a region in a backing array. Check
/// `allocation_ok(allocation)` before accessing the region or releasing
/// it.
///
/// On success, indices from `first` through `first + length - 1` belong to
/// the region. Keep this value unchanged and pass it to the matching release
/// function exactly once, after all accesses have finished.
///
/// This value does not identify its arena or array. The caller must use it
/// with the same storage it was acquired from; ownership and bounds are not
/// checked.
public struct Allocation {
    /// Index of the first reserved element in the backing array.
    /// `ARENA_EXHAUSTED` if the request failed.
    first: u32,
    /// Number of elements actually reserved. On success, this is never less
    /// than the requested length and may be more: currently the exact request
    /// for the stack, or the request rounded up to whole pool blocks.
    /// Zero if the request failed.
    length: u32,
}

/// Value of `Allocation.first` when a request fails. No successful allocation
/// starts at this index. Use `allocation_ok` to check an acquire result.
public const ARENA_EXHAUSTED: u32 = 0xffffffffu;

/// Returns `true` if an acquire request succeeded and `allocation` describes
/// a reserved region. Returns `false` if the request failed, reserving no
/// elements; this includes zero-length requests. Check the returned
/// allocation before using it: only an allocation that is ok may be used to
/// access memory or passed to release.
public fn allocation_ok(allocation: Allocation) -> bool {
    return allocation.first != ARENA_EXHAUSTED;
}

/// The most blocks a pool can hand out at once, whatever the arena's capacity.
public const ARENA_POOL_MAX_BLOCKS: u32 = 64u;

/// Caller-owned workgroup allocation state. Declare `var<workgroup> arena: Arena;`
/// and initialize with `arena_init`. Do not read or modify its fields directly.
public struct Arena {
    /// Internal capacity in backing-buffer elements.
    capacity: u32,
    /// Internal end of the most recently acquired stack region.
    top: u32,
    /// Internal result shared by all invocations after an acquire call.
    result: Allocation,
    /// Largest failed nonzero request's shortfall, in backing-buffer elements.
    max_missing: u32,
    /// Internal pool block size in backing-buffer elements; zero disables the pool.
    block_words: u32,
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
        (*arena).result = Allocation(ARENA_EXHAUSTED, 0u);
        (*arena).max_missing = 0u;
        (*arena).block_words = block_words;
        (*arena).used_lo = 0u;
        (*arena).used_hi = 0u;
    }
    workgroupBarrier();
}

/// Reserves exactly `length` contiguous array elements at the stack end and
/// returns their first index and reserved length as an `Allocation`.
///
/// Zero length or insufficient space between the stack and pool causes
/// failure. Check `allocation_ok(allocation)` before use. Failed nonzero
/// requests update the exhaustion record; zero-length requests do not.
///
/// Workgroup collective; compute stage only. All invocations must call in
/// uniform control flow with the same arena and arguments, passing their own
/// entry-point `ctx` unchanged. Initialize the arena with `arena_init` first.
///
/// - The result is workgroup-uniform, so a success check may guard collective
///   calls.
/// - The region does not overlap live allocations. Initialize elements before
///   reading them.
/// - Pass the returned allocation to `arena_release` in reverse
///   stack acquisition order.
/// - Uses two workgroup barriers.
@if(unrestricted_pointer_parameters)
public fn arena_acquire(
    arena: ptr<workgroup, Arena>,
    length: u32,
    ctx: WorkgroupContext,
) -> Allocation {
    return arena_stack_claim(arena, (*arena).capacity, (*arena).block_words, length, true, ctx);
}

/// Reserves exactly `length` contiguous array elements at the stack end and
/// returns their first index and reserved length as an `Allocation`.
///
/// Zero length or insufficient space between the stack and pool causes
/// failure. Check `allocation_ok(allocation)` before use. The exhaustion
/// record is unchanged, even on failure. Use this variant to try a larger
/// request before falling back to a smaller one.
///
/// Workgroup collective; compute stage only. All invocations must call in
/// uniform control flow with the same arena and arguments, passing their own
/// entry-point `ctx` unchanged. Initialize the arena with `arena_init` first.
///
/// - The result is workgroup-uniform, so a success check may guard collective
///   calls.
/// - The region does not overlap live allocations. Initialize elements before
///   reading them.
/// - Pass the returned allocation to `arena_release` in reverse
///   stack acquisition order.
/// - Uses two workgroup barriers.
@if(unrestricted_pointer_parameters)
public fn arena_try_acquire(
    arena: ptr<workgroup, Arena>,
    length: u32,
    ctx: WorkgroupContext,
) -> Allocation {
    return arena_stack_claim(arena, (*arena).capacity, (*arena).block_words, length, false, ctx);
}

/// Reserves exactly `length` contiguous array elements at the stack end and
/// returns their first index and reserved length as an `Allocation`.
///
/// Pass capacity and pool block size explicitly on every call. This form
/// supports a zero-initialized `Arena` without `arena_init`, as used by
/// `workgroup::scratch`. Otherwise, prefer `arena_acquire` or
/// `arena_try_acquire`.
///
/// Use the same `capacity` and `block_words` for every claim on this arena,
/// with a backing array of at least `capacity` elements. These functions do
/// not read the capacity and block size stored by `arena_init`; do not mix
/// them with acquire functions that do.
///
/// Zero length or insufficient space between the stack and pool causes
/// failure. Check `allocation_ok(allocation)` before use. Set `record` to
/// `true` to record the shortfall from a failed nonzero request, or `false`
/// to leave the exhaustion record unchanged.
///
/// Workgroup collective; compute stage only. All invocations must call in
/// uniform control flow with the same arena and arguments, passing their own
/// entry-point `ctx` unchanged.
///
/// - The result is workgroup-uniform, so a success check may guard collective
///   calls.
/// - The region does not overlap live allocations. Initialize elements before
///   reading them.
/// - Pass the returned allocation to `arena_release` in reverse
///   stack acquisition order.
/// - Uses two workgroup barriers.
@if(unrestricted_pointer_parameters)
public fn arena_stack_claim(
    arena: ptr<workgroup, Arena>,
    capacity: u32,
    block_words: u32,
    length: u32,
    record: bool,
    ctx: WorkgroupContext,
) -> Allocation {
    require_workgroup_config();
    // Wait until all invocations have read the previous allocation result.
    workgroupBarrier();
    if ctx.index == 0u {
        (*arena).result = Allocation(ARENA_EXHAUSTED, 0u);
        // Stop the stack at the start of the nearest live pool block.
        let pool_blocks = arena_pool_extent(vec2u((*arena).used_lo, (*arena).used_hi));
        let limit = capacity - pool_blocks * block_words;
        // Compare against free space to avoid overflow from adding the request.
        let remaining = limit - (*arena).top;
        if length > remaining {
            if record {
                (*arena).max_missing = max((*arena).max_missing, length - remaining);
            }
        } else if length > 0u {
            (*arena).result = Allocation((*arena).top, length);
            (*arena).top += length;
        }
    }
    // Load the struct together so WGSL treats both fields as workgroup-uniform.
    return workgroupUniformLoad(&(*arena).result);
}

/// Releases the most recent live stack allocation. Earlier stack allocations
/// and all pool allocations remain live.
///
/// Workgroup collective; compute stage only. All invocations must call in
/// uniform control flow with the same arena and arguments, passing their own
/// entry-point `ctx` unchanged.
///
/// The caller must meet these requirements; they are not checked at runtime:
///
/// - Pass the successful, unreleased `Allocation` returned by
///   `arena_acquire`, `arena_try_acquire`, or `arena_stack_claim` on this
///   arena. Never pass a failed allocation.
/// - Release all later stack allocations first.
/// - Every invocation must finish accessing the region before release.
///
/// Uses two workgroup barriers so workgroup memory can be reused safely. Does
/// not clear the array or synchronize storage-buffer accesses.
@if(unrestricted_pointer_parameters)
public fn arena_release(
    arena: ptr<workgroup, Arena>,
    allocation: Allocation,
    ctx: WorkgroupContext,
) {
    require_workgroup_config();
    workgroupBarrier();
    if ctx.index == 0u {
        (*arena).top = allocation.first;
    }
    workgroupBarrier();
}

/// Reserves contiguous pool blocks for `length` array elements. On success,
/// the returned `Allocation.length` is the request rounded up to a multiple
/// of the block size set by `arena_init`; all of those elements are available
/// to use.
///
/// Zero length, a disabled pool, or insufficient contiguous free blocks
/// causes failure. Check `allocation_ok(allocation)` before use. Failed
/// nonzero requests update the exhaustion record; zero-length requests do not.
///
/// Workgroup collective; compute stage only. All invocations must call in
/// uniform control flow with the same arena and arguments, passing their own
/// entry-point `ctx` unchanged. Initialize the arena with `arena_init` first.
///
/// - The result is workgroup-uniform, so a success check may guard collective
///   calls.
/// - The region does not overlap live allocations. Initialize elements before
///   reading them.
/// - Pass the returned allocation to `arena_pool_release` in any
///   order.
/// - Uses two workgroup barriers.
@if(unrestricted_pointer_parameters)
public fn arena_pool_acquire(
    arena: ptr<workgroup, Arena>,
    length: u32,
    ctx: WorkgroupContext,
) -> Allocation {
    return arena_pool_claim(arena, (*arena).capacity, (*arena).block_words, length, true, ctx);
}

/// Reserves contiguous pool blocks for `length` array elements. On success,
/// the returned `Allocation.length` is the request rounded up to a multiple
/// of the block size set by `arena_init`; all of those elements are available
/// to use.
///
/// Zero length, a disabled pool, or insufficient contiguous free blocks
/// causes failure. Check `allocation_ok(allocation)` before use. The
/// exhaustion record is unchanged, even on failure. Use this variant to try a
/// larger request before falling back to a smaller one.
///
/// Workgroup collective; compute stage only. All invocations must call in
/// uniform control flow with the same arena and arguments, passing their own
/// entry-point `ctx` unchanged. Initialize the arena with `arena_init` first.
///
/// - The result is workgroup-uniform, so a success check may guard collective
///   calls.
/// - The region does not overlap live allocations. Initialize elements before
///   reading them.
/// - Pass the returned allocation to `arena_pool_release` in any
///   order.
/// - Uses two workgroup barriers.
@if(unrestricted_pointer_parameters)
public fn arena_pool_try_acquire(
    arena: ptr<workgroup, Arena>,
    length: u32,
    ctx: WorkgroupContext,
) -> Allocation {
    return arena_pool_claim(arena, (*arena).capacity, (*arena).block_words, length, false, ctx);
}

/// Reserves contiguous pool blocks for `length` array elements. On success,
/// the returned `Allocation.length` is the request rounded up to a multiple
/// of `block_words`; all of those elements are available to use.
///
/// Pass capacity and pool block size explicitly, as with `arena_stack_claim`.
/// Otherwise, prefer `arena_pool_acquire` or `arena_pool_try_acquire`.
///
/// Use the same `capacity` and `block_words` for every claim on this arena,
/// with a backing array of at least `capacity` elements. These functions do
/// not read the capacity and block size stored by `arena_init`; do not mix
/// them with acquire functions that do.
///
/// Zero length, a disabled pool, or insufficient contiguous free blocks
/// causes failure. Check `allocation_ok(allocation)` before use. Set `record`
/// to `true` to record the shortfall from a failed nonzero request, or
/// `false` to leave the exhaustion record unchanged.
///
/// Workgroup collective; compute stage only. All invocations must call in
/// uniform control flow with the same arena and arguments, passing their own
/// entry-point `ctx` unchanged.
///
/// - The result is workgroup-uniform, so a success check may guard collective
///   calls.
/// - The region does not overlap live allocations. Initialize elements before
///   reading them.
/// - Pass the returned allocation to `arena_pool_free` in any
///   order.
/// - Uses two workgroup barriers.
@if(unrestricted_pointer_parameters)
public fn arena_pool_claim(
    arena: ptr<workgroup, Arena>,
    capacity: u32,
    block_words: u32,
    length: u32,
    record: bool,
    ctx: WorkgroupContext,
) -> Allocation {
    require_workgroup_config();
    // Finish earlier result reads before publishing another claim.
    workgroupBarrier();
    if ctx.index == 0u {
        (*arena).result = Allocation(ARENA_EXHAUSTED, 0u);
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
                (*arena).result = Allocation(capacity - (found + needed) * block, needed * block);
            }
        }
    }
    // Load the struct together so WGSL treats both fields as workgroup-uniform.
    return workgroupUniformLoad(&(*arena).result);
}

/// Releases all blocks reserved by `allocation`. Other stack and pool
/// allocations remain live. Freed blocks next to the stack become available
/// to it again.
///
/// Workgroup collective; compute stage only. All invocations must call in
/// uniform control flow with the same arena and arguments, passing their own
/// entry-point `ctx` unchanged.
///
/// The caller must meet these requirements; they are not checked at runtime:
///
/// - Pass the successful, unreleased `Allocation` returned by
///   `arena_pool_acquire` or `arena_pool_try_acquire` on this arena. Never
///   pass a failed allocation.
/// - Every invocation must finish accessing the region before release.
///
/// Uses two workgroup barriers so workgroup memory can be reused safely. Does
/// not clear the array or synchronize storage-buffer accesses.
@if(unrestricted_pointer_parameters)
public fn arena_pool_release(
    arena: ptr<workgroup, Arena>,
    allocation: Allocation,
    ctx: WorkgroupContext,
) {
    arena_pool_free(arena, (*arena).capacity, (*arena).block_words, allocation, ctx);
}

/// Releases all blocks reserved by `allocation`. Other stack and pool
/// allocations remain live. Freed blocks next to the stack become available
/// to it again.
///
/// Workgroup collective; compute stage only. All invocations must call in
/// uniform control flow with the same arena and arguments, passing their own
/// entry-point `ctx` unchanged.
///
/// The caller must meet these requirements; they are not checked at runtime:
///
/// - Pass the successful, unreleased `Allocation` returned by
///   `arena_pool_claim` on this arena. Never pass a failed allocation.
/// - Pass the same `capacity` and `block_words` used to acquire it.
/// - Every invocation must finish accessing the region before release.
///
/// Uses two workgroup barriers so workgroup memory can be reused safely. Does
/// not clear the array or synchronize storage-buffer accesses.
@if(unrestricted_pointer_parameters)
public fn arena_pool_free(
    arena: ptr<workgroup, Arena>,
    capacity: u32,
    block_words: u32,
    allocation: Allocation,
    ctx: WorkgroupContext,
) {
    require_workgroup_config();
    workgroupBarrier();
    if ctx.index == 0u {
        let block = block_words;
        let count = allocation.length / block;
        // Blocks are numbered from the array's end. Recover the first block
        // number from the allocation's start and full reserved length.
        let low = (capacity - allocation.first) / block - count;
        var used = vec2u((*arena).used_lo, (*arena).used_hi);
        for(var b = low; b < low + count; b++) {
            used = arena_pool_mark(used, b, false);
        }
        (*arena).used_lo = used.x;
        (*arena).used_hi = used.y;
    }
    workgroupBarrier();
}

/// Returns the largest allocation shortfall since `arena_init`, measured in
/// backing-array elements. Zero means no `*_acquire` request has failed;
/// failed `*_try_acquire` requests are never recorded.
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
