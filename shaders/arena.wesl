//! Allocation of reusable regions in a caller-owned workgroup array. Cooperating
//! functions share storage through the array.
//! `workgroup::scratch` provides built-in arrays and arenas.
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
//! `arena_init` initializes the allocation state and preserves the array contents.
//! Allocation, release and reporting require an initialized arena.
//!
//! - Capacity, lengths and offsets are measured in array elements.
//!   The array may hold `u32`, `atomic<u32>`, or another element type.
//! - Each buffer has one arena. Its 32 bytes of metadata must be outside the
//!   managed space; the backing array must contain at least `capacity` elements.
//! - `WORKGROUP_SIZE` must match the entry point's total invocation count.
//! - Before using arena functions, check the
//!   [compiler requirements](../compatibility.md#pointer-parameters).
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
//! Initialize each acquired element before reading it, and use barriers when
//! exchanging data between invocations.
//!
//! After all invocations and helpers finish using a region, pass its original
//! `Allocation` to `arena_release`. This releases either a stack or pool
//! allocation. Release each allocation once. Afterward, do not use it, a copy,
//! or an offset into it to access the array: another allocation may reuse the space.
//!
//! Release returns `true` on success. If a release check fails, it returns
//! `false` without changing which regions are allocated. See
//! [`arena_release`](#arena_release) for the checks and their limits.
//!
//! Release uses workgroup barriers to let all invocations finish accessing
//! workgroup memory before the space is reused. Synchronize storage-buffer
//! accesses separately. Each allocation is shared by the whole workgroup;
//! callers must ensure it is used only while it remains allocated.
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
//! Use `arena_pool_acquire` to reserve a region and `arena_release` to release it.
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
//! - Release pool allocations in any order with `arena_release`, independently
//!   of stack allocations. Freed blocks next to the stack become available
//!   to it again.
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
//!     Arena, allocation_ok, arena_init, arena_pool_acquire, arena_release,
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
//!             arena_release(&arena, older, ctx);
//!
//!             let reused = arena_pool_acquire(&arena, WORKGROUP_SIZE, ctx);
//!             if allocation_ok(reused) {
//!                 buffer[reused.first + ctx.index] = 20u + ctx.index;
//!                 workgroupBarrier();
//!                 let next = (ctx.index + 1u) % WORKGROUP_SIZE;
//!                 output[ctx.index] = buffer[newer.first + next] + buffer[reused.first + next];
//!                 arena_release(&arena, reused, ctx);
//!             }
//!             arena_release(&arena, newer, ctx);
//!         } else {
//!             arena_release(&arena, older, ctx);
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
//! The report measures observed shortfalls. A retry with that much extra capacity
//! may fail on previously skipped allocations or fragmented pool free space.
//! The 64-block limit also applies.
//!
import workgroup::context::{WorkgroupContext, require_workgroup_config};

/// The result of an allocation request. Use `allocation_ok` to check whether
/// the request succeeded before accessing the backing array.
///
/// A successful allocation reserves `length` elements starting at `first`.
/// Keep these values unchanged for release. The allocation does not identify
/// its arena or array; the caller must keep track of both and access only the
/// reserved elements while the allocation is live.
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

/// Returns whether an acquire request succeeded. A failed request, including
/// a zero-length request, reserves no elements and returns `false` here.
/// Check this before using the returned allocation to access memory.
///
/// This checks the request's result, not whether the region is still allocated.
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
    /// Shares the acquire or release result across invocations: the affected
    /// region on success, or `Allocation(ARENA_EXHAUSTED, 0u)` on failure.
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
/// pool. Capacity may be zero. Clears the exhaustion record and preserves the
/// array contents.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// arena, capacity and block size in uniform control flow, with the entry point's
/// `ctx` unchanged. `WORKGROUP_SIZE` must match the entry point's total invocations.
///
/// - The backing array must have at least `capacity` elements and must not overlap
///   the arena metadata.
/// - Release all live claims before reinitializing.
/// - Uses two workgroup barriers.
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
/// failure. Check `allocation_ok(allocation)` before use.
///
/// Failed nonzero requests update the exhaustion record.
/// Interested hosts can check this to detect memory exhaustion.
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
public fn arena_try_acquire(
    arena: ptr<workgroup, Arena>,
    length: u32,
    ctx: WorkgroupContext,
) -> Allocation {
    return arena_stack_claim(arena, (*arena).capacity, (*arena).block_words, length, false, ctx);
}

/// Internal utility function, do not use.
///
/// Reserves exactly `length` stack elements, taking the arena's capacity and
/// pool block size as arguments. `workgroup::scratch` calls it with constant
/// sizes, so its zero-initialized arenas need no `arena_init`.
///
/// Pass the same `capacity` and `block_words` on every call for one arena.
/// With `record` true, a failed nonzero request updates the exhaustion record.
/// Pass the returned allocation unchanged to `arena_free` to release it.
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

/// Releases a stack or pool allocation, making its space available for reuse.
/// Returns `true` on success. If a check below fails, returns `false` without
/// changing which regions are allocated. Other allocations remain live;
/// freed pool blocks next to the stack become available to it again.
///
/// Pass the original, unchanged `Allocation` from this arena. Release stack
/// allocations most recent first; pool allocations may be released in any
/// order. All invocations and helpers must finish using the region first.
///
/// The release checks reject:
///
/// - A failed allocation or an allocation already released, subject to the
///   reuse limitation below.
/// - A stack region that does not end at the current stack top.
/// - A pool region that is not made up of whole, in-use blocks within the
///   array and the pool's 64-block limit.
///
/// These checks do not prove that the value is an original, live allocation.
/// They cannot detect:
///
/// - A stale copy of a released allocation that matches a newer allocation.
/// - A stack region with a different start that still ends at the stack top.
/// - A pool region of whole, in-use blocks whose boundaries differ from those
///   of the acquired regions.
///
/// Workgroup collective; compute stage only. All invocations must call in
/// uniform control flow with the same arena and allocation, passing their own
/// entry-point `ctx` unchanged. Every invocation receives the same boolean
/// result, which may guard collective calls.
///
/// Uses two workgroup barriers so workgroup memory can be reused safely.
/// Preserves the array contents. Synchronize storage-buffer accesses separately.
public fn arena_release(
    arena: ptr<workgroup, Arena>,
    allocation: Allocation,
    ctx: WorkgroupContext,
) -> bool {
    return arena_free(arena, (*arena).capacity, (*arena).block_words, allocation, ctx);
}

/// Internal release helper; use `arena_release` for a caller-owned arena.
///
/// Applies the checks and synchronization described by `arena_release`, using
/// explicit capacity and block size values. Pass the same `capacity` and
/// `block_words` used by `arena_stack_claim` or `arena_pool_claim`.
public fn arena_free(
    arena: ptr<workgroup, Arena>,
    capacity: u32,
    block_words: u32,
    allocation: Allocation,
    ctx: WorkgroupContext,
) -> bool {
    require_workgroup_config();
    // Wait for all invocations to finish accessing the region and reading
    // the previous shared result before overwriting it.
    workgroupBarrier();
    if ctx.index == 0u {
        (*arena).result = Allocation(ARENA_EXHAUSTED, 0u);
        let top = (*arena).top;
        if allocation.first < top {
            // A stack release must end at the current top. The original
            // starting index is not recorded, so it cannot be checked.
            if allocation.length == top - allocation.first {
                (*arena).top = allocation.first;
                (*arena).result = allocation;
            }
        } else if block_words != 0u && allocation.length != 0u && allocation.first < capacity {
            // Pool blocks are numbered backward from the array's end.
            // Convert the region to a block range ending just before `end`.
            let from_end = capacity - allocation.first;
            let end = from_end / block_words;
            let count = allocation.length / block_words;
            let whole_blocks = from_end % block_words == 0u
                && allocation.length % block_words == 0u;

            if whole_blocks && count <= end && end <= ARENA_POOL_MAX_BLOCKS {
                // Build the updated bitmap, but apply it only if every block is in use.
                let used = vec2u((*arena).used_lo, (*arena).used_hi);
                var freed = used;
                var live = true;
                for(var b = end - count; b < end; b++) {
                    live = live && arena_pool_block_used(used, b);
                    freed = arena_pool_mark(freed, b, false);
                }
                if live {
                    (*arena).used_lo = freed.x;
                    (*arena).used_hi = freed.y;
                    (*arena).result = allocation;
                }
            }
        }
    }
    // Share the result with all invocations before they can reuse the space.
    return allocation_ok(workgroupUniformLoad(&(*arena).result));
}

/// Reserves contiguous pool blocks for `length` array elements. On success,
/// the returned `Allocation.length` is the request rounded up to a multiple
/// of the block size set by `arena_init`; all of those elements are available
/// to use.
///
/// Zero length, a disabled pool, or insufficient contiguous free blocks
/// causes failure. Check `allocation_ok(allocation)` before use. Failed
/// nonzero requests update the exhaustion record. Zero-length requests preserve it.
///
/// Workgroup collective; compute stage only. All invocations must call in
/// uniform control flow with the same arena and arguments, passing their own
/// entry-point `ctx` unchanged. Initialize the arena with `arena_init` first.
///
/// - The result is workgroup-uniform, so a success check may guard collective
///   calls.
/// - The region does not overlap live allocations. Initialize elements before
///   reading them.
/// - Use `arena_release` to release the returned pool allocation.
/// - Uses two workgroup barriers.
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
/// - Use `arena_release` to release the returned pool allocation.
/// - Uses two workgroup barriers.
public fn arena_pool_try_acquire(
    arena: ptr<workgroup, Arena>,
    length: u32,
    ctx: WorkgroupContext,
) -> Allocation {
    return arena_pool_claim(arena, (*arena).capacity, (*arena).block_words, length, false, ctx);
}

/// Internal utility function, do not use.
///
/// Reserves whole pool blocks for `length` elements, taking the arena's
/// capacity and pool block size as arguments, as `arena_stack_claim` does.
///
/// Pass the same `capacity` and `block_words` on every call for one arena.
/// With `record` true, a failed nonzero request updates the exhaustion record.
/// Pass the returned allocation unchanged to `arena_free` to release it.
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

/// Returns the largest allocation shortfall since `arena_init`, measured in
/// backing-array elements. Zero means no `*_acquire` request has failed;
/// failed `*_try_acquire` requests are never recorded.
///
/// Workgroup collective; compute stage only. Every invocation passes the same
/// initialized arena in uniform control flow, with the entry point's `ctx`
/// unchanged. Uses one workgroup barrier and returns a workgroup-uniform value.
/// Preserves the record.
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
/// - Repeated reports are safe and preserve both accumulated values.
/// - Synchronize other storage writes and track dispatch completion separately.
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
