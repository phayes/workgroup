import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::arena::{
    ARENA_EXHAUSTED,
    Allocation,
    Arena,
    allocation_ok,
    arena_acquire,
    arena_init,
    arena_max_missing,
    arena_pool_acquire,
    arena_pool_try_acquire,
    arena_release,
    arena_try_acquire
};

var<workgroup> arena: Arena;
var<workgroup> other: Arena;
// Name the derived length to avoid a Naga specialization panic; see
// docs/dev/issues/naga-derived-array-size/README.md.
override ARENA_TEST_CAPACITY: u32 = 2u * WORKGROUP_SIZE;
var<workgroup> words: array<u32, ARENA_TEST_CAPACITY>;

// A nested module needs one word per invocation while its caller retains data.
fn child(ctx: WorkgroupContext) -> bool {
    let region = arena_acquire(&arena, WORKGROUP_SIZE, ctx);
    var ok = false;
    if allocation_ok(region) {
        words[region.first + ctx.index] = 101u + 3u * ctx.index;
        workgroupBarrier();
        let next = (ctx.index + 1u) % WORKGROUP_SIZE;
        ok = region.first == WORKGROUP_SIZE && words[region.first + next] == 101u + 3u * next;
        arena_release(&arena, region, ctx);
    }
    return ok;
}

@expects(vec4<bool>(true))
fn test_arena_nested_claims_preserve_parent_and_reuse(ctx: WorkgroupContext) -> vec4<bool> {
    arena_init(&arena, 2u * WORKGROUP_SIZE, 0u, ctx);
    let parent = arena_acquire(&arena, WORKGROUP_SIZE, ctx);
    var result = vec4<bool>(false);
    if allocation_ok(parent) {
        words[parent.first + ctx.index] = 7u + 5u * ctx.index;
        let a = child(ctx);
        let b = child(ctx);
        let next = (ctx.index + 1u) % parent.length;
        let kept = words[parent.first + next] == 7u + 5u * next;
        arena_release(&arena, parent, ctx);
        let whole = arena_acquire(&arena, 2u * WORKGROUP_SIZE, ctx);
        if allocation_ok(whole) {
            // Reuse writes immediately, relying on release to protect parent reads.
            words[whole.first + ctx.index] = 900u + ctx.index;
            arena_release(&arena, whole, ctx);
        }
        result = vec4(a, b, kept, parent.first == 0u && whole.first == 0u);
    }
    return result;
}

@expects(vec4<bool>(true))
fn test_arena_failed_claims_do_not_consume_space(ctx: WorkgroupContext) -> vec4<bool> {
    arena_init(&arena, 10u, 0u, ctx);
    let a = arena_acquire(&arena, 3u, ctx);
    let zero = arena_acquire(&arena, 0u, ctx);
    let large = arena_acquire(&arena, 8u, ctx);
    let b = arena_acquire(&arena, 7u, ctx);
    let full = arena_acquire(&arena, 1u, ctx);
    var reuse_ok = false;
    if allocation_ok(b) {
        arena_release(&arena, b, ctx);
        let reused = arena_acquire(&arena, 4u, ctx);
        reuse_ok = reused.first == 3u;
        if allocation_ok(reused) {
            arena_release(&arena, reused, ctx);
        }
    }
    if allocation_ok(a) {
        arena_release(&arena, a, ctx);
    }
    return vec4(
            a.first == 0u && b.first == 3u,
            zero.first == ARENA_EXHAUSTED,
            large.first == ARENA_EXHAUSTED && full.first == ARENA_EXHAUSTED,
            reuse_ok,
        );
}

@expects(vec4<bool>(true))
fn test_arena_capacity_arithmetic_does_not_wrap(ctx: WorkgroupContext) -> vec4<bool> {
    // Metadata only: these claims are never used to index a backing array.
    arena_init(&arena, 0xffffffffu, 0u, ctx);
    let a = arena_acquire(&arena, 0xfffffffeu, ctx);
    let overflow = arena_acquire(&arena, 2u, ctx);
    let last = arena_acquire(&arena, 1u, ctx);
    let full = arena_acquire(&arena, 1u, ctx);
    if allocation_ok(last) {
        arena_release(&arena, last, ctx);
    }
    if allocation_ok(a) {
        arena_release(&arena, a, ctx);
    }
    let entire = arena_acquire(&arena, 0xffffffffu, ctx);
    if allocation_ok(entire) {
        arena_release(&arena, entire, ctx);
    }
    return vec4(
            a.first == 0u,
            overflow.first == ARENA_EXHAUSTED,
            last.first == 0xfffffffeu && full.first == ARENA_EXHAUSTED,
            entire.first == 0u,
        );
}

@expects(vec4<bool>(true))
fn test_arena_empty_and_reinitialized_capacity(ctx: WorkgroupContext) -> vec4<bool> {
    arena_init(&arena, 0u, 0u, ctx);
    let zero = arena_acquire(&arena, 0u, ctx);
    let one = arena_acquire(&arena, 1u, ctx);
    arena_init(&arena, 9u, 0u, ctx);
    let a = arena_acquire(&arena, 9u, ctx);
    if allocation_ok(a) {
        arena_release(&arena, a, ctx);
    }
    arena_init(&arena, 2u, 0u, ctx);
    let too_big = arena_acquire(&arena, 3u, ctx);
    let b = arena_acquire(&arena, 2u, ctx);
    if allocation_ok(b) {
        arena_release(&arena, b, ctx);
    }
    return vec4(
            zero.first == ARENA_EXHAUSTED && one.first == ARENA_EXHAUSTED,
            a.first == 0u,
            too_big.first == ARENA_EXHAUSTED,
            b.first == 0u,
        );
}

@expects(vec4<bool>(true))
fn test_arena_independent_instances(ctx: WorkgroupContext) -> vec4<bool> {
    arena_init(&arena, 5u, 0u, ctx);
    arena_init(&other, 11u, 0u, ctx);
    let a = arena_acquire(&arena, 3u, ctx);
    let b = arena_acquire(&other, 7u, ctx);
    if allocation_ok(a) {
        arena_release(&arena, a, ctx);
    }
    let c = arena_acquire(&other, 4u, ctx);
    let d = arena_acquire(&arena, 5u, ctx);
    if allocation_ok(d) {
        arena_release(&arena, d, ctx);
    }
    if allocation_ok(c) {
        arena_release(&other, c, ctx);
    }
    if allocation_ok(b) {
        arena_release(&other, b, ctx);
    }
    return vec4(a.first == 0u, b.first == 0u, c.first == 7u, d.first == 0u);
}

// Stack requests reserve exactly the requested length. Pool requests round
// up to whole blocks, with no extra block when the request already fits.
// All three results must pass the allocation_ok check.
@expects(array<u32, 6>(0u, 5u, 32u, 8u, 28u, 4u))
fn test_arena_allocations_report_their_reserved_length(ctx: WorkgroupContext) -> array<u32, 6> {
    // Capacity for ten pool blocks, each holding four array elements.
    arena_init(&arena, 40u, 4u, ctx);
    let stack = arena_acquire(&arena, 5u, ctx);
    let rounded = arena_pool_acquire(&arena, 5u, ctx);
    let exact = arena_pool_try_acquire(&arena, 4u, ctx);
    let succeeded = allocation_ok(stack) && allocation_ok(rounded) && allocation_ok(exact);
    return array<u32, 6>(
            stack.first,
            select(0u, stack.length, succeeded),
            rounded.first,
            rounded.length,
            exact.first,
            exact.length,
        );
}

// Zero-length and oversized requests fail for both stack and pool. Each
// result has first == ARENA_EXHAUSTED and length == 0, including try calls.
@expects(vec4<bool>(true))
fn test_arena_failed_allocations_have_zero_length(ctx: WorkgroupContext) -> vec4<bool> {
    arena_init(&arena, 8u, 4u, ctx);
    let stack_zero = arena_acquire(&arena, 0u, ctx);
    let stack_too_big = arena_try_acquire(&arena, 9u, ctx);
    let pool_zero = arena_pool_acquire(&arena, 0u, ctx);
    let pool_too_big = arena_pool_try_acquire(&arena, 9u, ctx);
    return vec4(
            !allocation_ok(stack_zero) && stack_zero.first == ARENA_EXHAUSTED
            && stack_zero.length == 0u,
            !allocation_ok(stack_too_big) && stack_too_big.length == 0u,
            !allocation_ok(pool_zero) && pool_zero.first == ARENA_EXHAUSTED
            && pool_zero.length == 0u,
            !allocation_ok(pool_too_big) && pool_too_big.length == 0u,
        );
}

// All elements in a rounded-up pool allocation are usable. Releasing it
// frees the entire region for later pool and stack requests.
@expects(vec4<bool>(true))
fn test_arena_pool_release_frees_the_whole_rounded_allocation(ctx: WorkgroupContext) -> vec4<bool> {
    // Two blocks, each with one element per invocation. Requesting one
    // element reserves a whole block, which all invocations can share.
    arena_init(&arena, 2u * WORKGROUP_SIZE, WORKGROUP_SIZE, ctx);
    let rounded = arena_pool_acquire(&arena, 1u, ctx);
    var result = vec4<bool>(false);
    if allocation_ok(rounded) {
        result.x = rounded.first == WORKGROUP_SIZE && rounded.length == WORKGROUP_SIZE;
        words[rounded.first + ctx.index] = 40u + ctx.index;
        workgroupBarrier();
        let next = (ctx.index + 1u) % rounded.length;
        result.y = words[rounded.first + next] == 40u + next;
        arena_release(&arena, rounded, ctx);
        let again = arena_pool_acquire(&arena, 2u * WORKGROUP_SIZE, ctx);
        result.z = again.first == 0u && again.length == 2u * WORKGROUP_SIZE;
        if allocation_ok(again) {
            arena_release(&arena, again, ctx);
        }
        let whole = arena_acquire(&arena, 2u * WORKGROUP_SIZE, ctx);
        result.w = whole.first == 0u;
    }
    return result;
}

@expects(vec4u(0u, 0u, 6u, 0u))
fn test_arena_shortfall_is_sticky_until_initialization(ctx: WorkgroupContext) -> vec4u {
    arena_init(&arena, 10u, 0u, ctx);
    let initial = arena_max_missing(&arena, ctx);
    let zero = arena_acquire(&arena, 0u, ctx);
    let after_zero = arena_max_missing(&arena, ctx);
    let parent = arena_acquire(&arena, 7u, ctx);
    let fail_two = arena_acquire(&arena, 5u, ctx);
    let fail_six = arena_acquire(&arena, 9u, ctx);
    let fail_one = arena_acquire(&arena, 4u, ctx);
    if allocation_ok(parent) {
        arena_release(&arena, parent, ctx);
    }
    let whole = arena_acquire(&arena, 10u, ctx);
    if allocation_ok(whole) {
        arena_release(&arena, whole, ctx);
    }
    let after_success = arena_max_missing(&arena, ctx);
    arena_init(&arena, 10u, 0u, ctx);
    return vec4u(initial, after_zero, after_success, arena_max_missing(&arena, ctx));
}

@expects(vec3u(4294967294u, 4294967295u, 0u))
fn test_arena_shortfall_never_adds_capacity_to_request(ctx: WorkgroupContext) -> vec3u {
    arena_init(&arena, 0xffffffffu, 0u, ctx);
    let parent = arena_acquire(&arena, 0xfffffffeu, ctx);
    let failed = arena_acquire(&arena, 0xffffffffu, ctx);
    let near_limit = arena_max_missing(&arena, ctx);
    if allocation_ok(parent) {
        arena_release(&arena, parent, ctx);
    }
    arena_init(&arena, 0u, 0u, ctx);
    let failed_empty = arena_acquire(&arena, 0xffffffffu, ctx);
    let empty = arena_max_missing(&arena, ctx);
    arena_init(&arena, 0u, 0u, ctx);
    let zero = arena_acquire(&arena, 0u, ctx);
    return vec3u(near_limit, empty, arena_max_missing(&arena, ctx));
}

@expects(vec4u(6u, 3u, 6u, 0u))
fn test_arena_shortfalls_are_independent(ctx: WorkgroupContext) -> vec4u {
    arena_init(&arena, 3u, 0u, ctx);
    arena_init(&other, 5u, 0u, ctx);
    let failed_a = arena_acquire(&arena, 9u, ctx);
    let failed_b = arena_acquire(&other, 8u, ctx);
    let a = arena_max_missing(&arena, ctx);
    let b = arena_max_missing(&other, ctx);
    arena_init(&other, 5u, 0u, ctx);
    return vec4u(a, b, arena_max_missing(&arena, ctx), arena_max_missing(&other, ctx));
}

// Pool claims below use metadata only, except where `words` is indexed.

@expects(array<u32, 6>(32u, 28u, 24u, 32u, 12u, 0u))
fn test_arena_pool_places_runs_from_the_top_and_reuses_holes(
    ctx: WorkgroupContext,
) -> array<u32, 6> {
    // Ten blocks of four elements: block 0 holds elements 36 to 39.
    arena_init(&arena, 40u, 4u, ctx);
    let two_blocks = arena_pool_acquire(&arena, 5u, ctx);
    let one_block = arena_pool_acquire(&arena, 4u, ctx);
    let single = arena_pool_acquire(&arena, 1u, ctx);
    // Release out of order: the first claim's blocks become a hole.
    arena_release(&arena, two_blocks, ctx);
    let refill = arena_pool_acquire(&arena, 8u, ctx);
    // Three blocks only fit past the claims, in blocks 4 to 6.
    let beyond = arena_pool_acquire(&arena, 9u, ctx);
    let stack = arena_acquire(&arena, 12u, ctx);
    return array<u32, 6>(
            two_blocks.first,
            one_block.first,
            single.first,
            refill.first,
            beyond.first,
            stack.first,
        );
}

@expects(array<u32, 7>(12u, 8u, 4294967295u, 0u, 4294967295u, 4u, 0u))
fn test_arena_pool_edge_release_returns_space_to_the_stack(ctx: WorkgroupContext) -> array<u32, 7> {
    arena_init(&arena, 16u, 4u, ctx);
    let low = arena_pool_acquire(&arena, 4u, ctx);
    let edge = arena_pool_acquire(&arena, 4u, ctx);
    // The stack can reach only the 8 elements below the pool.
    let too_big = arena_acquire(&arena, 9u, ctx);
    arena_release(&arena, edge, ctx);
    let stack = arena_acquire(&arena, 12u, ctx);
    // Block 0 is in use and the stack covers blocks 1 to 3.
    let blocked = arena_pool_acquire(&arena, 1u, ctx);
    let missing = arena_max_missing(&arena, ctx);
    if allocation_ok(stack) {
        arena_release(&arena, stack, ctx);
    }
    arena_release(&arena, low, ctx);
    let whole = arena_acquire(&arena, 16u, ctx);
    return array<u32, 7>(
            low.first,
            edge.first,
            too_big.first,
            stack.first,
            blocked.first,
            missing,
            whole.first,
        );
}

@expects(array<u32, 6>(0u, 4u, 4294967295u, 2u, 4294967295u, 3u))
fn test_arena_ends_meet_with_a_partial_block_left_to_the_stack(
    ctx: WorkgroupContext,
) -> array<u32, 6> {
    // Three whole blocks of three elements and one element only the stack can use.
    arena_init(&arena, 10u, 3u, ctx);
    let stack = arena_acquire(&arena, 2u, ctx);
    // Blocks 0 and 1 lie above the stack; block 2 would overlap it.
    let pool = arena_pool_acquire(&arena, 6u, ctx);
    let pool_full = arena_pool_acquire(&arena, 1u, ctx);
    let gap = arena_acquire(&arena, 2u, ctx);
    let stack_full = arena_acquire(&arena, 1u, ctx);
    return array<u32, 6>(
            stack.first,
            pool.first,
            pool_full.first,
            gap.first,
            stack_full.first,
            arena_max_missing(&arena, ctx),
        );
}

@expects(array<u32, 7>(33u, 31u, 0u, 4294967295u, 31u, 0u, 0u))
fn test_arena_pool_bitmap_spans_both_words_and_all_64_blocks(
    ctx: WorkgroupContext,
) -> array<u32, 7> {
    arena_init(&arena, 64u, 1u, ctx);
    let low = arena_pool_acquire(&arena, 31u, ctx);
    // Blocks 31 and 32 straddle the two bitmap words.
    let straddle = arena_pool_acquire(&arena, 2u, ctx);
    // Blocks 33 to 63 fill the bitmap, including block 63.
    let high = arena_pool_acquire(&arena, 31u, ctx);
    let full = arena_pool_acquire(&arena, 1u, ctx);
    arena_release(&arena, straddle, ctx);
    let again = arena_pool_acquire(&arena, 2u, ctx);
    // Releasing the highest blocks leaves blocks 0 to 32 in use.
    arena_release(&arena, high, ctx);
    let stack = arena_acquire(&arena, 31u, ctx);
    if allocation_ok(stack) {
        arena_release(&arena, stack, ctx);
    }
    arena_release(&arena, again, ctx);
    arena_release(&arena, low, ctx);
    let whole = arena_acquire(&arena, 64u, ctx);
    return array<u32, 7>(
            low.first,
            straddle.first,
            high.first,
            full.first,
            again.first,
            stack.first,
            whole.first,
        );
}

@expects(array<u32, 6>(12u, 8u, 4u, 0u, 4294967295u, 4u))
fn test_arena_pool_shortfall_counts_the_longest_free_run(ctx: WorkgroupContext) -> array<u32, 6> {
    arena_init(&arena, 16u, 4u, ctx);
    let a = arena_pool_acquire(&arena, 4u, ctx);
    let b = arena_pool_acquire(&arena, 4u, ctx);
    let c = arena_pool_acquire(&arena, 4u, ctx);
    let stack = arena_acquire(&arena, 4u, ctx);
    // Blocks 0 and 2 are separated free blocks; block 3 lies under the stack.
    arena_release(&arena, a, ctx);
    arena_release(&arena, c, ctx);
    let split = arena_pool_acquire(&arena, 8u, ctx);
    return array<u32, 6>(
            a.first,
            b.first,
            c.first,
            stack.first,
            split.first,
            arena_max_missing(&arena, ctx),
        );
}

// Tries at either end that do not fit fail without recording a shortfall; tries
// that fit claim the same elements as the acquires would. Acquires that fail
// afterwards still record their own shortfall.
@expects(array<u32, 8>(4294967295u, 0u, 0u, 4u, 8u, 0u, 2u, 4u))
fn test_arena_tries_claim_like_acquires_and_record_no_shortfall(
    ctx: WorkgroupContext,
) -> array<u32, 8> {
    arena_init(&arena, 16u, 4u, ctx);
    let held = arena_acquire(&arena, 4u, ctx);
    // 12 elements are free: three pool blocks, or a 12-element stack region.
    let stack_too_big = arena_try_acquire(&arena, 13u, ctx);
    let pool_too_big = arena_pool_try_acquire(&arena, 13u, ctx);
    let zero = arena_try_acquire(&arena, 0u, ctx).first
        & arena_pool_try_acquire(&arena, 0u, ctx).first;
    let quiet = arena_max_missing(&arena, ctx);
    let stack = arena_try_acquire(&arena, 4u, ctx);
    let pool = arena_pool_try_acquire(&arena, 8u, ctx);
    let full = arena_try_acquire(&arena, 1u, ctx).first
        & arena_pool_try_acquire(&arena, 1u, ctx).first;
    let still_quiet = arena_max_missing(&arena, ctx);
    // With nothing free, a 2-element stack acquire is 2 short, and a pool
    // acquire of one block is 4 short.
    let stack_failed = arena_acquire(&arena, 2u, ctx);
    let stack_recorded = arena_max_missing(&arena, ctx);
    let pool_failed = arena_pool_acquire(&arena, 1u, ctx);
    let pool_recorded = arena_max_missing(&arena, ctx);
    return array<u32, 8>(
            stack_too_big.first & pool_too_big.first & zero & full & stack_failed.first
            & pool_failed.first,
            quiet,
            still_quiet,
            stack.first,
            pool.first,
            held.first,
            stack_recorded,
            pool_recorded,
        );
}

@expects(array<u32, 6>(4294967295u, 4294967295u, 4294967295u, 3u, 4294967295u, 0u))
fn test_arena_pool_overflow_disabled_and_zero_requests(ctx: WorkgroupContext) -> array<u32, 6> {
    // A 2^31-block request with no reachable blocks saturates the shortfall.
    arena_init(&arena, 0xffffffffu, 2u, ctx);
    let stack = arena_acquire(&arena, 0xfffffffeu, ctx);
    let huge = arena_pool_acquire(&arena, 0xffffffffu, ctx);
    let saturated = arena_max_missing(&arena, ctx);
    if allocation_ok(stack) {
        arena_release(&arena, stack, ctx);
    }
    // A block size of zero disables the pool; zero requests record nothing.
    arena_init(&arena, 10u, 0u, ctx);
    let disabled = arena_pool_acquire(&arena, 3u, ctx);
    let disabled_missing = arena_max_missing(&arena, ctx);
    let zero = arena_pool_acquire(&arena, 0u, ctx);
    let whole = arena_acquire(&arena, 10u, ctx);
    return array<u32, 6>(
            huge.first,
            saturated,
            disabled.first,
            disabled_missing,
            zero.first,
            whole.first,
        );
}

@expects(vec4<bool>(true))
fn test_arena_pool_claim_and_parent_stack_claim_keep_their_data(
    ctx: WorkgroupContext,
) -> vec4<bool> {
    arena_init(&arena, 2u * WORKGROUP_SIZE, WORKGROUP_SIZE, ctx);
    let parent = arena_acquire(&arena, WORKGROUP_SIZE, ctx);
    var result = vec4<bool>(false);
    if allocation_ok(parent) {
        words[parent.first + ctx.index] = 3u + 7u * ctx.index;
        let pooled = arena_pool_acquire(&arena, WORKGROUP_SIZE, ctx);
        if allocation_ok(pooled) {
            words[pooled.first + ctx.index] = 500u + ctx.index;
            workgroupBarrier();
            let next = (ctx.index + 1u) % WORKGROUP_SIZE;
            result.x = parent.first == 0u && pooled.first == WORKGROUP_SIZE;
            result.y = words[parent.first + next] == 3u + 7u * next
                && words[pooled.first + next] == 500u + next;
            // The stack's release leaves the pool claim live.
            arena_release(&arena, parent, ctx);
            let full = arena_acquire(&arena, WORKGROUP_SIZE + 1u, ctx);
            result.z = full.first == ARENA_EXHAUSTED && words[pooled.first + next] == 500u + next;
            arena_release(&arena, pooled, ctx);
            let whole = arena_acquire(&arena, 2u * WORKGROUP_SIZE, ctx);
            result.w = whole.first == 0u;
        }
    }
    return result;
}

// The same function releases pool and stack allocations, returning true for
// each release and making the full arena available again.
@expects(array<u32, 6>(1u, 1u, 0u, 16u, 1u, 0u))
fn test_arena_release_serves_both_ends_and_reports_success(ctx: WorkgroupContext) -> array<u32, 6> {
    arena_init(&arena, 16u, 4u, ctx);
    let stack = arena_acquire(&arena, 4u, ctx);
    let pooled = arena_pool_acquire(&arena, 5u, ctx);
    let pool_released = arena_release(&arena, pooled, ctx);
    let stack_released = arena_release(&arena, stack, ctx);
    let whole = arena_acquire(&arena, 16u, ctx);
    let whole_released = arena_release(&arena, whole, ctx);
    return array<u32, 6>(
            u32(pool_released),
            u32(stack_released),
            whole.first,
            whole.length,
            u32(whole_released),
            arena_max_missing(&arena, ctx),
        );
}

// Failed allocations, out-of-order stack releases, a region shortened below
// the stack top, and repeated releases return false without freeing space.
// The original allocations can still be released in the correct order.
@expects(array<u32, 8>(0u, 0u, 0u, 1u, 0u, 1u, 0u, 0u))
fn test_arena_release_rejects_bad_stack_requests(ctx: WorkgroupContext) -> array<u32, 8> {
    // Disable the pool to test stack releases on their own.
    arena_init(&arena, 16u, 0u, ctx);
    let older = arena_acquire(&arena, 4u, ctx);
    let newer = arena_acquire(&arena, 4u, ctx);
    let failed = arena_try_acquire(&arena, 100u, ctx);
    let failed_released = arena_release(&arena, failed, ctx);
    let out_of_order = arena_release(&arena, older, ctx);
    let resized = arena_release(&arena, Allocation(newer.first, newer.length - 1u), ctx);
    let newer_released = arena_release(&arena, newer, ctx);
    let newer_again = arena_release(&arena, newer, ctx);
    let older_released = arena_release(&arena, older, ctx);
    let older_again = arena_release(&arena, older, ctx);
    let whole = arena_acquire(&arena, 16u, ctx);
    return array<u32, 8>(
            u32(failed_released),
            u32(out_of_order),
            u32(resized),
            u32(newer_released),
            u32(newer_again),
            u32(older_released),
            u32(older_again),
            whole.first,
        );
}

// Reject failed allocations, regions that start or end partway through a
// block, regions beyond the array, repeated releases, and regions containing
// free blocks. None of these requests should free any allocated blocks.
@expects(array<u32, 9>(0u, 0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u))
fn test_arena_release_rejects_bad_pool_requests(ctx: WorkgroupContext) -> array<u32, 9> {
    // Use four-element blocks and reserve the first four elements for the stack.
    arena_init(&arena, 16u, 4u, ctx);
    let stack = arena_acquire(&arena, 4u, ctx);
    let one_block = arena_pool_acquire(&arena, 4u, ctx);
    let two_blocks = arena_pool_acquire(&arena, 8u, ctx);
    let failed = arena_pool_try_acquire(&arena, 100u, ctx);
    let failed_released = arena_release(&arena, failed, ctx);
    let misaligned = arena_release(&arena, Allocation(two_blocks.first + 1u, 4u), ctx);
    let resized = arena_release(&arena, Allocation(two_blocks.first, 7u), ctx);
    let past_end = arena_release(&arena, Allocation(one_block.first, 8u), ctx);
    let one_released = arena_release(&arena, one_block, ctx);
    let one_again = arena_release(&arena, one_block, ctx);
    // Block 0 is free, but blocks 1 and 2 are still allocated. Rejecting a
    // release spanning all three must leave blocks 1 and 2 allocated.
    let partly_free = arena_release(&arena, Allocation(two_blocks.first, 12u), ctx);
    let two_released = arena_release(&arena, two_blocks, ctx);
    arena_release(&arena, stack, ctx);
    let whole = arena_acquire(&arena, 16u, ctx);
    return array<u32, 9>(
            u32(failed_released),
            u32(misaligned),
            u32(resized),
            u32(past_end),
            u32(one_released),
            u32(one_again),
            u32(partly_free),
            u32(two_released),
            whole.first,
        );
}

// Reject a region outside the pool's 64-block limit without disturbing
// the blocks that are still allocated.
@expects(vec4u(47u, 0u, 1u, 0u))
fn test_arena_release_rejects_regions_beyond_the_pool_limit(ctx: WorkgroupContext) -> vec4u {
    // With one element per block, only the last 64 of 80 elements belong to the pool.
    arena_init(&arena, 80u, 1u, ctx);
    // Reserve blocks 0 through 32. Element 15 falls just outside the pool:
    // it would be block 64, but valid block numbers are 0 through 63.
    let held = arena_pool_acquire(&arena, 33u, ctx);
    let beyond = arena_release(&arena, Allocation(15u, 1u), ctx);
    let held_released = arena_release(&arena, held, ctx);
    let whole = arena_acquire(&arena, 80u, ctx);
    return vec4u(held.first, u32(beyond), u32(held_released), whole.first);
}
