import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::arena::{
    Arena, BufferSlice, ARENA_EXHAUSTED, arena_init, arena_acquire, arena_release, arena_max_missing,
    arena_pool_acquire, arena_pool_release, arena_try_acquire, arena_pool_try_acquire,
};

var<workgroup> arena: Arena;
var<workgroup> other: Arena;
// Name the derived length to avoid a Naga specialization panic; see
// docs/dev/issues/naga-derived-array-size/README.md.
override ARENA_TEST_CAPACITY: u32 = 2u * WORKGROUP_SIZE;
var<workgroup> words: array<u32, ARENA_TEST_CAPACITY>;

// A nested module needs one word per invocation while its caller retains data.
fn child(ctx: WorkgroupContext) -> bool {
    let first = arena_acquire(&arena, WORKGROUP_SIZE, ctx);
    var ok = false;
    if first != ARENA_EXHAUSTED {
        words[first + ctx.index] = 101u + 3u * ctx.index;
        workgroupBarrier();
        let next = (ctx.index + 1u) % WORKGROUP_SIZE;
        ok = first == WORKGROUP_SIZE && words[first + next] == 101u + 3u * next;
        arena_release(&arena, first, ctx);
    }
    return ok;
}

@expects(vec4<bool>(true))
fn test_arena_nested_claims_preserve_parent_and_reuse(ctx: WorkgroupContext) -> vec4<bool> {
    arena_init(&arena, 2u * WORKGROUP_SIZE, 0u, ctx);
    let first = arena_acquire(&arena, WORKGROUP_SIZE, ctx);
    var result = vec4<bool>(false);
    if first != ARENA_EXHAUSTED {
        let parent = BufferSlice(first, WORKGROUP_SIZE);
        words[parent.first + ctx.index] = 7u + 5u * ctx.index;
        let a = child(ctx);
        let b = child(ctx);
        let next = (ctx.index + 1u) % parent.length;
        let kept = words[parent.first + next] == 7u + 5u * next;
        arena_release(&arena, parent.first, ctx);
        let whole = arena_acquire(&arena, 2u * WORKGROUP_SIZE, ctx);
        if whole != ARENA_EXHAUSTED {
            // Reuse writes immediately, relying on release to protect parent reads.
            words[whole + ctx.index] = 900u + ctx.index;
            arena_release(&arena, whole, ctx);
        }
        result = vec4(a, b, kept, first == 0u && whole == 0u);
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
    if b != ARENA_EXHAUSTED {
        arena_release(&arena, b, ctx);
        let reused = arena_acquire(&arena, 4u, ctx);
        reuse_ok = reused == 3u;
        if reused != ARENA_EXHAUSTED {
            arena_release(&arena, reused, ctx);
        }
    }
    if a != ARENA_EXHAUSTED {
        arena_release(&arena, a, ctx);
    }
    return vec4(a == 0u && b == 3u, zero == ARENA_EXHAUSTED,
        large == ARENA_EXHAUSTED && full == ARENA_EXHAUSTED, reuse_ok);
}

@expects(vec4<bool>(true))
fn test_arena_capacity_arithmetic_does_not_wrap(ctx: WorkgroupContext) -> vec4<bool> {
    // Metadata only: these claims are never used to index a backing array.
    arena_init(&arena, 0xffffffffu, 0u, ctx);
    let a = arena_acquire(&arena, 0xfffffffeu, ctx);
    let overflow = arena_acquire(&arena, 2u, ctx);
    let last = arena_acquire(&arena, 1u, ctx);
    let full = arena_acquire(&arena, 1u, ctx);
    if last != ARENA_EXHAUSTED { arena_release(&arena, last, ctx); }
    if a != ARENA_EXHAUSTED { arena_release(&arena, a, ctx); }
    let entire = arena_acquire(&arena, 0xffffffffu, ctx);
    if entire != ARENA_EXHAUSTED { arena_release(&arena, entire, ctx); }
    return vec4(a == 0u, overflow == ARENA_EXHAUSTED,
        last == 0xfffffffeu && full == ARENA_EXHAUSTED, entire == 0u);
}

@expects(vec4<bool>(true))
fn test_arena_empty_and_reinitialized_capacity(ctx: WorkgroupContext) -> vec4<bool> {
    arena_init(&arena, 0u, 0u, ctx);
    let zero = arena_acquire(&arena, 0u, ctx);
    let one = arena_acquire(&arena, 1u, ctx);
    arena_init(&arena, 9u, 0u, ctx);
    let a = arena_acquire(&arena, 9u, ctx);
    if a != ARENA_EXHAUSTED { arena_release(&arena, a, ctx); }
    arena_init(&arena, 2u, 0u, ctx);
    let too_big = arena_acquire(&arena, 3u, ctx);
    let b = arena_acquire(&arena, 2u, ctx);
    if b != ARENA_EXHAUSTED { arena_release(&arena, b, ctx); }
    return vec4(zero == ARENA_EXHAUSTED && one == ARENA_EXHAUSTED,
        a == 0u, too_big == ARENA_EXHAUSTED, b == 0u);
}

@expects(vec4<bool>(true))
fn test_arena_independent_instances(ctx: WorkgroupContext) -> vec4<bool> {
    arena_init(&arena, 5u, 0u, ctx);
    arena_init(&other, 11u, 0u, ctx);
    let a = arena_acquire(&arena, 3u, ctx);
    let b = arena_acquire(&other, 7u, ctx);
    if a != ARENA_EXHAUSTED { arena_release(&arena, a, ctx); }
    let c = arena_acquire(&other, 4u, ctx);
    let d = arena_acquire(&arena, 5u, ctx);
    if d != ARENA_EXHAUSTED { arena_release(&arena, d, ctx); }
    if c != ARENA_EXHAUSTED { arena_release(&other, c, ctx); }
    if b != ARENA_EXHAUSTED { arena_release(&other, b, ctx); }
    return vec4(a == 0u, b == 0u, c == 7u, d == 0u);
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
    if parent != ARENA_EXHAUSTED { arena_release(&arena, parent, ctx); }
    let whole = arena_acquire(&arena, 10u, ctx);
    if whole != ARENA_EXHAUSTED { arena_release(&arena, whole, ctx); }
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
    if parent != ARENA_EXHAUSTED { arena_release(&arena, parent, ctx); }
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
fn test_arena_pool_places_runs_from_the_top_and_reuses_holes(ctx: WorkgroupContext) -> array<u32, 6> {
    // Ten blocks of four elements: block 0 holds elements 36 to 39.
    arena_init(&arena, 40u, 4u, ctx);
    let two_blocks = arena_pool_acquire(&arena, 5u, ctx);
    let one_block = arena_pool_acquire(&arena, 4u, ctx);
    let single = arena_pool_acquire(&arena, 1u, ctx);
    // Release out of order: the first claim's blocks become a hole.
    arena_pool_release(&arena, two_blocks, 5u, ctx);
    let refill = arena_pool_acquire(&arena, 8u, ctx);
    // Three blocks only fit past the claims, in blocks 4 to 6.
    let beyond = arena_pool_acquire(&arena, 9u, ctx);
    let stack = arena_acquire(&arena, 12u, ctx);
    return array<u32, 6>(two_blocks, one_block, single, refill, beyond, stack);
}

@expects(array<u32, 7>(12u, 8u, 4294967295u, 0u, 4294967295u, 4u, 0u))
fn test_arena_pool_edge_release_returns_space_to_the_stack(ctx: WorkgroupContext) -> array<u32, 7> {
    arena_init(&arena, 16u, 4u, ctx);
    let low = arena_pool_acquire(&arena, 4u, ctx);
    let edge = arena_pool_acquire(&arena, 4u, ctx);
    // The stack can reach only the 8 elements below the pool.
    let too_big = arena_acquire(&arena, 9u, ctx);
    arena_pool_release(&arena, edge, 4u, ctx);
    let stack = arena_acquire(&arena, 12u, ctx);
    // Block 0 is in use and the stack covers blocks 1 to 3.
    let blocked = arena_pool_acquire(&arena, 1u, ctx);
    let missing = arena_max_missing(&arena, ctx);
    if stack != ARENA_EXHAUSTED { arena_release(&arena, stack, ctx); }
    arena_pool_release(&arena, low, 4u, ctx);
    let whole = arena_acquire(&arena, 16u, ctx);
    return array<u32, 7>(low, edge, too_big, stack, blocked, missing, whole);
}

@expects(array<u32, 6>(0u, 4u, 4294967295u, 2u, 4294967295u, 3u))
fn test_arena_ends_meet_with_a_partial_block_left_to_the_stack(ctx: WorkgroupContext) -> array<u32, 6> {
    // Three whole blocks of three elements and one element only the stack can use.
    arena_init(&arena, 10u, 3u, ctx);
    let stack = arena_acquire(&arena, 2u, ctx);
    // Blocks 0 and 1 lie above the stack; block 2 would overlap it.
    let pool = arena_pool_acquire(&arena, 6u, ctx);
    let pool_full = arena_pool_acquire(&arena, 1u, ctx);
    let gap = arena_acquire(&arena, 2u, ctx);
    let stack_full = arena_acquire(&arena, 1u, ctx);
    return array<u32, 6>(stack, pool, pool_full, gap, stack_full, arena_max_missing(&arena, ctx));
}

@expects(array<u32, 7>(33u, 31u, 0u, 4294967295u, 31u, 0u, 0u))
fn test_arena_pool_bitmap_spans_both_words_and_all_64_blocks(ctx: WorkgroupContext) -> array<u32, 7> {
    arena_init(&arena, 64u, 1u, ctx);
    let low = arena_pool_acquire(&arena, 31u, ctx);
    // Blocks 31 and 32 straddle the two bitmap words.
    let straddle = arena_pool_acquire(&arena, 2u, ctx);
    // Blocks 33 to 63 fill the bitmap, including block 63.
    let high = arena_pool_acquire(&arena, 31u, ctx);
    let full = arena_pool_acquire(&arena, 1u, ctx);
    arena_pool_release(&arena, straddle, 2u, ctx);
    let again = arena_pool_acquire(&arena, 2u, ctx);
    // Releasing the highest blocks leaves blocks 0 to 32 in use.
    arena_pool_release(&arena, high, 31u, ctx);
    let stack = arena_acquire(&arena, 31u, ctx);
    if stack != ARENA_EXHAUSTED { arena_release(&arena, stack, ctx); }
    arena_pool_release(&arena, again, 2u, ctx);
    arena_pool_release(&arena, low, 31u, ctx);
    let whole = arena_acquire(&arena, 64u, ctx);
    return array<u32, 7>(low, straddle, high, full, again, stack, whole);
}

@expects(array<u32, 6>(12u, 8u, 4u, 0u, 4294967295u, 4u))
fn test_arena_pool_shortfall_counts_the_longest_free_run(ctx: WorkgroupContext) -> array<u32, 6> {
    arena_init(&arena, 16u, 4u, ctx);
    let a = arena_pool_acquire(&arena, 4u, ctx);
    let b = arena_pool_acquire(&arena, 4u, ctx);
    let c = arena_pool_acquire(&arena, 4u, ctx);
    let stack = arena_acquire(&arena, 4u, ctx);
    // Blocks 0 and 2 are free but not adjacent; block 3 lies under the stack.
    arena_pool_release(&arena, a, 4u, ctx);
    arena_pool_release(&arena, c, 4u, ctx);
    let split = arena_pool_acquire(&arena, 8u, ctx);
    return array<u32, 6>(a, b, c, stack, split, arena_max_missing(&arena, ctx));
}

// Tries at either end that do not fit fail without recording a shortfall; tries
// that fit claim the same elements as the acquires would. Acquires that fail
// afterwards still record their own shortfall.
@expects(array<u32, 8>(4294967295u, 0u, 0u, 4u, 8u, 0u, 2u, 4u))
fn test_arena_tries_claim_like_acquires_and_record_no_shortfall(ctx: WorkgroupContext) -> array<u32, 8> {
    arena_init(&arena, 16u, 4u, ctx);
    let held = arena_acquire(&arena, 4u, ctx);
    // 12 elements are free: three pool blocks, or a 12-element stack region.
    let stack_too_big = arena_try_acquire(&arena, 13u, ctx);
    let pool_too_big = arena_pool_try_acquire(&arena, 13u, ctx);
    let zero = arena_try_acquire(&arena, 0u, ctx) & arena_pool_try_acquire(&arena, 0u, ctx);
    let quiet = arena_max_missing(&arena, ctx);
    let stack = arena_try_acquire(&arena, 4u, ctx);
    let pool = arena_pool_try_acquire(&arena, 8u, ctx);
    let full = arena_try_acquire(&arena, 1u, ctx) & arena_pool_try_acquire(&arena, 1u, ctx);
    let still_quiet = arena_max_missing(&arena, ctx);
    // With nothing free, a 2-element stack acquire is 2 short, and a pool
    // acquire of one block is 4 short.
    let stack_failed = arena_acquire(&arena, 2u, ctx);
    let stack_recorded = arena_max_missing(&arena, ctx);
    let pool_failed = arena_pool_acquire(&arena, 1u, ctx);
    let pool_recorded = arena_max_missing(&arena, ctx);
    return array<u32, 8>(
        stack_too_big & pool_too_big & zero & full & stack_failed & pool_failed,
        quiet,
        still_quiet,
        stack,
        pool,
        held,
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
    if stack != ARENA_EXHAUSTED { arena_release(&arena, stack, ctx); }
    // A block size of zero disables the pool; zero requests record nothing.
    arena_init(&arena, 10u, 0u, ctx);
    let disabled = arena_pool_acquire(&arena, 3u, ctx);
    let disabled_missing = arena_max_missing(&arena, ctx);
    let zero = arena_pool_acquire(&arena, 0u, ctx);
    let whole = arena_acquire(&arena, 10u, ctx);
    return array<u32, 6>(huge, saturated, disabled, disabled_missing, zero, whole);
}

@expects(vec4<bool>(true))
fn test_arena_pool_claim_and_parent_stack_claim_keep_their_data(ctx: WorkgroupContext) -> vec4<bool> {
    arena_init(&arena, 2u * WORKGROUP_SIZE, WORKGROUP_SIZE, ctx);
    let parent = arena_acquire(&arena, WORKGROUP_SIZE, ctx);
    var result = vec4<bool>(false);
    if parent != ARENA_EXHAUSTED {
        words[parent + ctx.index] = 3u + 7u * ctx.index;
        let pooled = arena_pool_acquire(&arena, WORKGROUP_SIZE, ctx);
        if pooled != ARENA_EXHAUSTED {
            words[pooled + ctx.index] = 500u + ctx.index;
            workgroupBarrier();
            let next = (ctx.index + 1u) % WORKGROUP_SIZE;
            result.x = parent == 0u && pooled == WORKGROUP_SIZE;
            result.y = words[parent + next] == 3u + 7u * next && words[pooled + next] == 500u + next;
            // The stack's release leaves the pool claim live.
            arena_release(&arena, parent, ctx);
            let full = arena_acquire(&arena, WORKGROUP_SIZE + 1u, ctx);
            result.z = full == ARENA_EXHAUSTED && words[pooled + next] == 500u + next;
            arena_pool_release(&arena, pooled, WORKGROUP_SIZE, ctx);
            let whole = arena_acquire(&arena, 2u * WORKGROUP_SIZE, ctx);
            result.w = whole == 0u;
        }
    }
    return result;
}

