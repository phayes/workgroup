import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::arena::{Arena, BufferSlice, ARENA_EXHAUSTED, arena_init, arena_acquire, arena_release, arena_max_missing};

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
    arena_init(&arena, 2u * WORKGROUP_SIZE, ctx);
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
    arena_init(&arena, 10u, ctx);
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
    arena_init(&arena, 0xffffffffu, ctx);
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
    arena_init(&arena, 0u, ctx);
    let zero = arena_acquire(&arena, 0u, ctx);
    let one = arena_acquire(&arena, 1u, ctx);
    arena_init(&arena, 9u, ctx);
    let a = arena_acquire(&arena, 9u, ctx);
    if a != ARENA_EXHAUSTED { arena_release(&arena, a, ctx); }
    arena_init(&arena, 2u, ctx);
    let too_big = arena_acquire(&arena, 3u, ctx);
    let b = arena_acquire(&arena, 2u, ctx);
    if b != ARENA_EXHAUSTED { arena_release(&arena, b, ctx); }
    return vec4(zero == ARENA_EXHAUSTED && one == ARENA_EXHAUSTED,
        a == 0u, too_big == ARENA_EXHAUSTED, b == 0u);
}

@expects(vec4<bool>(true))
fn test_arena_independent_instances(ctx: WorkgroupContext) -> vec4<bool> {
    arena_init(&arena, 5u, ctx);
    arena_init(&other, 11u, ctx);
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
    arena_init(&arena, 10u, ctx);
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
    arena_init(&arena, 10u, ctx);
    return vec4u(initial, after_zero, after_success, arena_max_missing(&arena, ctx));
}

@expects(vec3u(4294967294u, 4294967295u, 0u))
fn test_arena_shortfall_never_adds_capacity_to_request(ctx: WorkgroupContext) -> vec3u {
    arena_init(&arena, 0xffffffffu, ctx);
    let parent = arena_acquire(&arena, 0xfffffffeu, ctx);
    let failed = arena_acquire(&arena, 0xffffffffu, ctx);
    let near_limit = arena_max_missing(&arena, ctx);
    if parent != ARENA_EXHAUSTED { arena_release(&arena, parent, ctx); }
    arena_init(&arena, 0u, ctx);
    let failed_empty = arena_acquire(&arena, 0xffffffffu, ctx);
    let empty = arena_max_missing(&arena, ctx);
    arena_init(&arena, 0u, ctx);
    let zero = arena_acquire(&arena, 0u, ctx);
    return vec3u(near_limit, empty, arena_max_missing(&arena, ctx));
}

@expects(vec4u(6u, 3u, 6u, 0u))
fn test_arena_shortfalls_are_independent(ctx: WorkgroupContext) -> vec4u {
    arena_init(&arena, 3u, ctx);
    arena_init(&other, 5u, ctx);
    let failed_a = arena_acquire(&arena, 9u, ctx);
    let failed_b = arena_acquire(&other, 8u, ctx);
    let a = arena_max_missing(&arena, ctx);
    let b = arena_max_missing(&other, ctx);
    arena_init(&other, 5u, ctx);
    return vec4u(a, b, arena_max_missing(&arena, ctx), arena_max_missing(&other, ctx));
}

