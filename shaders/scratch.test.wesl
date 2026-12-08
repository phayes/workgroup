import workgroup::arena::ARENA_EXHAUSTED;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::{
    SCRATCH_SIZE, ATOMIC_SCRATCH_SIZE, scratch, scratch_acquire, scratch_release,
    atomic_scratch, atomic_scratch_acquire, atomic_scratch_release,
    SCRATCH_POOL_BLOCK_WORDS, scratch_max_missing, scratch_pool_acquire, scratch_pool_release,
    atomic_scratch_pool_acquire, atomic_scratch_pool_release,
};

@pipeline_override(SCRATCH_SIZE, 23u)
@pipeline_override(ATOMIC_SCRATCH_SIZE, 11u)
@expects(vec4<bool>(true))
fn test_pool_exhaustion_and_independent_lifo_reuse(ctx: WorkgroupContext) -> vec4<bool> {
    let ordinary = scratch_acquire(7u, ctx);
    let atomic = atomic_scratch_acquire(11u, ctx);
    var result = vec4<bool>(false);
    if ordinary != ARENA_EXHAUSTED && atomic != ARENA_EXHAUSTED {
        if ctx.index == 0u {
            scratch[ordinary] = 79u;
            atomicStore(&atomic_scratch[atomic], 113u);
        }
        let zero = scratch_acquire(0u, ctx);
        let too_big = scratch_acquire(17u, ctx);
        let atomic_full = atomic_scratch_acquire(1u, ctx);
        let tail = scratch_acquire(16u, ctx);
        if tail != ARENA_EXHAUSTED {
            result.x = ordinary == 0u && tail == 7u && atomic == 0u;
            result.y = zero == ARENA_EXHAUSTED && too_big == ARENA_EXHAUSTED && atomic_full == ARENA_EXHAUSTED;
            result.z = scratch[ordinary] == 79u && atomicLoad(&atomic_scratch[atomic]) == 113u;
            scratch_release(tail, ctx);
        }
        atomic_scratch_release(atomic, ctx);
        scratch_release(ordinary, ctx);
        let whole = scratch_acquire(23u, ctx);
        let atomic_whole = atomic_scratch_acquire(11u, ctx);
        result.w = whole == 0u && atomic_whole == 0u;
        if whole != ARENA_EXHAUSTED { scratch_release(whole, ctx); }
        if atomic_whole != ARENA_EXHAUSTED { atomic_scratch_release(atomic_whole, ctx); }
    }
    return result;
}

// The ordinary pool uses an explicit 5-word block; the atomic pool derives
// ceil(130 / 64) = 3 words. Each buffer's two ends meet independently.
@pipeline_override(SCRATCH_SIZE, 20u)
@pipeline_override(SCRATCH_POOL_BLOCK_WORDS, 5u)
@pipeline_override(ATOMIC_SCRATCH_SIZE, 130u)
@expects(array<u32, 8>(10u, 124u, 0u, 4294967295u, 1u, 0u, 1u, 1u))
fn test_scratch_pool_ends_share_each_buffer(ctx: WorkgroupContext) -> array<u32, 8> {
    let pooled = scratch_pool_acquire(6u, ctx);
    let atomic_pooled = atomic_scratch_pool_acquire(4u, ctx);
    if ctx.index == 0u && pooled != ARENA_EXHAUSTED && atomic_pooled != ARENA_EXHAUSTED {
        scratch[pooled + 5u] = 61u;
        atomicStore(&atomic_scratch[atomic_pooled + 3u], 67u);
    }
    // The ordinary stack reaches only the 10 words below its pool claim.
    let stack = scratch_acquire(10u, ctx);
    let stack_full = scratch_acquire(1u, ctx);
    let missing = scratch_max_missing(ctx);
    workgroupBarrier();
    var kept = 0u;
    var atomic_kept = 0u;
    if pooled != ARENA_EXHAUSTED && atomic_pooled != ARENA_EXHAUSTED {
        kept = select(0u, 1u, scratch[pooled + 5u] == 61u);
        atomic_kept = select(0u, 1u, atomicLoad(&atomic_scratch[atomic_pooled + 3u]) == 67u);
    }
    if stack != ARENA_EXHAUSTED { scratch_release(stack, ctx); }
    if atomic_pooled != ARENA_EXHAUSTED { atomic_scratch_pool_release(atomic_pooled, 4u, ctx); }
    if pooled != ARENA_EXHAUSTED { scratch_pool_release(pooled, 6u, ctx); }
    let whole = scratch_acquire(20u, ctx);
    if whole != ARENA_EXHAUSTED { scratch_release(whole, ctx); }
    let atomic_whole = atomic_scratch_acquire(130u, ctx);
    if atomic_whole != ARENA_EXHAUSTED { atomic_scratch_release(atomic_whole, ctx); }
    return array<u32, 8>(pooled, atomic_pooled, stack, stack_full, missing, whole + atomic_whole, kept, atomic_kept);
}
