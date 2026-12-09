import workgroup::arena::ARENA_EXHAUSTED;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::{
    SCRATCH_SIZE, ATOMIC_SCRATCH_SIZE, scratch, scratch_acquire, scratch_release,
    atomic_scratch, atomic_scratch_acquire, atomic_scratch_release,
    SCRATCH_POOL_BLOCK_WORDS, scratch_max_missing, scratch_pool_acquire, scratch_pool_release,
    atomic_scratch_pool_acquire, atomic_scratch_pool_release,
    scratch_try_acquire, atomic_scratch_try_acquire, atomic_scratch_max_missing,
    scratch_pool_try_acquire, atomic_scratch_pool_try_acquire,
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

// A try that does not fit fails without recording a shortfall; one that fits
// claims the same words as an acquire would. An acquire that fails afterwards
// still records its own shortfall.
@pipeline_override(SCRATCH_SIZE, 23u)
@pipeline_override(ATOMIC_SCRATCH_SIZE, 11u)
@expects(array<u32, 8>(4294967295u, 4294967295u, 0u, 7u, 4294967295u, 0u, 0u, 3u))
fn test_try_acquire_claims_like_acquire_and_records_no_shortfall(ctx: WorkgroupContext) -> array<u32, 8> {
    let held = scratch_acquire(7u, ctx);
    let too_big = scratch_try_acquire(17u, ctx);
    let zero = scratch_try_acquire(0u, ctx);
    let atomic_too_big = atomic_scratch_try_acquire(12u, ctx);
    let quiet = scratch_max_missing(ctx) + atomic_scratch_max_missing(ctx);
    let tail = scratch_try_acquire(16u, ctx);
    let full = scratch_try_acquire(1u, ctx);
    let atomic_whole = atomic_scratch_try_acquire(11u, ctx);
    let still_quiet = scratch_max_missing(ctx) + atomic_scratch_max_missing(ctx);
    if atomic_whole != ARENA_EXHAUSTED { atomic_scratch_release(atomic_whole, ctx); }
    if tail != ARENA_EXHAUSTED { scratch_release(tail, ctx); }
    // With 16 words free, a 19-word acquire is 3 short.
    let failed = scratch_acquire(19u, ctx);
    let recorded = select(0u, scratch_max_missing(ctx), failed == ARENA_EXHAUSTED);
    if held != ARENA_EXHAUSTED { scratch_release(held, ctx); }
    return array<u32, 8>(too_big & atomic_too_big, zero, quiet, tail, full, atomic_whole, still_quiet, recorded);
}

// The same at the pool end of each buffer, with 5-word ordinary blocks and
// ceil(130 / 64) = 3-word atomic blocks.
@pipeline_override(SCRATCH_SIZE, 20u)
@pipeline_override(SCRATCH_POOL_BLOCK_WORDS, 5u)
@pipeline_override(ATOMIC_SCRATCH_SIZE, 130u)
@expects(array<u32, 8>(4294967295u, 0u, 10u, 124u, 4294967295u, 0u, 5u, 9u))
fn test_pool_try_acquire_claims_like_pool_acquire_and_records_no_shortfall(ctx: WorkgroupContext) -> array<u32, 8> {
    // The stack holds 10 words, so only two ordinary blocks are reachable.
    let stack = scratch_acquire(10u, ctx);
    let too_big = scratch_pool_try_acquire(11u, ctx);
    let zero = scratch_pool_try_acquire(0u, ctx) & atomic_scratch_pool_try_acquire(0u, ctx);
    let atomic_too_big = atomic_scratch_pool_try_acquire(131u, ctx);
    let quiet = scratch_max_missing(ctx) + atomic_scratch_max_missing(ctx);
    let pooled = scratch_pool_try_acquire(6u, ctx);
    let atomic_pooled = atomic_scratch_pool_try_acquire(4u, ctx);
    let full = scratch_pool_try_acquire(1u, ctx);
    let still_quiet = scratch_max_missing(ctx) + atomic_scratch_max_missing(ctx);
    // With no ordinary block free, a pool acquire of one block is 5 short. An
    // atomic pool acquire of 130 words needs 44 blocks; the longest free run
    // is 41, so it is 3 blocks, 9 words, short.
    let failed = scratch_pool_acquire(1u, ctx);
    let atomic_failed = atomic_scratch_pool_acquire(130u, ctx);
    let recorded = scratch_max_missing(ctx);
    let atomic_recorded = atomic_scratch_max_missing(ctx);
    if atomic_pooled != ARENA_EXHAUSTED { atomic_scratch_pool_release(atomic_pooled, 4u, ctx); }
    if pooled != ARENA_EXHAUSTED { scratch_pool_release(pooled, 6u, ctx); }
    if stack != ARENA_EXHAUSTED { scratch_release(stack, ctx); }
    return array<u32, 8>(
        too_big & zero & atomic_too_big & failed & atomic_failed,
        quiet,
        pooled,
        atomic_pooled,
        full,
        still_quiet,
        recorded,
        atomic_recorded,
    );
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
