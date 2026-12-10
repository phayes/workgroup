import workgroup::arena::{ARENA_EXHAUSTED, allocation_ok};
import workgroup::context::WorkgroupContext;
import workgroup::scratch::{
    ATOMIC_SCRATCH_SIZE,
    SCRATCH_POOL_BLOCK_WORDS,
    SCRATCH_SIZE,
    atomic_scratch,
    atomic_scratch_acquire,
    atomic_scratch_max_missing,
    atomic_scratch_pool_acquire,
    atomic_scratch_pool_try_acquire,
    atomic_scratch_release,
    atomic_scratch_try_acquire,
    scratch,
    scratch_acquire,
    scratch_max_missing,
    scratch_pool_acquire,
    scratch_pool_try_acquire,
    scratch_release,
    scratch_try_acquire
};

@expects(vec4<bool>(true))
@pipeline_override(SCRATCH_SIZE, 23u)
@pipeline_override(ATOMIC_SCRATCH_SIZE, 11u)
fn test_pool_exhaustion_and_independent_lifo_reuse(ctx: WorkgroupContext) -> vec4<bool> {
    let ordinary = scratch_acquire(7u, ctx);
    let atomic = atomic_scratch_acquire(11u, ctx);
    var result = vec4<bool>(false);
    if allocation_ok(ordinary) && allocation_ok(atomic) {
        if ctx.index == 0u {
            scratch[ordinary.first] = 79u;
            atomicStore(&atomic_scratch[atomic.first], 113u);
        }
        let zero = scratch_acquire(0u, ctx);
        let too_big = scratch_acquire(17u, ctx);
        let atomic_full = atomic_scratch_acquire(1u, ctx);
        let tail = scratch_acquire(16u, ctx);
        if allocation_ok(tail) {
            result.x = ordinary.first == 0u && tail.first == 7u && atomic.first == 0u;
            result.y = zero.first == ARENA_EXHAUSTED && too_big.first == ARENA_EXHAUSTED
                && atomic_full.first == ARENA_EXHAUSTED;
            result.z = scratch[ordinary.first] == 79u
                && atomicLoad(&atomic_scratch[atomic.first]) == 113u;
            scratch_release(tail, ctx);
        }
        atomic_scratch_release(atomic, ctx);
        scratch_release(ordinary, ctx);
        let whole = scratch_acquire(23u, ctx);
        let atomic_whole = atomic_scratch_acquire(11u, ctx);
        result.w = whole.first == 0u && atomic_whole.first == 0u;
        if allocation_ok(whole) {
            scratch_release(whole, ctx);
        }
        if allocation_ok(atomic_whole) {
            atomic_scratch_release(atomic_whole, ctx);
        }
    }
    return result;
}

// A try that does not fit fails without recording a shortfall; one that fits
// claims the same words as an acquire would. An acquire that fails afterwards
// still records its own shortfall.
@expects(array<u32, 8>(4294967295u, 4294967295u, 0u, 7u, 4294967295u, 0u, 0u, 3u))
@pipeline_override(SCRATCH_SIZE, 23u)
@pipeline_override(ATOMIC_SCRATCH_SIZE, 11u)
fn test_try_acquire_claims_like_acquire_and_records_no_shortfall(
    ctx: WorkgroupContext,
) -> array<u32, 8> {
    let held = scratch_acquire(7u, ctx);
    let too_big = scratch_try_acquire(17u, ctx);
    let zero = scratch_try_acquire(0u, ctx);
    let atomic_too_big = atomic_scratch_try_acquire(12u, ctx);
    let quiet = scratch_max_missing(ctx) + atomic_scratch_max_missing(ctx);
    let tail = scratch_try_acquire(16u, ctx);
    let full = scratch_try_acquire(1u, ctx);
    let atomic_whole = atomic_scratch_try_acquire(11u, ctx);
    let still_quiet = scratch_max_missing(ctx) + atomic_scratch_max_missing(ctx);
    if allocation_ok(atomic_whole) {
        atomic_scratch_release(atomic_whole, ctx);
    }
    if allocation_ok(tail) {
        scratch_release(tail, ctx);
    }
    // With 16 words free, a 19-word acquire is 3 short.
    let failed = scratch_acquire(19u, ctx);
    let recorded = select(0u, scratch_max_missing(ctx), failed.first == ARENA_EXHAUSTED);
    if allocation_ok(held) {
        scratch_release(held, ctx);
    }
    return array<u32, 8>(
            too_big.first & atomic_too_big.first,
            zero.first,
            quiet,
            tail.first,
            full.first,
            atomic_whole.first,
            still_quiet,
            recorded,
        );
}

// The same at the pool end of each buffer, with 5-word ordinary blocks and
// ceil(130 / 64) = 3-word atomic blocks.
@expects(array<u32, 8>(4294967295u, 0u, 10u, 124u, 4294967295u, 0u, 5u, 9u))
@pipeline_override(SCRATCH_SIZE, 20u)
@pipeline_override(SCRATCH_POOL_BLOCK_WORDS, 5u)
@pipeline_override(ATOMIC_SCRATCH_SIZE, 130u)
fn test_pool_try_acquire_claims_like_pool_acquire_and_records_no_shortfall(
    ctx: WorkgroupContext,
) -> array<u32, 8> {
    // The stack holds 10 words, so only two ordinary blocks are reachable.
    let stack = scratch_acquire(10u, ctx);
    let too_big = scratch_pool_try_acquire(11u, ctx);
    let zero = scratch_pool_try_acquire(0u, ctx).first
        & atomic_scratch_pool_try_acquire(0u, ctx).first;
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
    if allocation_ok(atomic_pooled) {
        atomic_scratch_release(atomic_pooled, ctx);
    }
    if allocation_ok(pooled) {
        scratch_release(pooled, ctx);
    }
    if allocation_ok(stack) {
        scratch_release(stack, ctx);
    }
    return array<u32, 8>(
            too_big.first & zero & atomic_too_big.first & failed.first & atomic_failed.first,
            quiet,
            pooled.first,
            atomic_pooled.first,
            full.first,
            still_quiet,
            recorded,
            atomic_recorded,
        );
}

// The ordinary pool uses an explicit 5-word block; the atomic pool derives
// ceil(130 / 64) = 3 words. Each buffer's two ends meet independently.
@expects(array<u32, 8>(10u, 124u, 0u, 4294967295u, 1u, 0u, 1u, 1u))
@pipeline_override(SCRATCH_SIZE, 20u)
@pipeline_override(SCRATCH_POOL_BLOCK_WORDS, 5u)
@pipeline_override(ATOMIC_SCRATCH_SIZE, 130u)
fn test_scratch_pool_ends_share_each_buffer(ctx: WorkgroupContext) -> array<u32, 8> {
    let pooled = scratch_pool_acquire(6u, ctx);
    let atomic_pooled = atomic_scratch_pool_acquire(4u, ctx);
    if ctx.index == 0u && allocation_ok(pooled) && allocation_ok(atomic_pooled) {
        scratch[pooled.first + 5u] = 61u;
        atomicStore(&atomic_scratch[atomic_pooled.first + 3u], 67u);
    }
    // The ordinary stack reaches only the 10 words below its pool claim.
    let stack = scratch_acquire(10u, ctx);
    let stack_full = scratch_acquire(1u, ctx);
    let missing = scratch_max_missing(ctx);
    workgroupBarrier();
    var kept = 0u;
    var atomic_kept = 0u;
    if allocation_ok(pooled) && allocation_ok(atomic_pooled) {
        kept = select(0u, 1u, scratch[pooled.first + 5u] == 61u);
        atomic_kept = select(0u, 1u, atomicLoad(&atomic_scratch[atomic_pooled.first + 3u]) == 67u);
    }
    if allocation_ok(stack) {
        scratch_release(stack, ctx);
    }
    if allocation_ok(atomic_pooled) {
        atomic_scratch_release(atomic_pooled, ctx);
    }
    if allocation_ok(pooled) {
        scratch_release(pooled, ctx);
    }
    let whole = scratch_acquire(20u, ctx);
    if allocation_ok(whole) {
        scratch_release(whole, ctx);
    }
    let atomic_whole = atomic_scratch_acquire(130u, ctx);
    if allocation_ok(atomic_whole) {
        atomic_scratch_release(atomic_whole, ctx);
    }
    return array<u32, 8>(
            pooled.first,
            atomic_pooled.first,
            stack.first,
            stack_full.first,
            missing,
            whole.first + atomic_whole.first,
            kept,
            atomic_kept,
        );
}

// Both scratch buffers report the reserved length: exact for stack requests,
// rounded up to whole blocks for pool requests, and zero for failed requests.
@expects(array<u32, 8>(7u, 10u, 3u, 6u, 0u, 0u, 20u, 130u))
@pipeline_override(SCRATCH_SIZE, 20u)
@pipeline_override(SCRATCH_POOL_BLOCK_WORDS, 5u)
@pipeline_override(ATOMIC_SCRATCH_SIZE, 130u)
fn test_scratch_allocations_report_their_reserved_length(ctx: WorkgroupContext) -> array<u32, 8> {
    let stack = scratch_acquire(7u, ctx);
    let pooled = scratch_pool_acquire(6u, ctx);
    let atomic_stack = atomic_scratch_try_acquire(3u, ctx);
    let atomic_pooled = atomic_scratch_pool_try_acquire(4u, ctx);
    let failed = scratch_acquire(21u, ctx);
    let atomic_failed = atomic_scratch_pool_acquire(0u, ctx);
    if allocation_ok(atomic_pooled) {
        atomic_scratch_release(atomic_pooled, ctx);
    }
    if allocation_ok(atomic_stack) {
        atomic_scratch_release(atomic_stack, ctx);
    }
    if allocation_ok(pooled) {
        scratch_release(pooled, ctx);
    }
    if allocation_ok(stack) {
        scratch_release(stack, ctx);
    }
    // After release, each entire buffer is available for a stack allocation,
    // including the extra words reserved by rounding up pool requests.
    let whole = scratch_acquire(20u, ctx);
    let atomic_whole = atomic_scratch_acquire(130u, ctx);
    if allocation_ok(whole) {
        scratch_release(whole, ctx);
    }
    if allocation_ok(atomic_whole) {
        atomic_scratch_release(atomic_whole, ctx);
    }
    return array<u32, 8>(
            stack.length,
            pooled.length,
            atomic_stack.length,
            atomic_pooled.length,
            failed.length,
            atomic_failed.length,
            whole.length,
            atomic_whole.length,
        );
}

// Each buffer uses one function to release both stack and pool allocations.
// Successful releases return true; a failed allocation and immediate repeat
// releases return false.
@expects(array<u32, 8>(0u, 1u, 0u, 1u, 0u, 1u, 0u, 1u))
@pipeline_override(SCRATCH_SIZE, 20u)
@pipeline_override(SCRATCH_POOL_BLOCK_WORDS, 5u)
@pipeline_override(ATOMIC_SCRATCH_SIZE, 130u)
fn test_scratch_release_serves_both_ends_and_rejects_bad_requests(
    ctx: WorkgroupContext,
) -> array<u32, 8> {
    let stack = scratch_acquire(10u, ctx);
    let pooled = scratch_pool_acquire(6u, ctx);
    let atomic_stack = atomic_scratch_acquire(3u, ctx);
    let atomic_pooled = atomic_scratch_pool_acquire(4u, ctx);
    let failed = scratch_try_acquire(21u, ctx);
    let failed_released = scratch_release(failed, ctx);
    let pool_released = scratch_release(pooled, ctx);
    let pool_again = scratch_release(pooled, ctx);
    let stack_released = scratch_release(stack, ctx);
    let stack_again = scratch_release(stack, ctx);
    let atomic_pool_released = atomic_scratch_release(atomic_pooled, ctx);
    let atomic_pool_again = atomic_scratch_release(atomic_pooled, ctx);
    let atomic_stack_released = atomic_scratch_release(atomic_stack, ctx);
    return array<u32, 8>(
            u32(failed_released),
            u32(pool_released),
            u32(pool_again),
            u32(stack_released),
            u32(stack_again),
            u32(atomic_pool_released),
            u32(atomic_pool_again),
            u32(atomic_stack_released),
        );
}
