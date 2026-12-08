import workgroup::arena::ARENA_EXHAUSTED;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::{
    SCRATCH_SIZE, ATOMIC_SCRATCH_SIZE, scratch, scratch_acquire, scratch_release,
    atomic_scratch, atomic_scratch_acquire, atomic_scratch_release,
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
