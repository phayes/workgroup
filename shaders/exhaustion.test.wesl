import workgroup::arena::allocation_ok;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::{
    ATOMIC_SCRATCH_SIZE,
    SCRATCH_SIZE,
    atomic_scratch_acquire,
    atomic_scratch_max_missing,
    atomic_scratch_release,
    scratch_acquire,
    scratch_max_missing,
    scratch_release
};

@expects(vec4u(0u, 0u, 0u, 0u))
@pipeline_override(SCRATCH_SIZE, 1u)
@pipeline_override(ATOMIC_SCRATCH_SIZE, 3u)
fn test_zero_requests_and_successful_claims_do_not_report_exhaustion(
    ctx: WorkgroupContext,
) -> vec4u {
    let zero = scratch_acquire(0u, ctx);
    let atomic_zero = atomic_scratch_acquire(0u, ctx);
    let before = vec2u(scratch_max_missing(ctx), atomic_scratch_max_missing(ctx));
    let ordinary = scratch_acquire(1u, ctx);
    let atomic = atomic_scratch_acquire(3u, ctx);
    if allocation_ok(ordinary) {
        scratch_release(ordinary, ctx);
    }
    if allocation_ok(atomic) {
        atomic_scratch_release(atomic, ctx);
    }
    return vec4u(before, scratch_max_missing(ctx), atomic_scratch_max_missing(ctx));
}
