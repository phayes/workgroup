// Each workgroup asks both scratch pools for more than they may hold, then
// reports each pool's shortfall into its own slot. Requests grow with the
// workgroup ID so the host can tell a maximum from a single report.
public import workgroup::context::WORKGROUP_SIZE;
public import workgroup::scratch::{SCRATCH_SIZE, ATOMIC_SCRATCH_SIZE};
import workgroup::arena::allocation_ok;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::{
    scratch, scratch_acquire, scratch_release, scratch_report_exhaustion,
    atomic_scratch, atomic_scratch_acquire, atomic_scratch_release, atomic_scratch_report_exhaustion,
};

@group(0) @binding(0) var<storage, read_write> reports: array<atomic<u32>, 2>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    // Workgroup g asks for 8 + 2g ordinary words and 3 + g atomic words.
    let ordinary = scratch_acquire(8u + 2u * group.x, ctx);
    let atomic = atomic_scratch_acquire(3u + group.x, ctx);

    // Touch successful regions so the pools stay in the linked shader.
    if allocation_ok(atomic) {
        if ctx.index == 0u {
            atomicStore(&atomic_scratch[atomic.first], 1u);
        }
        workgroupBarrier();
        atomic_scratch_release(atomic, ctx);
    }
    if allocation_ok(ordinary) {
        if ctx.index == 0u {
            scratch[ordinary.first] = 1u;
        }
        workgroupBarrier();
        scratch_release(ordinary, ctx);
    }

    scratch_report_exhaustion(&reports[0], ctx);
    atomic_scratch_report_exhaustion(&reports[1], ctx);
}
