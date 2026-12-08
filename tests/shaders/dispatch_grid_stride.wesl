public import workgroup::context::WORKGROUP_SIZE;
import workgroup::dispatch::{
    dispatch_invocation_count,
    grid_stride_next,
    linear_invocation_index
};

@group(0) @binding(0) var<storage, read_write> items: array<u32>;

// Dispatch any number of workgroups; each invocation handles every item
// `stride` apart from its first one.
@compute @workgroup_size(WORKGROUP_SIZE)
fn process_all(
    @builtin(workgroup_id) workgroup_id: vec3u,
    @builtin(num_workgroups) num_workgroups: vec3u,
    @builtin(local_invocation_index) local_index: u32,
) {
    let count = arrayLength(&items);
    let stride = dispatch_invocation_count(num_workgroups, WORKGROUP_SIZE);
    var i = linear_invocation_index(workgroup_id, num_workgroups, local_index, WORKGROUP_SIZE);
    for (; i < count; i = grid_stride_next(i, stride, count)) {
        items[i] = items[i] * 2u;
    }
}
