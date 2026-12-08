public import workgroup::context::WORKGROUP_SIZE;
import workgroup::dispatch::{dispatch_size_1d, linear_invocation_index};

@group(0) @binding(0) var<storage, read_write> items: array<u32>;
@group(0) @binding(1) var<storage, read> item_count: u32;
@group(0) @binding(2) var<storage, read_write> indirect_args: array<u32, 3>;

// Run as one invocation before `process`. Create both pipelines with the same
// `WORKGROUP_SIZE`, then dispatch `process` indirectly from `indirect_args`.
@compute @workgroup_size(1)
fn size_dispatch() {
    let groups = dispatch_size_1d(item_count, WORKGROUP_SIZE, 65535u);
    indirect_args[0] = groups.x;
    indirect_args[1] = groups.y;
    indirect_args[2] = groups.z;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn process(
    @builtin(workgroup_id) workgroup_id: vec3u,
    @builtin(num_workgroups) num_workgroups: vec3u,
    @builtin(local_invocation_index) local_index: u32,
) {
    let i = linear_invocation_index(workgroup_id, num_workgroups, local_index, WORKGROUP_SIZE);
    if i < item_count {
        items[i] = items[i] * 2u;
    }
}
