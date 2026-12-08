public import workgroup::context::{WORKGROUP_SIZE, require_workgroup_config, require_power_of_two_workgroup};

var<workgroup> scratch: array<u32, WORKGROUP_SIZE>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(local_invocation_index) lane: u32) {
    require_workgroup_config();
    require_power_of_two_workgroup();
    scratch[lane] = lane;
}
