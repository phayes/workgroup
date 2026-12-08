// The arena API requires the pointer feature.
@if(unrestricted_pointer_parameters)
public import workgroup::context::WORKGROUP_SIZE;
@if(unrestricted_pointer_parameters)
import workgroup::context::WorkgroupContext;
@if(unrestricted_pointer_parameters)
import workgroup::arena::{
    Arena, ARENA_EXHAUSTED, arena_init, arena_acquire, arena_release,
};

@if(unrestricted_pointer_parameters)
var<workgroup> arena: Arena;
@if(unrestricted_pointer_parameters)
var<workgroup> buffer: array<u32, WORKGROUP_SIZE>;
@if(unrestricted_pointer_parameters)
@group(0) @binding(0) var<storage, read_write> output: array<u32>;

@if(unrestricted_pointer_parameters)
@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext) {
    arena_init(&arena, WORKGROUP_SIZE, 0u, ctx);
    let first = arena_acquire(&arena, WORKGROUP_SIZE, ctx);
    if first != ARENA_EXHAUSTED {
        buffer[first + ctx.index] = 10u + ctx.index;
        workgroupBarrier();
        output[ctx.index] = buffer[first + (ctx.index + 1u) % WORKGROUP_SIZE];
        arena_release(&arena, first, ctx);
    }
}
