
`workgroup` is a [WESL](https://wesl-lang.dev) package for compute
shaders that share workgroup configuration and temporary memory across
libraries. It has the following goals:

1. A single place for host applications to declare workgroup geometry (workgroup-size, subgroups etc), where all downstream WESL package can reference the same shared value.

2. Cooperative management of workgroup memory, where all downstream WESL packages can cooperatively aquire and release workgroup memory. This relieves memory pressure for large complex kernels and enables better occupancy. 

## Example

This WESL shader uses the shared `WORKGROUP_SIZE` and each invocation's
`WorkgroupContext` to exchange neighboring values through temporary scratch
memory:

```wesl
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::arena::allocation_ok;
import workgroup::scratch::{scratch, scratch_acquire, scratch_release};

@group(0) @binding(0) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext) {
    // Cooperatively acquire one word per invocation.
    let region = scratch_acquire(WORKGROUP_SIZE, ctx);
    if allocation_ok(region) {
        scratch[region.first + ctx.index] = ctx.index;
        workgroupBarrier();

        let neighbor = (ctx.index + 1u) % WORKGROUP_SIZE;
        output[ctx.index] = scratch[region.first + neighbor];

        // Wait for all reads to finish, then release the allocation.
        scratch_release(region, ctx);
    }
}
```

## Getting started

Read the [workgroup book](https://phayes.github.io/workgroup/) online.

- [Workgroup size and context](https://phayes.github.io/workgroup/integration.html): pipeline constants,
  dimensions, and builtin inputs in library functions.
- [Shared scratch memory](https://phayes.github.io/workgroup/scratch-memory.html): a complete exchange example
  and the rules for capacity, lifetime, and synchronization.
- [Host Example: Rust](https://phayes.github.io/workgroup/rust-applications.html): a complete application example with a rust host.
- [Host Example: TypeScript](https://phayes.github.io/workgroup/js-ts-applications.html): a complete application example with a browser host.

## Host helpers

The Rust crate and the npm package include helpers that build pipeline
constants, budget workgroup storage, and read allocation reports back from the
GPU. See the [Rust helpers](https://phayes.github.io/workgroup/host-api.html)
and the [TypeScript helpers](https://phayes.github.io/workgroup/typescript-helpers.html).

## Shader package

Make this repository's `shaders/` available to your WESL linker as `workgroup`.
The application and all its libraries must resolve it to the same package
instance so they share one configuration and one pair of scratch buffers.

The [module reference](https://phayes.github.io/workgroup/reference/index.html)
covers three modules:

- [`workgroup::context`](https://phayes.github.io/workgroup/reference/context.html):
  workgroup-size overrides, requirement checks, and invocation inputs in
  `WorkgroupContext`.
- [`workgroup::scratch`](https://phayes.github.io/workgroup/reference/scratch.html):
  shared ordinary and atomic scratch buffers.
- [`workgroup::arena`](https://phayes.github.io/workgroup/reference/arena.html):
  stack and pool allocation over workgroup arrays you declare yourself.

## AI Usage Policy
AI use is allowed for the following:

 - Code exploration and understanding
 - Generating tests
 - Creating normal code / function blocks as long as the code is then reviewed by a human. 
