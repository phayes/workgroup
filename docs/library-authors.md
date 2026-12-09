# Reusable shader functions

A function that borrows shared scratch can work alongside other libraries
without reserving a permanent array for every operation. Its caller chooses
the buffer capacity, passes the invocation context, and checks for allocation
failure before using the results.

## A function that exchanges neighboring values

Save this as `exchange.wesl` in a shader package named `example`. Because it
calls scratch functions, every shader that links it needs the
[pointer-parameter feature](compatibility.md#pointer-parameters):

```wesl
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::arena::ARENA_EXHAUSTED;
import workgroup::scratch::{scratch, scratch_acquire, scratch_release};

/// Returns the next invocation's value, wrapping at the end of the workgroup.
/// Every invocation must call with its unchanged entry-point context.
/// Needs WORKGROUP_SIZE free ordinary scratch words; uses no atomic scratch.
/// On allocation failure, returns zero and leaves the buffer's shortfall recorded.
/// Check scratch_max_missing before using the result.
public fn next_value(value: u32, ctx: WorkgroupContext) -> u32 {
    let first = scratch_acquire(WORKGROUP_SIZE, ctx);
    if first == ARENA_EXHAUSTED {
        return 0u;
    }

    scratch[first + ctx.index] = value;
    workgroupBarrier();
    let neighbor = (ctx.index + 1u) % WORKGROUP_SIZE;
    let result = scratch[first + neighbor];
    scratch_release(first, ctx);
    return result;
}
```

The function uses the caller's workgroup size. Each invocation supplies one
value; the returned value belongs to its next neighbor. Allocation returns
the same offset to every invocation, so the failure branch is uniform and the
whole workgroup returns together.

The caller might already hold a scratch region. Adding `first` to every
access makes this function work at any allocation offset. It releases only
the region it acquired, leaving the caller's earlier allocation intact.

## Calling the function

With the `example` and `workgroup` packages registered in the linker, this is
a complete entry-point module:

```wesl
public import workgroup::context::WORKGROUP_SIZE;
public import workgroup::scratch::SCRATCH_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import example::exchange::next_value;

@group(0) @binding(0) var<storage, read_write> output: array<u32>;
@group(0) @binding(1) var<storage, read_write> missing: atomic<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext) {
    let result = next_value(ctx.index, ctx);
    let shortfall = scratch_max_missing(ctx);
    if shortfall == 0u {
        output[ctx.index] = result;
    }
    if ctx.index == 0u {
        atomicMax(&missing, shortfall);
    }
}
```

As in the [scratch example](scratch-memory.md), dispatch one workgroup, bind
at least `WORKGROUP_SIZE` output words, and clear the report before dispatch.
With 128 invocations and sufficient capacity, the output is `1, 2, …, 127, 0`.

The application and all libraries must resolve `workgroup` to one package
instance. For a Rust-packaged WESL library, include
`&workgroup::workgroup::PACKAGE` in your `StaticPackage::dependencies`.

## Memory across nested calls

Document how much **free** space your function needs at entry. Include space
used by nested calls while your own allocations remain live. If your function
holds 128 words and calls a helper needing 256, its requirement is 384 free
words. Sequential phases that release their regions can reuse capacity.
Pool-end claims round up to whole blocks, so state those requirements in
blocks or in rounded-up words.

Pass an existing region to a helper by its offset and length.
[`BufferSlice`](reference/arena.md#bufferslice) is a
small descriptor for that purpose; it neither owns memory nor checks bounds.
The owner releases the region after every borrower has finished.

For data that must live across several calls, such as counters or a
collection, take the region from a buffer's pool end with
`scratch_pool_acquire` or `atomic_scratch_pool_acquire`. Pool regions can be
released in any order, so they need not nest inside the stack regions
around them. Alternatively, let the caller own the region and pass it to
those operations. A pointer-based interface may need the optional
[pointer-parameter feature](compatibility.md#pointer-parameters).
The [`arena` module](reference/arena.md) provides the same stack and pool
allocator for arrays the caller declares.

Small private workgroup variables can still belong to your module. Include
their storage cost in your documentation so the application can account for
them alongside the scratch buffers.

## Synchronization inside a function

Every invocation must participate in acquisition, release, and reporting in
the same order. Use identical lengths and offsets, and pass each invocation's
entry-point context unchanged. Release successful stack allocations in
reverse order, and every pool allocation exactly once, including on
early-return paths. A failed allocation needs no release.

Initialize memory before reading it. Put a workgroup barrier between one
invocation's writes and another's reads. If a later phase overwrites the same
region, protect the previous phase's last reads with another barrier.

When a value in workgroup memory controls a branch or loop containing
collectives, read it with `workgroupUniformLoad` so WGSL's uniformity analysis
can establish that every invocation receives the same value. Allocation offsets and `*_max_missing` results are
already workgroup-uniform.

## What callers need to know

A public function's documentation should state its participation rules,
workgroup-size requirements, peak free capacity in each scratch buffer, and any private
workgroup storage. Explain who owns borrowed regions and what the function
returns on exhaustion.

If your algorithm needs dimensions or a power-of-two total, put the relevant
[workgroup check](integration.md#workgroup-requirements) in the function that
needs it. Document the requirement so host applications can validate it too.

Check repeated calls, calls while a parent allocation is live, and allocation
failure. Verify that your function preserves the parent's region and restores
the available capacity when it returns. These cases expose bugs that a single
successful call at offset zero can miss.
