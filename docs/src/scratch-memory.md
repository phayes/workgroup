# Shared scratch memory

When invocations need to exchange values, they can write them into workgroup
memory and read each other's results after a barrier. `workgroup::scratch`
provides buffers that your kernel and its libraries can borrow for this
purpose. Releasing a region lets the next operation reuse the same space.

Each workgroup gets its own buffers. They are declared in the shader and need
no host buffer or bind-group entry.

The scratch functions need a compiler that supports WGSL's
`unrestricted_pointer_parameters` language feature. Current wgpu releases do
not; see [pointer parameters](compatibility.md#pointer-parameters).

## Exchanging values between invocations

This complete shader gives each invocation the next invocation's index,
wrapping the last one back to zero:

```wesl
public import workgroup::context::WORKGROUP_SIZE;
public import workgroup::scratch::SCRATCH_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::arena::allocation_ok;
import workgroup::scratch::{
    scratch, scratch_acquire, scratch_release, scratch_max_missing
};

@group(0) @binding(0) var<storage, read_write> output: array<u32>;
@group(0) @binding(1) var<storage, read_write> missing: atomic<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext) {
    let region = scratch_acquire(WORKGROUP_SIZE, ctx);
    if allocation_ok(region) {
        scratch[region.first + ctx.index] = ctx.index;
        workgroupBarrier();
        let neighbor = (ctx.index + 1u) % WORKGROUP_SIZE;
        output[ctx.index] = scratch[region.first + neighbor];
        scratch_release(region, ctx);
    }

    let shortfall = scratch_max_missing(ctx);
    if ctx.index == 0u {
        atomicMax(&missing, shortfall);
    }
}
```

Set `WORKGROUP_SIZE` to 128 and dispatch **one workgroup**. Bind at least 128
`u32` output elements and a separate, zero-initialized four-byte report buffer.
The default scratch capacity is sufficient. After completion, a zero report
means the output is `1, 2, …, 127, 0`.

`scratch_acquire` reserves one region for the whole workgroup and returns the
same `Allocation` to every invocation: `region.first` is the offset of the
region's first word and `region.length` is the number of words reserved. Each
invocation writes its own word. The barrier
ensures all those writes finish before any invocation reads its neighbor's
word. `scratch_release` waits for the accesses to finish and makes the region
available again.

If the region does not fit, every invocation receives a failed allocation,
`allocation_ok(region)` is false, and they all skip the exchange. The final report tells the host to discard the output.
[Allocation failures and retries](exhaustion.md) explains that path in detail.

## Ordinary and atomic words

The ordinary buffer, `scratch`, stores `u32` values. Its capacity,
`SCRATCH_SIZE`, defaults to `4 * WORKGROUP_SIZE`. Store an `f32` by bitcasting
it to `u32` on write and back to `f32` on read:

```wesl
// Inside a successfully acquired region:
scratch[region.first + ctx.index] = bitcast<u32>(value);
workgroupBarrier();
let neighbor_value = bitcast<f32>(scratch[region.first + neighbor]);
```

This fragment assumes `value: f32` and a valid `neighbor` index. Store vector
components in consecutive words. Initialize every word your operation will
read, even if an earlier operation used the same region.

For shared counters, use `atomic_scratch`, an array of `atomic<u32>`. It has
its own allocator and an independent `ATOMIC_SCRATCH_SIZE` capacity, defaulting
to one word per invocation and at least 32 words. Its functions are
`atomic_scratch_acquire` and `atomic_scratch_release`; access its elements
with WGSL atomic operations. An atomic operation protects one access. Use
barriers where the algorithm requires synchronization between phases.

Both capacities are in **four-byte words**. For 128 invocations, the defaults
are 512 ordinary words and 128 atomic words.

## Capacity for several operations

Size a buffer for the largest amount of memory that is live at once. Suppose
one function needs 128 words and the next needs 256. If the first releases its
region before the second starts, 256 words suffice.

If the first keeps its 128-word region while calling the second, both regions
are live and the buffer needs 384 words. The second function's allocation
begins after the first; it must always add its allocation's `first` offset
when indexing scratch.

Release regions in the reverse order you acquired them. For allocations A,
then B, release B, then A. A helper can borrow an existing region by offset,
but it must finish using it before its owner releases it.

## Regions that outlive one operation

`scratch_acquire` and `atomic_scratch_acquire` take space from the **stack
end** of a buffer, which grows up from word zero. Stack regions must be
released in reverse order, so they suit temporary work inside one operation.

When a region must stay live while other regions come and go, for example a
collection kept across several algorithm steps, take it from the **pool end**.
`scratch_pool_acquire` and `atomic_scratch_pool_acquire` claim space
that grows down from the buffer's last word, and the same `scratch_release`
and `atomic_scratch_release` used for stack regions can release it in any
order. Pass the release the allocation that acquire returned. It returns
`false`, and releases nothing, if it detects an allocation it cannot release,
such as a failed one or one that was already released. A pool
allocation's `length` can be larger than the length you asked for, because
requests round up to whole blocks; you may use all of it.

![Stack and pool growing toward each other in a shared buffer](assets/workgroup-arena.svg)

The two ends dynamically share each buffer's free space. The pool hands out
whole blocks of `SCRATCH_POOL_BLOCK_WORDS` or
`ATOMIC_SCRATCH_POOL_BLOCK_WORDS` words, and holds at most 64 blocks. The
default block size is the buffer's capacity divided by 64, rounded up, so the
pool can reach nearly all of the buffer. Only whole blocks fit, so leftover
words at the start of the buffer remain available to the stack end alone. A
request smaller than a block still uses a whole block, so count pool requests
in whole blocks when sizing a buffer.
Set a block size of `0` to disable the pool end.

To change capacity, expose the override from the entry-point module and set
it when creating the pipeline. In Rust, for a shader using ordinary scratch:

```rust
use workgroup::config::WorkgroupConfig;

let config = WorkgroupConfig::linear(128).with_scratch_words(1024);
```

This provides 4,096 bytes of ordinary scratch. Use
`with_atomic_scratch_words` for the atomic buffer. Only set capacities for
buffers the linked shader actually uses; unused overrides may be removed.

## Participation and barriers

All invocations must acquire and release in the same order, with the same
lengths or allocations. Each passes its own, unchanged entry-point `ctx`. These
calls contain barriers, so they must be in workgroup-uniform control flow:
every invocation in a workgroup must take the same path through them.

Allocation results are workgroup-uniform. That is why the example can put
both its exchange and release inside `if allocation_ok(region)`.
A condition such as `ctx.index < item_count` can differ between invocations;
keep collective calls outside such a branch.

When a value in workgroup memory controls a branch or loop containing
collectives, read it with `workgroupUniformLoad` so WGSL's uniformity analysis
can establish that every invocation receives the same value. Allocations
and `*_max_missing` results are already workgroup-uniform.

Initialize acquired memory before reading it. Add a barrier between
writes and reads by different invocations, and between the last reads of one
phase and writes that reuse the same words. Each acquire and release performs
two workgroup barriers. Synchronization between phases within an
allocation remains the caller's responsibility. Release synchronizes
workgroup memory; storage-buffer accesses need their own synchronization.

## Workgroup storage limits

For device-limit accounting, each used buffer costs its array size rounded up
to 16 bytes, plus 32 bytes for allocator state. The default ordinary buffer for
128 invocations therefore costs 2,080 bytes. If both buffers are used, their
default total is 2,624 bytes.

Plan for the device's workgroup-storage limit,
`maxComputeWorkgroupStorageSize`: its WebGPU default is 16,384 bytes
(16 KiB). A device created with default limits gets exactly that, even when
the adapter advertises more — most desktop GPUs allow 64 KiB per workgroup.
Code that must run anywhere should assume 16 KiB and no more.

With the default capacities, count on about 16 bytes per lane for ordinary
scratch plus 32 bytes of allocator state. At 512 lanes that is 8,224 bytes,
and with atomic scratch (about 4 bytes per lane) the total is 10,304
bytes — comfortably within 16 KiB. At 1,024 lanes ordinary scratch alone
costs 16,416 bytes, over the default limit before atomic scratch or any
workgroup variables of your own are added.

If a configuration does not fit, request a larger limit when creating the
device (`requiredLimits` in WebGPU, `required_limits` in wgpu), use a
smaller workgroup, or set smaller capacities with `with_scratch_words` and
`with_atomic_scratch_words`. For the exact cost of a configuration, use the
helpers below instead of estimating by hand.

Add any workgroup variables declared by your application or other libraries,
rounding each variable up to 16 bytes. Unused buffers are removed during
linking. The Rust helpers `scratch_storage_bytes` and
`atomic_scratch_storage_bytes` calculate the scratch portion; see
[workgroup storage](host-api.md#workgroup-storage) for an example. The
TypeScript equivalents are `scratchStorageBytes` and
`atomicScratchStorageBytes`; see
[TypeScript helpers](typescript-helpers.md#workgroup-storage).

A larger capacity requires a new pipeline and must still fit the device's
workgroup-storage limit. If you need the same stack-and-pool allocator for an
array you declare yourself, use [`workgroup::arena`](reference/arena.md).

## Writing library functions

Tell callers which invocations must participate, what workgroup size the
function needs, and how much free space it needs in each scratch buffer.
Include space used by nested calls and any private workgroup variables.
Explain who owns borrowed regions and what the function returns when an
allocation fails.

Put any required [workgroup checks](integration.md#workgroup-requirements)
inside the function, and document them so the host application can validate
the configuration too.

Test repeated calls, calls while a parent allocation is live, and allocation
failure. Check that the function preserves the parent's data and releases its
temporary allocations before returning. A single successful call at offset
zero can miss these bugs.
