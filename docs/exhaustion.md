# Allocation failures and retries

A scratch allocation can fail when there is too little free space. The shader
must skip accesses to that failed region, and the host must discard results
from the failed attempt. The scratch buffers record how much additional capacity was
needed so the host can create a larger pipeline and try again.

## What a failure means

An acquisition returns `ARENA_EXHAUSTED` when its length is zero or the request
does not fit. Never use this value as an offset or pass it to a release
function. Existing allocations remain valid.

For a failed nonzero request, the buffer records the **shortfall**: the
requested length minus the free capacity. A 512-word buffer with 480 words
live has 32 words left. A request for 96 words fails with a shortfall of 64
words.

A pool-end request needs a contiguous run of free blocks. Its shortfall is
the number of blocks missing from the longest free run, in words. Free blocks
separated by live claims, or the 64-block limit, can make a pool request fail
again even after the capacity grows by that amount.

Each buffer keeps the largest shortfall from either end seen during that
workgroup's lifetime.
The record persists after release. A zero-length request returns the failure
sentinel and leaves the record unchanged.

## Results that depend on scratch

A library may return a placeholder after an allocation failure. Before using
such a result as an index, a branch condition, or an input with preconditions,
check the buffer's report. Otherwise, the placeholder could cause a second error
before the host has a chance to retry.

Inside a compute entry point, after calling a function that uses ordinary scratch:

```wesl
// `result` is the function's return value; `output_index` is a valid output index.
let shortfall = scratch_max_missing(ctx);
if shortfall == 0u {
    output[output_index] = result;
}
```

Import `scratch_max_missing` from `workgroup::scratch`. Every invocation must
call it, including invocations with no valid output item. Its result is
workgroup-uniform, so the success branch may contain further collectives.
If an operation uses both buffers, read both `scratch_max_missing(ctx)` and
`atomic_scratch_max_missing(ctx)` before deciding whether to use its results.

## Reports for the host

Give each buffer a separate storage atomic, initialized to zero before the
dispatch. Read the shortfall collectively, then have invocation zero merge it
into the report with `atomicMax`. The
[exchange example](scratch-memory.md#exchanging-values-between-invocations)
shows a complete shader using this pattern without optional language features.

With `unrestricted_pointer_parameters` enabled, the package can perform that
merge for you. Add this binding to your shader:

```wesl
import workgroup::scratch::{
    scratch_report_exhaustion, atomic_scratch_report_exhaustion
};

@group(0) @binding(1)
var<storage, read_write> reports: array<atomic<u32>, 2>;
```

At the end of the entry point, where every invocation participates, call:

```wesl
scratch_report_exhaustion(&reports[0], ctx);
atomic_scratch_report_exhaustion(&reports[1], ctx);
```

Use one call and one slot if only one buffer is used. These helpers need a
compiler with [pointer-parameter support](compatibility.md#pointer-parameters).
Each call uses one workgroup barrier and at most one storage atomic operation.

Several workgroups may share a report slot if they use the same buffer capacity.
The slot then contains the largest shortfall across those workgroups. Keep
slots separate for different buffers or capacities. Reporting does not clear a
slot, publish other storage writes, or signal completion; read the buffer only
after the GPU finishes.

## Readback in Rust

The optional `wgpu` feature provides `ExhaustionReports`, which owns a storage
report buffer and a readback buffer. This fragment fits around the pipeline,
bind groups, and dispatch from the Rust tutorial:

```rust
use workgroup::wgpu::ExhaustionReports;

let reports = ExhaustionReports::new(&device, 2);
// Include reports.buffer().as_entire_binding() at the shader's report binding.

let mut encoder = device.create_command_encoder(&Default::default());
reports.clear(&mut encoder);
{
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &bind_group, &[]);
    pass.dispatch_workgroups(x, y, z);
}
reports.copy_to_readback(&mut encoder);
let submission = queue.submit([encoder.finish()]);
let missing = reports.read(&device, submission)?;
```

The bind group must refer to this `reports.buffer()`. Use the number of slots
expected by the shader: two in the preceding reporting fragment, or one for
the exchange example. Clear before each attempt and copy after its dispatches.
`read` waits for the submission and returns one `u32` per slot.

In WebGPU, use a storage buffer with `COPY_DST` and `COPY_SRC` usages. Clear it
with `encoder.clearBuffer`, copy it to a `MAP_READ | COPY_DST` buffer after the
pass, and map that buffer as in the [browser example](js-ts-applications.md).

## A larger capacity for the next attempt

If every report is zero, no nonzero allocation failed. If any report is
nonzero, discard the attempt's output. Add each shortfall to its buffer's
capacity and check the result against the available workgroup storage.

For the 512-word example above:

```rust
use workgroup::exhaustion::next_capacity;

let words = next_capacity(512, 64, 4096)?;
assert_eq!(words, 576);
```

The third argument is a capacity limit **in words**. Calculate it from the
device's storage budget after accounting for other workgroup variables,
allocator metadata, and alignment. `next_capacity` checks the resulting
capacity against the limit you supply.

Update the configuration, check device limits, and create a new pipeline:

```rust
config = config.with_scratch_words(words);
// Recalculate storage usage, create the pipeline with the new constants,
// restore the attempt's input state, clear reports, and dispatch again.
```

The reported shortfall is a lower bound. A failed attempt may skip later
allocations, so 576 words could reveal another failure. Repeat only while the
new capacity fits your budget; otherwise report failure or use an algorithm
that needs less memory.

Retries require restoring any application state the failed attempt changed.
An exhaustion report does not roll back storage writes. A kernel that updates
its input in place must preserve or recreate the original input before retrying.
