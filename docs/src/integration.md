# Workgroup size and context

A compute pipeline fixes the number of invocations in each workgroup.
With `workgroup`, you set that number once and the entry point and its
libraries use the same value. You can reuse a linked shader with several
sizes by creating a pipeline for each size.

## One-dimensional workgroups

For a kernel that processes a list, use `WORKGROUP_SIZE` in the entry point's
`@workgroup_size` attribute:

```wesl
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;

@group(0) @binding(0) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext) {
    output[ctx.index] = ctx.index;
}
```

Set `WORKGROUP_SIZE` to 128 when you create the pipeline, bind an output buffer
with at least 128 `u32` elements, and dispatch **one workgroup**. The shader
writes `0` through `127`. `ctx.index` is local to each workgroup and starts
at zero. The [Rust](rust-applications.md) and
[browser](js-ts-applications.md) examples show how to address a larger buffer
with several workgroups.

Use `public import` for overrides you want to expose from the entry-point
module. Functions in library modules can use ordinary imports. The JavaScript
`wesl` linker does not accept `public`; use plain `import` there.

## Two- and three-dimensional workgroups

For a kernel that works on tiles or volumes, use the dimension overrides:

```wesl
public import workgroup::context::{
    WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z
};

@group(0) @binding(0) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
fn main(@builtin(local_invocation_id) position: vec3u) {
    let i = position.x + WORKGROUP_SIZE_X *
        (position.y + WORKGROUP_SIZE_Y * position.z);
    output[i] = i;
}
```

Set X to 16 and Y to 8, leave Z at its default of 1, and dispatch one
workgroup. With an output buffer of at least 128 elements, this also writes
`0` through `127`.

Leave `WORKGROUP_SIZE` unset when you supply dimensions. It automatically
becomes X × Y × Z, so functions that use the total still see 128. Y and Z
default to one; X defaults to zero so that omitting it fails pipeline creation.

The API calls these two configurations *scalar mode* and *dimensional mode*.
A scalar configuration supplies only the total and leaves X at zero. Use
dimensional mode whenever library code needs the individual dimensions,
even for a shape such as `(128, 1, 1)`.

## Pipeline constants on the host

The host must use each override's name in the **linked WGSL**. A linker can
rename imported declarations, including public imports.

In Rust, `WorkgroupConfig` creates the constant names using your linker's
mangler. With the default Rust WESL mangler:

```rust
use wesl::mangler::EscapeMangler;
use workgroup::config::WorkgroupConfig;

let config = WorkgroupConfig::linear(128);
let constants = config.pipeline_constants(&EscapeMangler)?;
let constants: Vec<_> = constants
    .iter()
    .map(|(name, value)| (name.as_str(), *value))
    .collect();
```

Pass `&constants` to `wgpu::PipelineCompilationOptions::constants`, as in the
[complete Rust example](rust-applications.md). For the shaped entry point,
use `WorkgroupConfig::dims(16, 8, 1)` to supply X, Y, and Z.

In TypeScript, `WorkgroupConfig` from the `workgroup` npm package returns an
object for WebGPU's `compute.constants`:

```ts
import { WorkgroupConfig } from "workgroup";

const constants = WorkgroupConfig.linear(128).pipelineConstants();
// { WORKGROUP_SIZE: 128 }
```

Its keys are the names the JavaScript linker emits by default; see the
[override-name notes](js-ts-applications.md#pipeline-constants) for imports
that rename them.

Only supply constants that exist in the linked shader. For example, an unused
scratch buffer and its capacity override can disappear during linking. Never
set the package's internal `valid_*` overrides: doing so bypasses its checks.

## Builtin inputs in library functions

Use `WorkgroupContext` as an entry-point parameter, as in the
[one-dimensional example](#one-dimensional-workgroups) above.
The GPU fills in `ctx.index` from `local_invocation_index`. Pass `ctx`
unchanged to functions that use it:

```wesl
import workgroup::context::WorkgroupContext;

public fn is_first(ctx: WorkgroupContext) -> bool {
    return ctx.index == 0u;
}
```

Each invocation has its own context. When all invocations call a collective
function, each passes the context it received at the entry point. A
*collective* is an operation that the whole workgroup must participate in.
Scratch allocation is one example.

With the `subgroups` feature enabled, the context also contains `subgroup_id`,
`num_subgroups`, and `subgroup_size`. The GPU supplies these values during execution.
See [toolchain support](compatibility.md#subgroups)
for the compiler and device setup.

## Workgroup requirements

If your function only needs one slot per invocation, size its array with the
shared total. This works with either configuration:

```wesl
import workgroup::context::WORKGROUP_SIZE;

var<workgroup> partials: array<f32, WORKGROUP_SIZE>;
```

If an algorithm needs a particular size or shape, call the corresponding
check inside the function. For example, this helper uses a bit mask to wrap
an index, which requires a power-of-two workgroup size:

```wesl
import workgroup::context::{WORKGROUP_SIZE, require_power_of_two_workgroup};

public fn next_index(slot: u32) -> u32 {
    require_power_of_two_workgroup();
    return (slot + 1u) & (WORKGROUP_SIZE - 1u);
}
```

For an index within a 128-invocation workgroup, this returns the next index
and wraps 127 to zero. A pipeline using 96 invocations fails its requirement.

The available checks are:

- `require_workgroup_config()`: the total must be positive.
- `require_dimensional_config()`: X must be positive, requiring dimensional
  configuration. Use this when a function needs the dimension overrides.
- `require_power_of_two_workgroup()`: the total must be positive and a power of two.

The requirements are checked at pipeline creation whenever the shader can
reach the call, including calls inside runtime branches. Checks in unused
functions have no effect. Repeated and nested calls are safe; valid checks have
no observable runtime effect.

A failed check produces a division-by-zero pipeline error. On the host,
`WorkgroupConfig::validate()` reports a zero or overflowing total with a
readable error before pipeline creation. Check a library's other
requirements, such as a power-of-two total, in your application if you want
an earlier error. Device size and storage limits are separate and are
enforced at pipeline creation; see
[workgroup storage](host-api.md#workgroup-storage) for budgeting scratch.
