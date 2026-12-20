# TypeScript helpers

A shader that uses `workgroup` leaves choices such as workgroup size and
scratch capacity to the host application. You supply those values when
creating a compute pipeline, so the entry point and its libraries agree on
the same configuration.

The `workgroup` npm package provides the shader bundles and helpers for that
host code. `WorkgroupConfig` turns your choices into pipeline constants and
calculates their scratch storage cost. If your shader reports allocation
failures, `ExhaustionReports` helps read those reports back to the CPU.

This page walks through those pieces. For a complete browser application,
see [Host Example: TypeScript](js-ts-applications.md). The
[Rust helpers](host-api.md) follow the same workflow.

## Connect the shader package

The WESL linker needs the package's sources to resolve imports such as
`workgroup::context::WorkgroupContext`. Import the corresponding bundle and
pass it in the linker's `libs` option:

```ts
import { link } from "wesl";
import context from "workgroup/context";

// mainSource is your application's WESL shader source string.
const linked = await link({
  weslSrc: { "main.wesl": mainSource },
  rootModuleName: "main",
  libs: [context],
});
```

Use `workgroup/scratch` or `workgroup/arena` when your shader imports those
modules. Each bundle brings along the modules it depends on.

This makes the shader modules available; the next step supplies their
pipeline configuration.

<a id="workgroupconfig"></a>

## Set the workgroup size

Start with a shader whose entry point uses
`@workgroup_size(WORKGROUP_SIZE)`. To run 128 invocations per workgroup:

```ts
import { WorkgroupConfig } from "workgroup";

const config = WorkgroupConfig.linear(128);
const constants = config.pipelineConstants();
// { WORKGROUP_SIZE: 128 }
```

`pipelineConstants()` returns the shader's override values. Pass them as
`compute.constants` when creating the WebGPU pipeline. Here, `module` is
the shader module created from your linked shader:

```ts
const pipeline = await device.createComputePipelineAsync({
  layout: "auto",
  compute: {
    module,
    entryPoint: "main",
    constants,
  },
});
```

The size is fixed for that pipeline; create another pipeline to use a
different size. If your linker renames overrides, see
[matching linked names](#matching-linked-names) below.

### Use dimensions for tiles or volumes

If the entry point uses
`@workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)`,
configure its dimensions instead:

```ts
const config = WorkgroupConfig.dims(16, 8, 1);
const total = config.total(); // 128 invocations
```

This supplies X, Y, and Z and lets the shader derive the total. Use the
configuration that matches the shader's workgroup-size declaration. See
[workgroup size and context](integration.md) for both shader forms.

## Choose scratch capacity

If your shader uses shared scratch memory, you can choose how much each
workgroup gets. Capacity is measured in **four-byte words**. For example,
1,024 words provide 4,096 bytes for ordinary scratch data:

```ts
const config = WorkgroupConfig.linear(128).withScratchWords(1024);
```

Generate pipeline constants from this configuration just as above. The
constants now include `SCRATCH_SIZE`. Use `withAtomicScratchWords` to set
the separate atomic buffer's capacity. Both methods return a new
configuration; they leave the original unchanged.

Without explicit capacities, the shader uses these defaults:

- Ordinary scratch: four words per invocation.
- Atomic scratch: one word per invocation, with a minimum of 32 words.

Only set a capacity for a buffer the linked shader uses. Linking can remove
unused buffers and their overrides, and pipeline creation rejects constants
with no matching override.

Scratch lives in the shader's workgroup memory; it needs no host buffer or
bind-group entry. [Shared scratch memory](scratch-memory.md) explains how to
choose a capacity for your algorithm and the compiler support it requires.

<a id="workgroup-storage"></a>

## Check the storage budget

Scratch data is only part of its storage cost: each buffer also needs
allocator state. `scratchStorageBytes()` includes both, so you can compare
the cost with the device's workgroup storage limit.

For a shader whose only workgroup storage is ordinary scratch:

```ts
const bytes = config.scratchStorageBytes(); // 4,128 for 1,024 words
const fits = bytes <= device.limits.maxComputeWorkgroupStorageSize;
```

Each buffer costs its data array rounded up to 16 bytes, plus 32 bytes of
allocator state. Unset capacities are calculated at the shader defaults.

If the shader also uses atomic scratch, add
`config.atomicScratchStorageBytes()`. Include only buffers retained in the
linked shader, then add any other workgroup variables, rounding each
variable's size up to 16 bytes.

The total must fit the device's limit. A device created with default limits
gets 16,384 bytes (16 KiB) — the WebGPU default
`maxComputeWorkgroupStorageSize` — even when the adapter offers more.
If the adapter offers a higher limit than the device default, request the
limit you need when creating the device. Workgroup dimensions and invocation
count have separate limits to check.

<a id="exhaustion-reports"></a>

## Read allocation failures

When a scratch allocation fails, the shader can report its **shortfall**:
how many additional words the allocation needed. The host can read that
report, discard the failed attempt's output, and decide whether to retry
with more capacity.

`ExhaustionReports` owns a report buffer for the shader and a readback buffer
for the CPU:

```ts
import { ExhaustionReports } from "workgroup/webgpu";

const reports = new ExhaustionReports(device, 1);
```

This creates one report slot. Bind `reports.buffer` at the shader's report
binding and have the shader write to that slot. For each attempt:

1. Call `reports.clear(encoder)` before the compute pass.
2. Dispatch the shader, including its allocation-reporting code.
3. End the pass and call `reports.copyToReadback(encoder)`.
4. Submit with `device.queue.submit([encoder.finish()]);`.
5. Read with `const [missing] = await reports.read();`.

`missing` is the largest shortfall reported to that slot; zero means no
allocation failure was reported. Use separate slots for ordinary and atomic
scratch when both are used. Finish reading before reusing the readback
buffer, and call `reports.destroy()` when you no longer need the reports.

The [allocation failures and retries](exhaustion.md#readback-in-typescript)
chapter shows the shader reporting code, a complete readback example, and
retry handling. Check its linked [compiler requirements](compatibility.md#pointer-parameters)
before using scratch allocation functions.

<a id="subgroups"></a>

## Enable subgroups when needed

Subgroups let smaller groups of invocations cooperate within a workgroup.
If your shader uses them, configure the WESL condition from your device:

```ts
import { enableSubgroups } from "workgroup/webgpu";

const conditions: Record<string, boolean> = {};
enableSubgroups(conditions, device);
```

Pass `conditions` to `link()`. The helper sets the condition named by
`SUBGROUPS_FEATURE` according to whether the device has `"subgroups"`
enabled. Request that feature when creating the device; this helper only
configures linking. See [subgroup setup](compatibility.md#subgroups) for the
full requirements.

## Reference details

### Validation and errors

Sizes and capacities must be integers in the WGSL `u32` range, from 0 to
4,294,967,295. Invalid values throw `WorkgroupConfigError` with kind
`"invalid-value"`.

`pipelineConstants()` calls `validate()`, which rejects a zero invocation
count (`"empty-workgroup"`) or an overflowing total (`"overflow"`).
`total()` also checks for overflow, but can return zero.

These checks do not enforce device limits or a library's requirements, such
as a power-of-two workgroup size. The shader checks library requirements at
pipeline creation; check them in your application if you want an earlier error.

### Matching linked names

By default, `pipelineConstants()` uses the overrides' declared names. The
`wesl` linker can rename an override when an import uses an alias or another
declaration has the same name.

In those cases, pass a naming function to
`pipelineConstants((modulePath, name) => linkedName)`. The
[host example](js-ts-applications.md#pipeline-constants) shows how to match
the names in the linked WGSL.

### Imports and type declarations

The root `workgroup` import exports `WorkgroupConfig`,
`WorkgroupConfigError`, `SUBGROUPS_FEATURE`, and `ARENA_METADATA_BYTES`
(the 32-byte allocator-state cost). It needs no WebGPU types.

`workgroup/webgpu` exports `ExhaustionReports` and `enableSubgroups`. Your
TypeScript project needs WebGPU declarations to use them. See the
[host example's project setup](js-ts-applications.md#project-files) for a
`tsconfig.json` and dependencies.
