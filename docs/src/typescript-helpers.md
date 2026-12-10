# TypeScript helpers

The `workgroup` npm package contains the shader bundles and helpers that
configure pipelines, budget workgroup storage, and read allocation reports. They
match the [Rust helpers](host-api.md). For a complete application, start with
[Host Example: JavaScript](js-ts-applications.md).

| Import | Contents |
| --- | --- |
| `workgroup` | `WorkgroupConfig`, `WorkgroupConfigError`, `SUBGROUPS_FEATURE`, `ARENA_METADATA_BYTES` |
| `workgroup/webgpu` | `ExhaustionReports`, `enableSubgroups` |
| `workgroup/context`, `workgroup/scratch`, `workgroup/arena` | Shader bundles for the linker's `libs` option |

The root import needs no WebGPU types. In TypeScript, `workgroup/webgpu`
needs WebGPU declarations: the `DOM` lib of TypeScript 7 includes them. With
older versions, install `@webgpu/types` and add it to `types` alongside the
`DOM` lib.

## WorkgroupConfig

`WorkgroupConfig` holds the workgroup size and optional scratch capacities for
a pipeline. For a shader with a 16 by 8 workgroup that uses ordinary scratch:

```ts
import { WorkgroupConfig } from "workgroup";

const config = WorkgroupConfig.dims(16, 8, 1).withScratchWords(1024);
const constants = config.pipelineConstants();
// Pass `constants` as the pipeline's `compute.constants`.
```

`linear(total)` supplies `WORKGROUP_SIZE` directly. `dims(x, y, z)` supplies
the dimensions and lets the shader derive the total. `total()` calculates the
number of invocations, checking for overflow. Configurations are immutable:
`withScratchWords` and `withAtomicScratchWords` return a new configuration.

Every size must be an integer from 0 to 4,294,967,295, the range of a WGSL
`u32`. Problems throw a `WorkgroupConfigError` whose `kind` is
`"invalid-value"`, `"overflow"`, or `"empty-workgroup"`.

`validate()` rejects a zero total or overflow. A library's other requirements,
such as a power-of-two total, are checked by the shader at pipeline creation.

Capacities are in four-byte words. Unset capacities keep the shader defaults:
four ordinary words per invocation, and one atomic word per invocation with a
minimum of 32.

`pipelineConstants(name?)` validates the size and returns an object of
override values. It includes scratch capacities only when you set them, so
configure only buffers retained in the linked shader. Pipeline creation
rejects unknown override names.

Keys default to the overrides' declared names, which the `wesl` linker keeps
unless the shader imports an override under another name or another
declaration has the same name. In those cases, pass a function
`(modulePath, name) => linkedName`; see
[pipeline constants](js-ts-applications.md#pipeline-constants).

## Workgroup storage

`scratchStorageBytes()` and `atomicScratchStorageBytes()` return what each
scratch buffer costs against the device's `maxComputeWorkgroupStorageSize`:
its array rounded up to 16 bytes, plus 32 bytes (`ARENA_METADATA_BYTES`) of
allocator state. Unset capacities are counted at the shader defaults.

For a kernel whose only workgroup storage is ordinary scratch:

```ts
const fits = config.scratchStorageBytes() <= device.limits.maxComputeWorkgroupStorageSize;
```

Count only the buffers the linked shader uses, and add the shader's other
workgroup variables, each rounded up to 16 bytes.

## Exhaustion reports

`ExhaustionReports` from `workgroup/webgpu` owns storage and readback buffers
for one or more shortfall slots. Bind `buffer` in the bind group, call
`clear(encoder)` before the dispatch and `copyToReadback(encoder)` after it,
submit, then await `read()`. Call `destroy()` when you no longer need the
buffers. The [retry chapter](exhaustion.md#readback-in-typescript) shows the
sequence.

## Subgroups

`SUBGROUPS_FEATURE` is the name of the WESL condition for the optional
subgroup API. `enableSubgroups(conditions, device)` sets it in the
`conditions` you pass to `link()`, according to whether the device was created
with the `"subgroups"` feature. See
[toolchain support](compatibility.md#subgroups) before enabling it.
