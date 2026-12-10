# Host Example: JavaScript

This chapter shows the browser equivalent of the [Rust example](rust-applications.md):
a shader writes `0` through `999`, and the application reads and checks the
values. The `workgroup` npm package provides the shader modules as bundles for
the `wesl` linker, plus the [TypeScript helpers](typescript-helpers.md). Vite
loads the application's own shader as a string.

## Project files

In a new application directory, install the dependencies:

```sh
npm init -y
npm install workgroup wesl
npm install --save-dev vite typescript @webgpu/types
```

The book's examples are tested with `wesl` 0.7.31. That version does not
accept the `public` and `private` keywords in your own shaders, so use plain
`import` there. The modules in the `workgroup` package already omit them.

Create `index.html`:

```html
<!doctype html>
<html lang="en">
  <meta charset="utf-8">
  <title>Workgroup example</title>
  <body>
    <p>Open the browser console to see the compute results.</p>
    <script type="module" src="/main.ts"></script>
  </body>
</html>
```

Create `tsconfig.json`:

```json
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "ESNext",
    "moduleResolution": "Bundler",
    "lib": ["ES2022", "DOM"],
    "types": ["vite/client", "@webgpu/types"],
    "strict": true,
    "skipLibCheck": true,
    "noEmit": true
  },
  "include": ["main.ts"]
}
```

`@webgpu/types` declares the `GPUBufferUsage` and `GPUMapMode` flags that the
application uses. Recent TypeScript `DOM` libraries declare the other WebGPU
types too; `skipLibCheck` hides the resulting duplicate declarations.

For plain JavaScript, name the application file `main.js`, update the HTML
script path, and leave out the type annotations. The rest of the application
code is also JavaScript.

## The shader

Save this as `shaders/main.wesl`:

```wesl
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

@group(0) @binding(0) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x * WORKGROUP_SIZE + ctx.index;
    if i < arrayLength(&output) {
        output[i] = i;
    }
}
```

The host will set `WORKGROUP_SIZE` to 128. Each workgroup writes one block of
128 elements; `ctx.index` selects the element inside that block. The last
workgroup reaches past the 1,000-element buffer, so the shader checks the
index before writing. No scratch buffers or optional shader features are used.

## The application

Save this as `main.ts`. The `workgroup/context` import is the shader bundle
for `workgroup::context`; pass it to the linker's `libs` option. Bundles
for other modules, such as `workgroup/scratch`, bring along the modules they
import.

After linking, the program creates a pipeline with the constants from
`WorkgroupConfig`, binds an output buffer, dispatches eight workgroups, and
copies the results to a mappable buffer.

```ts
import { createShaderModule, link } from "wesl";
import { WorkgroupConfig } from "workgroup";
import context from "workgroup/context";
import mainSource from "./shaders/main.wesl?raw";

const config = WorkgroupConfig.linear(128);

async function run(elementCount = 1_000) {
  if (!navigator.gpu) throw new Error("WebGPU is unavailable in this browser");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("No WebGPU adapter is available");
  const device = await adapter.requestDevice();

  const workgroupSize = config.total();
  if (
    workgroupSize > device.limits.maxComputeWorkgroupSizeX ||
    workgroupSize > device.limits.maxComputeInvocationsPerWorkgroup
  ) {
    throw new Error("The device cannot run this workgroup size");
  }

  const linked = await link({
    weslSrc: { "main.wesl": mainSource },
    rootModuleName: "main",
    libs: [context],
    conditions: { subgroups: false },
  });
  const module = createShaderModule(linked, device);
  const pipeline = await device.createComputePipelineAsync({
    label: "index pipeline",
    layout: "auto",
    compute: {
      module,
      entryPoint: "main",
      constants: config.pipelineConstants(),
    },
  });

  if (elementCount === 0) return;
  const workgroups = Math.ceil(elementCount / workgroupSize);
  const bytes = elementCount * Uint32Array.BYTES_PER_ELEMENT;
  if (
    workgroups > device.limits.maxComputeWorkgroupsPerDimension ||
    bytes > device.limits.maxBufferSize ||
    bytes > device.limits.maxStorageBufferBindingSize
  ) {
    throw new Error("Workload exceeds device limits; split it into batches");
  }

  const output = device.createBuffer({
    label: "output",
    size: bytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    label: "readback",
    size: bytes,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: output } }],
  });

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(workgroups);
  pass.end();
  encoder.copyBufferToBuffer(output, 0, readback, 0, bytes);
  device.queue.submit([encoder.finish()]);

  // Mapping waits for the submitted copy. Copy the data before unmapping.
  await readback.mapAsync(GPUMapMode.READ);
  const values = new Uint32Array(readback.getMappedRange().slice(0));
  readback.unmap();
  output.destroy();
  readback.destroy();

  if (!values.every((value, i) => value === i)) {
    throw new Error("Unexpected compute result");
  }
  console.log(`${values.length} values; first eight:`, values.slice(0, 8));
}

run().catch(console.error);
```

Run `npx tsc` to check the TypeScript, then `npx vite` to serve the application.
WebGPU needs a secure context such as localhost or HTTPS and a browser with
WebGPU support.

A successful run logs 1,000 values beginning with `0, 1, 2, 3, 4, 5, 6, 7`.
The code checks every returned value. Mapping the readback buffer waits for
the submitted copy; copying the mapped data before unmapping preserves it for
JavaScript to use.

## Pipeline constants

`config.pipelineConstants()` returns an object for the pipeline's
`compute.constants` property. The WESL linker's separate `constants` option
does something else: it supplies shader `const` values through a virtual
library.

The keys are the overrides' declared names, such as `WORKGROUP_SIZE`, which is
what the linker emits by default. If your shader imports an override under
another name (`WORKGROUP_SIZE as SIZE`), or another declaration has the same
name, the linker renames it, for example to `WORKGROUP_SIZE0`. In those cases,
inspect `linked.dest` and pass a function that returns the linked names:

```ts
const constants = config.pipelineConstants((modulePath, name) =>
  name === "WORKGROUP_SIZE" ? "SIZE" : name,
);
```

WGSL produced by Rust's `EscapeMangler` uses different names even when loaded
from JavaScript.

Create another pipeline to change the size, and use the same size when
calculating dispatch counts. For an entry point with dimension overrides:

```ts
const config = WorkgroupConfig.dims(16, 8, 1);
// { WORKGROUP_SIZE_X: 16, WORKGROUP_SIZE_Y: 8, WORKGROUP_SIZE_Z: 1 }
```

The shader derives the total, 128, from the dimensions. The shader's
attribute, indexing, and dispatch must match that shape; see
[workgroup size and context](integration.md).

## A shader that uses scratch

A scratch-using entry point can set `SCRATCH_SIZE` or `ATOMIC_SCRATCH_SIZE`
with `withScratchWords` and `withAtomicScratchWords`. Configure only buffers
that survive linking. The index shader above uses neither buffer.

Check all workgroup storage against
`device.limits.maxComputeWorkgroupStorageSize`. `config.scratchStorageBytes()`
and `config.atomicScratchStorageBytes()` give each used buffer's cost; add the
shader's other workgroup variables, each rounded up to 16 bytes.
[Shared scratch memory](scratch-memory.md) explains capacity and provides a
complete exchange shader.

That exchange needs a report buffer and exactly one workgroup.
`ExhaustionReports` from `workgroup/webgpu` creates the report and readback
buffers; see [readback in TypeScript](exhaustion.md#readback-in-typescript).
A nonzero report means the attempt's output must be discarded. See
[allocation failures and retries](exhaustion.md) before implementing a retry.

## Other integration options

The [WESL link API](https://js.wesl-lang.dev/interfaces/LinkParams) and
[bundle format](https://js.wesl-lang.dev/interfaces/WeslBundle) describe source
loading. [Bundler integration](https://wesl-lang.dev/docs/Getting-Started-JavaScript)
can move linking into the build.

The optional `subgroups` flag is disabled here. `enableSubgroups` from
`workgroup/webgpu` sets it from the device's features. Enabling subgroups, or
using the scratch and arena functions, also requires the compiler and device
support described in [toolchain support](compatibility.md).
