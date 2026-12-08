# JS/TS Applications

This example uses the `wesl` npm linker and browser WebGPU to run the same
index kernel as [Rust Applications](rust-applications.md). It sets
`WORKGROUP_SIZE` to 128, writes 1,000 elements, and reads the results back.
The application uses Vite to load WESL source files as strings.

The JS linker currently rejects this package's `public` qualifiers (verified
with `wesl` 0.7.31). The example keeps the intended WESL syntax and will need
that linker support before it can run. Its TypeScript and Vite build can still
be checked independently.

## Set up the application

In a new application directory:

```sh
npm init -y
npm install wesl
npm install --save-dev vite typescript @webgpu/types
```

Copy this repository's `shaders/` directory into
`vendor/workgroup/` in the application, keeping its subdirectories. This is a
local source dependency: `workgroup` is not published as an npm package yet.
When updating it, replace the whole directory so all modules come from the
same revision.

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

Create `tsconfig.json` for type checking:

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

For plain JavaScript, use `main.js`, update the script path in `index.html`,
and remove the `<string>` type argument from `import.meta.glob` below. The
remaining application code is also valid JavaScript.

## Write the kernel

Save this as `shaders/main.wesl` in the application:

```wesl
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;

@group(0) @binding(0) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x * WORKGROUP_SIZE + ctx.index;
    if i < arrayLength(&output) {
        output[i] = i;
    }
}
```

This example uses a one-dimensional dispatch. All invocations receive the same
pipeline configuration; each has its own `ctx.index`. The bounds check skips
writes beyond the buffer's length. If you add collective operations, keep
those calls outside branches that only some invocations take.

## Link, configure, and run

Save this as `main.ts`:

```ts
import { createShaderModule, link } from "wesl";
import mainSource from "./shaders/main.wesl?raw";

// Preserve paths relative to the shader package root, excluding its tests.
const sources = import.meta.glob<string>(
  ["./vendor/workgroup/**/*.wesl", "!./vendor/workgroup/**/*.test.wesl"],
  { query: "?raw", import: "default", eager: true },
);
const workgroup = {
  name: "workgroup",
  edition: "2026_pre",
  modules: Object.fromEntries(
    Object.entries(sources).map(([path, source]) => [
      path.replace("./vendor/workgroup/", "./"),
      source,
    ]),
  ),
};

const WORKGROUP_SIZE = 128;
async function run(elementCount = 1_000) {
  if (!navigator.gpu) throw new Error("WebGPU is unavailable in this browser");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("No WebGPU adapter is available");
  const device = await adapter.requestDevice();

  if (
    WORKGROUP_SIZE > device.limits.maxComputeWorkgroupSizeX ||
    WORKGROUP_SIZE > device.limits.maxComputeInvocationsPerWorkgroup
  ) {
    throw new Error("The device cannot run this workgroup size");
  }

  const linked = await link({
    weslSrc: { "main.wesl": mainSource },
    rootModuleName: "main",
    libs: [workgroup],
    conditions: { subgroups: false, unrestricted_pointer_parameters: false },
  });
  const module = createShaderModule(linked, device);
  const pipeline = await device.createComputePipelineAsync({
    label: "index pipeline",
    layout: "auto",
    compute: {
      module,
      entryPoint: "main",
      constants: { WORKGROUP_SIZE },
    },
  });

  if (elementCount === 0) return;
  const workgroups = Math.ceil(elementCount / WORKGROUP_SIZE);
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

Run `npx tsc` to check the TypeScript, then `npx vite` and open its localhost
URL in a WebGPU-capable browser. WebGPU requires a secure context, such as
localhost or HTTPS. The console should show 1,000 values beginning with
`0, 1, 2, 3, 4, 5, 6, 7`. Eight workgroups launch 1,024 invocations; the final
24 skip their writes.

The package is passed through the linker's `libs` option with its module paths
intact. See the [WESL link API](https://js.wesl-lang.dev/interfaces/LinkParams)
and [bundle format](https://js.wesl-lang.dev/interfaces/WeslBundle) for other
ways to supply sources. WESL also supports
[bundler integration](https://wesl-lang.dev/docs/Getting-Started-JavaScript)
if you prefer to move linking into the build.

## Override names and pipeline configuration

The default JS linker keeps `WORKGROUP_SIZE` in this example. A different
mangler or name collision can change emitted identifiers; inspect `linked.dest`
when integrating a different toolchain. WGSL generated by Rust's
`EscapeMangler` uses different names, even if loaded from JavaScript.

Supply overrides through the WebGPU pipeline's
[`compute.constants`](https://developer.mozilla.org/en-US/docs/Web/API/GPUDevice/createComputePipeline)
property. The WESL linker's own `constants` option injects shader `const` values
through a virtual library; it does not set this package's pipeline overrides.
Create a new pipeline to change the size, and use the same size to compute the
dispatch count.

For a dimensional entry point, expose `WORKGROUP_SIZE_X`, `WORKGROUP_SIZE_Y`,
and `WORKGROUP_SIZE_Z`, then use:

```ts
const constants = { WORKGROUP_SIZE_X: 16, WORKGROUP_SIZE_Y: 8 };
```

Z defaults to one. Leave `WORKGROUP_SIZE` unset so it derives to 128, and adjust
the entry point's indexing and dispatch for the shape you chose.

## Shared scratch and exhaustion reports

When a kernel reaches shared scratch, it can expose `SCRATCH_SIZE` and
`ATOMIC_SCRATCH_SIZE` and set those pipeline constants too. Capacities are in
4-byte words. Defaults are `4 * WORKGROUP_SIZE` ordinary words and 32 atomic
words; only configure pools retained in the linked shader. The index kernel
above uses neither pool, so it needs no scratch constants.

Check `device.limits.maxComputeWorkgroupStorageSize` against all workgroup
storage. Each used scratch pool needs its array, rounded up to 16 bytes, plus
16 bytes of allocator metadata. Include any other workgroup variables as well.

For the README's exchange kernel, bind an output buffer of at least
`WORKGROUP_SIZE` words and a four-byte storage report buffer, and dispatch one
workgroup. Clear the report with `encoder.clearBuffer(report)` before the pass
(the buffer needs `COPY_DST` usage), then copy it to a `MAP_READ` buffer after
the pass as above (requiring `COPY_SRC` on the report). Read the report as a
`u32`. If nonzero, discard that attempt's output and retry with a larger
`SCRATCH_SIZE` in a new pipeline, resetting any modified application state.

The [integration guide](integration.md#report-exhaustion-and-retry) explains
shortfalls and repeated retries. These examples leave both optional WESL
feature flags disabled; enabling a flag also requires the corresponding WGSL
and device support described in the
[integration guide](integration.md#pass-workgroupcontext-to-library-code).
