# JavaScript and WebGPU

This chapter shows the browser equivalent of the [Rust example](rust-applications.md):
a shader writes `0` through `999`, and the application reads and checks the
values. Vite loads the WESL files as strings; the `wesl` library links them
before WebGPU creates the pipeline.

**Shader linking is blocked with the tested `wesl` 0.7.31 release.** It rejects
this package's `public` qualifiers. The source below preserves the intended
WESL syntax and needs a compatible linker to run. TypeScript checking and bundling can run independently. Verifying GPU
execution requires a compatible shader linker. Use the Rust tutorial for the book's runnable starting point.

## Project files

In a new application directory, install the dependencies:

```sh
npm init -y
npm install wesl
npm install --save-dev vite typescript @webgpu/types
```

The `wesl` command above installs the registry's default version; the recorded
compatibility result applies specifically to 0.7.31. Check support for the
package's syntax in the version you use.

Copy this repository's `shaders/` directory to `vendor/workgroup/`, preserving
all subdirectories. Keep that directory separate from your application's
`shaders/main.wesl`. When updating the dependency, replace the whole vendor
directory so its modules come from one revision.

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

For plain JavaScript, name the application file `main.js`, update the HTML
script path, and remove the `<string>` type argument from `import.meta.glob`.
The rest of the application code is also JavaScript.

## The shader

Save this as `shaders/main.wesl`:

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

The host will set `WORKGROUP_SIZE` to 128. Each workgroup writes one block of
128 elements; `ctx.index` selects the element inside that block. The last
workgroup reaches past the 1,000-element buffer, so the shader checks the
index before writing. No scratch buffers or optional shader features are used.

## The application

Save this as `main.ts`. The source map keeps each vendor module's path intact
so imports such as `workgroup::context` resolve correctly. The library is
passed to the linker's `libs` option.

After linking, the program creates a pipeline, binds an output buffer,
dispatches eight workgroups, and copies the results to a mappable buffer.
The `link()` call is where the tested linker version fails.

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

Run `npx tsc` to check the TypeScript, then `npx vite` to serve the application.
WebGPU needs a secure context such as localhost or HTTPS and a browser with
WebGPU support.

Once shader linking is supported, a successful run should log 1,000 values
beginning with `0, 1, 2, 3, 4, 5, 6, 7`. The code checks every returned value.
Mapping the readback buffer waits for the submitted copy; copying the mapped
data before unmapping preserves it for JavaScript to use.

## Pipeline constants

Set workgroup size through the WebGPU pipeline's `compute.constants` property.
The WESL linker's separate `constants` option supplies shader `const` values
through a virtual library.

The example uses `WORKGROUP_SIZE` as its constant key, following the default
JS naming behavior. Inspect `linked.dest` for the emitted name when using a
different mangler or when names collide. WGSL produced by Rust's
`EscapeMangler` uses different names even when loaded from JavaScript.

Create another pipeline to change the size, and use the same size when
calculating dispatch counts. For an entry point with dimension overrides:

```ts
const constants = { WORKGROUP_SIZE_X: 16, WORKGROUP_SIZE_Y: 8 };
```

Z defaults to one. Leave `WORKGROUP_SIZE` unset so the total derives to 128.
The shader's attribute, indexing, and dispatch must match that shape; see
[workgroup size and context](integration.md).

## A shader that uses scratch

A scratch-using entry point can expose `SCRATCH_SIZE` or `ATOMIC_SCRATCH_SIZE`
and set those pipeline constants too. Configure only buffers that survive
linking. The index shader above uses neither buffer.

Check all workgroup storage against
`device.limits.maxComputeWorkgroupStorageSize`. Count each used buffer's array,
rounded up to 16 bytes, plus 32 bytes of allocator state. Include the shader's
other workgroup variables as well. [Shared scratch memory](scratch-memory.md)
explains capacity and provides a complete exchange shader.

That exchange needs an additional four-byte storage report buffer and exactly
one workgroup. Give the report buffer `COPY_DST` and `COPY_SRC` usages, clear
it before the pass, and copy it to a readback buffer afterward. Read it as a
`u32`; a nonzero value means the attempt's output must be discarded. See
[allocation failures and retries](exhaustion.md) before implementing a retry.

## Other integration options

The [WESL link API](https://js.wesl-lang.dev/interfaces/LinkParams) and
[bundle format](https://js.wesl-lang.dev/interfaces/WeslBundle) describe source
loading. [Bundler integration](https://wesl-lang.dev/docs/Getting-Started-JavaScript)
can move linking into the build.

Both optional WESL flags are disabled here. Enabling subgroups or pointer APIs
also requires the compiler and device support described in
[toolchain support](compatibility.md).
