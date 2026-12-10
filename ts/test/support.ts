// Shared helpers for linking staged npm shaders and running GPU tests with
// Dawn, the WebGPU implementation provided by the `webgpu` package.

import { readFile } from "node:fs/promises";
import { link, type WeslBundle } from "wesl";
import { create, globals } from "webgpu";

/** Repository root resolved from the compiled file in `ts/dist-test/test/`. */
const ROOT = new URL("../../../", import.meta.url);

/** Package directory created by `rust-script scripts/publish.rs --stage-only`. */
const STAGE = new URL("target/npm-package/stage/", ROOT);

/** Numeric flags for buffer usage and CPU read access in the GPU tests. */
export const usage = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  STORAGE: 0x0080,
  MAP_MODE_READ: 0x0001,
} as const;

/**
 * Loads the staged context, scratch, and arena bundles. On failure, reports the command to
 * rebuild them.
 */
async function shaderBundles(): Promise<WeslBundle[]> {
  try {
    return await Promise.all(
      ["context", "scratch", "arena"].map(async (module) => {
        const url = new URL(`dist/${module}/weslBundle.js`, STAGE);
        return ((await import(url.href)) as { default: WeslBundle }).default;
      }),
    );
  } catch (error) {
    throw new Error(
      "the staged shader bundles are missing; run `rust-script scripts/publish.rs --stage-only` " +
        "from the repository root",
      { cause: error },
    );
  }
}

/**
 * Links WESL `source` with the staged `workgroup` library and optional feature conditions;
 * returns WGSL.
 */
export async function linkShader(
  source: string,
  conditions: Record<string, boolean> = {},
): Promise<string> {
  const linked = await link({
    weslSrc: { "main.wesl": source },
    rootModuleName: "main",
    libs: await shaderBundles(),
    conditions,
  });
  return linked.dest;
}

/** Reads a UTF-8 file at a repository-relative `path`. */
export function repoFile(path: string): Promise<string> {
  return readFile(new URL(path, ROOT), "utf8");
}

let instance: GPU | undefined;

/** Returns the shared Dawn GPU instance, installing its WebGPU globals on first use. */
export function gpu(): GPU {
  if (!instance) {
    Object.assign(globalThis, globals);
    instance = create([]);
  }
  return instance;
}

/** Requests an adapter and throws if no GPU adapter is available. */
export async function adapter(): Promise<GPUAdapter> {
  const adapter = await gpu().requestAdapter();
  if (!adapter) {
    throw new Error("this test needs a GPU adapter");
  }
  return adapter;
}

/** Requests a device with all listed `features` enabled. The caller must destroy it after use. */
export async function device(features: GPUFeatureName[] = []): Promise<GPUDevice> {
  return (await adapter()).requestDevice({ requiredFeatures: features });
}

/**
 * Returns compilation and validation errors for WGSL `code`; an empty array means neither
 * reported errors.
 */
export async function compileErrors(device: GPUDevice, code: string): Promise<string[]> {
  device.pushErrorScope("validation");
  const module = device.createShaderModule({ code });
  const info = await module.getCompilationInfo();
  const error = await device.popErrorScope();
  const messages = info.messages.filter((m) => m.type === "error").map((m) => m.message);
  return error ? [...messages, error.message] : messages;
}

/**
 * Dispatches `workgroups` workgroups along X (one by default) using the `main`
 * entry point in WGSL `code` and the supplied pipeline `constants`.
 * The shader must expose a storage buffer at group 0, binding 0 that fits
 * `words` unsigned 32-bit values. Returns a CPU copy of those values.
 */
export async function dispatch(
  device: GPUDevice,
  code: string,
  constants: Record<string, number>,
  words: number,
  workgroups = 1,
): Promise<Uint32Array> {
  const module = device.createShaderModule({ code });
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto",
    compute: { module, entryPoint: "main", constants },
  });
  const size = words * 4;
  const output = device.createBuffer({ size, usage: usage.STORAGE | usage.COPY_SRC });
  const readback = device.createBuffer({ size, usage: usage.MAP_READ | usage.COPY_DST });
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: output } }],
  });

  // Copy the GPU output to a buffer that the CPU can read after the pass.
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(workgroups);
  pass.end();
  encoder.copyBufferToBuffer(output, 0, readback, 0, size);
  device.queue.submit([encoder.finish()]);

  // Keep an independent copy; unmapping makes the mapped bytes inaccessible.
  await readback.mapAsync(usage.MAP_MODE_READ);
  const values = new Uint32Array(readback.getMappedRange().slice(0));
  readback.unmap();
  output.destroy();
  readback.destroy();
  return values;
}
