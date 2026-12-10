// Checks subgroup condition selection and shader compilation, as in
// `src/tests/subgroups_gpu.rs`. The enabled case requires both adapter and
// WGSL compiler support; otherwise it is skipped.

import assert from "node:assert/strict";
import { test } from "node:test";
import { SUBGROUPS_FEATURE } from "../src/index.js";
import { enableSubgroups } from "../src/webgpu-index.js";
import { adapter, compileErrors, gpu, linkShader } from "./support.js";

/** A WESL shader that accesses subgroup context fields only when `subgroups` is enabled. */
const SOURCE = `
  import workgroup::context::WorkgroupContext;
  @group(0) @binding(0) var<storage, read_write> result: array<u32>;
  @compute @workgroup_size(64)
  fn main(ctx: WorkgroupContext) {
      var value = ctx.index;
      @if(subgroups) {
          value += ctx.subgroup_id + ctx.num_subgroups + ctx.subgroup_size;
      }
      result[ctx.index] = value;
  }`;

/**
 * Checks that the device feature replaces the existing condition with
 * `expected`, that linking includes subgroup inputs only when enabled,
 * and that the resulting WGSL compiles on `device`.
 */
async function check(device: GPUDevice, expected: boolean): Promise<void> {
  const conditions = { [SUBGROUPS_FEATURE]: !expected };
  enableSubgroups(conditions, device);
  assert.deepEqual(conditions, { [SUBGROUPS_FEATURE]: expected });

  let wgsl = await linkShader(SOURCE, conditions);
  assert.equal(wgsl.includes("@builtin(subgroup_id)"), expected);
  if (expected) {
    wgsl = `enable subgroups;\n${wgsl}`;
  }
  assert.deepEqual(await compileErrors(device, wgsl), []);
}

test("disabled without the device feature", async () => {
  const device = await (await adapter()).requestDevice();
  await check(device, false);
  device.destroy();
});

test("a device without the feature rejects subgroup code", async () => {
  // Shows that `compileErrors` reports rejected shaders, so the checks above
  // cannot pass without compiling anything.
  const device = await (await adapter()).requestDevice();
  const wgsl = await linkShader(SOURCE, { [SUBGROUPS_FEATURE]: true });
  const errors = await compileErrors(device, `enable subgroups;\n${wgsl}`);
  assert.notDeepEqual(errors, []);
  device.destroy();
});

test("enabled with the device feature", async (t) => {
  const gpuAdapter = await adapter();
  if (!gpuAdapter.features.has("subgroups") || !gpu().wgslLanguageFeatures.has("subgroup_id")) {
    t.skip("the adapter or WGSL compiler does not support subgroups");
    return;
  }
  const device = await gpuAdapter.requestDevice({ requiredFeatures: ["subgroups"] });
  await check(device, true);
  device.destroy();
});
