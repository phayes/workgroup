// Runs shaders on a GPU to check that pipeline constants produce the expected
// thread counts and scratch capacities.

import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { WorkgroupConfig } from "../src/index.js";
import { device, dispatch, linkShader } from "./support.js";

let gpuDevice: GPUDevice;
before(async () => {
  gpuDevice = await device();
});
after(() => gpuDevice.destroy());

/**
 * Returns a WESL shader using `workgroupSize` as its `@workgroup_size` arguments.
 * The shader writes six values: X, Y, Z, total threads, scratch capacity, and
 * atomic scratch capacity.
 */
function reportOverrides(workgroupSize: string): string {
  return `
    import workgroup::context::{WORKGROUP_SIZE, WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z};
    import workgroup::scratch::{SCRATCH_SIZE, ATOMIC_SCRATCH_SIZE, scratch, atomic_scratch};

    @group(0) @binding(0) var<storage, read_write> out: array<u32, 6>;

    @compute @workgroup_size(${workgroupSize})
    fn main(@builtin(local_invocation_index) lane: u32) {
        if lane == 0u {
            // Reference both buffers to keep their capacity overrides in the linked shader.
            scratch[0] = 1u;
            atomicStore(&atomic_scratch[0], 1u);
            out = array(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z,
                WORKGROUP_SIZE, SCRATCH_SIZE, ATOMIC_SCRATCH_SIZE);
        }
    }`;
}

/**
 * Runs `config` with the supplied `@workgroup_size` arguments and reads the six values from
 * {@link reportOverrides}.
 */
async function overrides(config: WorkgroupConfig, workgroupSize: string): Promise<number[]> {
  const wgsl = await linkShader(reportOverrides(workgroupSize));
  return [...(await dispatch(gpuDevice, wgsl, config.pipelineConstants(), 6))];
}

const LINEAR = "WORKGROUP_SIZE";
const DIMS = "WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z";

test("linear configuration with default capacities", async () => {
  // Setting WORKGROUP_SIZE leaves the separate WORKGROUP_SIZE_X override at zero.
  assert.deepEqual(await overrides(WorkgroupConfig.linear(128), LINEAR), [0, 1, 1, 128, 512, 128]);
});

test("dimensional configuration derives the total", async () => {
  assert.deepEqual(
    await overrides(WorkgroupConfig.dims(16, 8, 2), DIMS),
    [16, 8, 2, 256, 1024, 256],
  );
});

test("explicit capacities replace the defaults", async () => {
  const linear = WorkgroupConfig.linear(64).withScratchWords(1024).withAtomicScratchWords(16);
  assert.deepEqual(await overrides(linear, LINEAR), [0, 1, 1, 64, 1024, 16]);
  const dims = WorkgroupConfig.dims(16, 8, 1).withScratchWords(100).withAtomicScratchWords(64);
  assert.deepEqual(await overrides(dims, DIMS), [16, 8, 1, 128, 100, 64]);
});

test("pipeline creation rejects a capacity for a buffer the shader does not use", async () => {
  const wgsl = await linkShader(`
    import workgroup::context::WORKGROUP_SIZE;
    @group(0) @binding(0) var<storage, read_write> out: array<u32, 1>;
    @compute @workgroup_size(WORKGROUP_SIZE)
    fn main() { out[0] = WORKGROUP_SIZE; }`);
  assert.doesNotMatch(wgsl, /SCRATCH_SIZE/);
  const config = WorkgroupConfig.linear(32).withScratchWords(64);
  await assert.rejects(dispatch(gpuDevice, wgsl, config.pipelineConstants(), 1), /SCRATCH_SIZE/);
});
