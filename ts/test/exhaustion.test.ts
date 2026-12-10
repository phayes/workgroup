// Checks GPU report readback, clearing between attempts, and retrying failed
// allocations with more scratch memory. The retry case also appears in
// `src/tests/exhaustion_gpu.rs`.

import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { WorkgroupConfig } from "../src/index.js";
import { ExhaustionReports } from "../src/webgpu-index.js";
import { device, gpu, linkShader, repoFile } from "./support.js";

let gpuDevice: GPUDevice;
before(async () => {
  gpuDevice = await device();
});
after(() => gpuDevice.destroy());

/**
 * Runs the `main` entry point of `wgsl` with the supplied pipeline `constants`
 * and workgroup count. Binds `reports` at group 0, binding 0, clears the slots
 * before dispatch, and returns the reported values after GPU execution.
 */
async function attempt(
  reports: ExhaustionReports,
  wgsl: string,
  constants: Record<string, number>,
  workgroups: number,
): Promise<number[]> {
  const module = gpuDevice.createShaderModule({ code: wgsl });
  const pipeline = await gpuDevice.createComputePipelineAsync({
    layout: "auto",
    compute: { module, entryPoint: "main", constants },
  });
  const bindGroup = gpuDevice.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: reports.buffer } }],
  });

  const encoder = gpuDevice.createCommandEncoder();
  reports.clear(encoder);
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(workgroups);
  pass.end();
  reports.copyToReadback(encoder);
  gpuDevice.queue.submit([encoder.finish()]);
  return [...(await reports.read())];
}

test("reads the largest value in each slot and clears between attempts", async () => {
  // With WRITE enabled, four workgroups report maxima of 8, 3, and 103.
  const wgsl = `
    override WRITE: u32 = 1u;
    @group(0) @binding(0) var<storage, read_write> reports: array<atomic<u32>, 3>;
    @compute @workgroup_size(1)
    fn main(@builtin(workgroup_id) group: vec3u) {
        if WRITE == 1u {
            atomicMax(&reports[0], 5u + group.x);
            atomicMax(&reports[1], group.x);
            atomicMax(&reports[2], 100u + group.x);
        }
    }`;
  const reports = new ExhaustionReports(gpuDevice, 3);
  assert.equal(reports.slots, 3);
  assert.deepEqual(await attempt(reports, wgsl, {}, 4), [8, 3, 103]);
  // With writes disabled, zeroes confirm that the previous reports were cleared.
  assert.deepEqual(await attempt(reports, wgsl, { WRITE: 0 }, 4), [0, 0, 0]);
  reports.destroy();
});

test("the slot count must be a positive integer", () => {
  for (const slots of [0, -1, 1.5, Number.NaN]) {
    assert.throws(() => new ExhaustionReports(gpuDevice, slots), RangeError);
  }
});

test("reports the largest shortfall and a retry succeeds", async (t) => {
  if (!gpu().wgslLanguageFeatures.has("unrestricted_pointer_parameters")) {
    t.skip("needs the WGSL language feature unrestricted_pointer_parameters");
    return;
  }
  const wgsl = await linkShader(await repoFile("src/tests/exhaustion_report.wesl"));
  const reports = new ExhaustionReports(gpuDevice, 2);
  const size = 8;
  const workgroups = 4;

  // Scratch requests of 8, 10, 12, and 14 words exceed the 7-word capacity
  // by at most 7. Atomic requests of 3, 4, 5, and 6 words exceed their
  // 3-word capacity by at most 3. A successful request must not clear
  // another workgroup's failure report.
  const first = WorkgroupConfig.linear(size).withScratchWords(7).withAtomicScratchWords(3);
  const [scratchMissing = 0, atomicMissing = 0] = await attempt(
    reports,
    wgsl,
    first.pipelineConstants(),
    workgroups,
  );
  assert.deepEqual([scratchMissing, atomicMissing], [7, 3]);

  // Adding each shortfall gives capacities of 14 and 6 words, enough for
  // every request. After clearing and retrying, neither slot reports a failure.
  const retry = WorkgroupConfig.linear(size)
    .withScratchWords(7 + scratchMissing)
    .withAtomicScratchWords(3 + atomicMissing);
  assert.deepEqual(await attempt(reports, wgsl, retry.pipelineConstants(), workgroups), [0, 0]);
  reports.destroy();
});
