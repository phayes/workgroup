/**
 * Read reports of failed GPU memory allocations and select subgroup shader code
 * for a WebGPU device. Import these helpers from `workgroup/webgpu`.
 *
 * Your TypeScript project must provide WebGPU type declarations: the `DOM` lib
 * of TypeScript 7 includes them. With older versions, add `@webgpu/types`
 * alongside the `DOM` lib.
 *
 * @module
 */

import { SUBGROUPS_FEATURE } from "./index.js";

// Numeric WebGPU flags avoid requiring global GPUBufferUsage and GPUMapMode objects.
const MAP_READ = 0x0001;
const COPY_SRC = 0x0004;
const COPY_DST = 0x0008;
const STORAGE = 0x0080;
const MAP_MODE_READ = 0x0001;

/**
 * Collects the extra capacity needed by failed GPU memory allocations.
 *
 * Each slot represents a scratch buffer or custom arena (memory managed by an
 * allocator). Bind {@link ExhaustionReports.buffer} as
 * `var<storage, read_write> reports: array<atomic<u32>, N>`, where `N` is the
 * slot count. Workgroups may share a slot only when their buffers have the
 * same capacity and use the same units.
 *
 * For each attempt, use one command encoder to:
 *
 * 1. Call {@link ExhaustionReports.clear} before the compute pass.
 * 2. Run the pass, with every workgroup reporting even after an allocation fails.
 * 3. Call {@link ExhaustionReports.copyToReadback} after the pass ends.
 * 4. Submit the commands, then await {@link ExhaustionReports.read}.
 *
 * Finish reading before submitting another copy to the same report object's
 * readback buffer. Do not call `read()` concurrently. Call
 * {@link ExhaustionReports.destroy} when the reports are no longer needed.
 *
 * Each returned value is the largest reported shortfall for that slot, in
 * four-byte words for scratch buffers or elements for custom arenas. Zero means
 * no failed allocation was reported; it does not account for skipped allocations.
 *
 * Discard output that depends on failed allocations. To retry, add at least the
 * reported shortfall to each affected capacity, within device limits. For example,
 * 7 words of capacity and a shortfall of 3 suggest a capacity of at least 10.
 * Further retries may be needed if failures prevented later allocations. More
 * capacity may not resolve fragmented free space or a pool's block-count limit.
 *
 * The shader's `*_report_exhaustion` helpers require the WGSL language feature
 * `unrestricted_pointer_parameters`. In a browser, check
 * `navigator.gpu.wgslLanguageFeatures` before using them.
 *
 * @example
 * ```ts
 * const reports = new ExhaustionReports(device, 2);
 * const encoder = device.createCommandEncoder();
 * reports.clear(encoder);
 * // Encode your compute pass here, binding reports.buffer for shader reports.
 * reports.copyToReadback(encoder);
 * device.queue.submit([encoder.finish()]);
 * const [scratchMissing, atomicMissing] = await reports.read();
 * reports.destroy();
 * ```
 */
export class ExhaustionReports {
  /**
   * The GPU storage buffer to bind to the shader declaration described on {@link
   * ExhaustionReports}.
   */
  readonly buffer: GPUBuffer;
  /** The number of report values, one per shader slot. */
  readonly slots: number;
  readonly #readback: GPUBuffer;

  /**
   * Creates `slots` report entries on `device` and a buffer for reading them.
   * Throws `RangeError` unless `slots` is a positive integer. The buffers each
   * require `slots * 4` bytes and must fit the device's buffer limits.
   */
  constructor(device: GPUDevice, slots: number) {
    if (!Number.isInteger(slots) || slots < 1) {
      throw new RangeError(`exhaustion reports need a positive integer slot count, got ${slots}`);
    }
    const size = slots * 4;
    this.slots = slots;
    this.buffer = device.createBuffer({
      label: "workgroup exhaustion reports",
      size,
      usage: STORAGE | COPY_DST | COPY_SRC,
    });
    this.#readback = device.createBuffer({
      label: "workgroup exhaustion readback",
      size,
      usage: COPY_DST | MAP_READ,
    });
  }

  /** Records a command to reset every report slot to zero. */
  clear(encoder: GPUCommandEncoder): void {
    encoder.clearBuffer(this.buffer);
  }

  /** Records a copy of all report slots to the buffer used by {@link ExhaustionReports.read}. */
  copyToReadback(encoder: GPUCommandEncoder): void {
    encoder.copyBufferToBuffer(this.buffer, 0, this.#readback, 0, this.slots * 4);
  }

  /**
   * Waits for the submitted copy and returns an independent array of report
   * values in shader slot order. See {@link ExhaustionReports} for the required
   * command sequence and the meaning of each value.
   *
   * Rejects if WebGPU cannot map the readback buffer, including when another
   * read is pending.
   */
  async read(): Promise<Uint32Array> {
    // Only unmap after this call has successfully acquired the mapping.
    await this.#readback.mapAsync(MAP_MODE_READ);
    try {
      // GPU report values are unsigned 32-bit integers stored in little-endian order.
      const view = new DataView(this.#readback.getMappedRange());
      const values = new Uint32Array(this.slots);
      for (let slot = 0; slot < this.slots; slot++) {
        values[slot] = view.getUint32(slot * 4, true);
      }
      return values;
    } finally {
      // Release the mapping even if reading the values fails.
      this.#readback.unmap();
    }
  }

  /** Releases both GPU buffers. Do not use this object after calling this method. */
  destroy(): void {
    this.buffer.destroy();
    this.#readback.destroy();
  }
}

/**
 * Sets `conditions.subgroups` to whether `device` has the `"subgroups"` feature,
 * replacing any previous value. Pass `conditions` to the WESL linker's `link()`.
 * Subgroups let smaller groups of threads cooperate within a workgroup.
 *
 * Request `"subgroups"` when creating the device to enable this condition;
 * adapter support alone is insufficient. This helper does not request features
 * or modify the shader text.
 *
 * When enabled, the linked WGSL also needs `enable subgroups;`. In a browser,
 * check that `navigator.gpu.wgslLanguageFeatures` includes `"subgroup_id"`.
 */
export function enableSubgroups(conditions: Record<string, boolean>, device: GPUDevice): void {
  conditions[SUBGROUPS_FEATURE] = device.features.has("subgroups");
}
