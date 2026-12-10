// Checks configuration totals, storage budgets, override values, and invalid
// JavaScript inputs, alongside the Rust coverage in `src/config.rs`.

import assert from "node:assert/strict";
import { test } from "node:test";
import { WorkgroupConfig, WorkgroupConfigError } from "../src/index.js";

/** Checks that `run` throws a configuration error with the requested `kind`. */
function throwsKind(run: () => unknown, kind: WorkgroupConfigError["kind"]): void {
  assert.throws(run, (error) => error instanceof WorkgroupConfigError && error.kind === kind);
}

test("totals and overflow", () => {
  assert.equal(WorkgroupConfig.linear(256).total(), 256);
  assert.equal(WorkgroupConfig.dims(16, 8, 2).total(), 256);
  throwsKind(() => WorkgroupConfig.dims(65536, 65536, 1).total(), "overflow");
  assert.equal(WorkgroupConfig.dims(65536, 65535, 1).total(), 4294901760);
  // A zero Z dimension does not suppress overflow in the X * Y calculation.
  throwsKind(() => WorkgroupConfig.dims(65536, 65536, 0).total(), "overflow");
});

test("validate rejects empty workgroups", () => {
  throwsKind(() => WorkgroupConfig.linear(0).validate(), "empty-workgroup");
  throwsKind(() => WorkgroupConfig.dims(8, 0, 1).validate(), "empty-workgroup");
  WorkgroupConfig.linear(1).validate();
  throwsKind(() => WorkgroupConfig.dims(65536, 65536, 1).validate(), "overflow");
});

test("scratch defaults and overrides", () => {
  // The default holds four four-byte words per thread, plus 32 bytes of bookkeeping.
  const config = WorkgroupConfig.linear(128);
  assert.equal(config.scratchStorageBytes(), 2080);
  assert.equal(config.atomicScratchStorageBytes(), 544);
  // Small workgroups still receive the default minimum of 32 atomic scratch words.
  assert.equal(WorkgroupConfig.linear(7).atomicScratchStorageBytes(), 32 * 4 + 32);

  const explicit = config.withScratchWords(100).withAtomicScratchWords(7);
  assert.equal(explicit.scratchStorageBytes(), 400 + 32);
  assert.equal(explicit.atomicScratchStorageBytes(), 32 + 32);

  throwsKind(() => WorkgroupConfig.dims(65536, 65536, 1).atomicScratchStorageBytes(), "overflow");
  throwsKind(() => WorkgroupConfig.linear(2 ** 30).scratchStorageBytes(), "overflow");
});

test("explicit capacities skip the total in storage estimates", () => {
  const overflowing = WorkgroupConfig.dims(65536, 65536, 1)
    .withScratchWords(4)
    .withAtomicScratchWords(4);
  assert.equal(overflowing.scratchStorageBytes(), 48);
  assert.equal(overflowing.atomicScratchStorageBytes(), 48);
  const empty = WorkgroupConfig.linear(0).withScratchWords(4);
  assert.equal(empty.scratchStorageBytes(), 48);
});

test("storage counts arrays and metadata", () => {
  // Each three-word buffer needs 12 data bytes, rounded to 16, plus 32 bytes
  // of bookkeeping: 48 bytes in total.
  const odd = WorkgroupConfig.linear(1).withScratchWords(3).withAtomicScratchWords(3);
  assert.equal(odd.scratchStorageBytes(), 48);
  assert.equal(odd.atomicScratchStorageBytes(), 48);
  // A capacity that fits in a u32 word count can exceed a u32 byte count.
  const largest = WorkgroupConfig.linear(1).withScratchWords(0xffff_ffff);
  assert.equal(largest.scratchStorageBytes(), 0x4_0000_0000 + 32);
});

test("constants use declared names by default", () => {
  assert.deepEqual(WorkgroupConfig.linear(128).pipelineConstants(), { WORKGROUP_SIZE: 128 });
  const dims = WorkgroupConfig.dims(16, 8, 1).withScratchWords(1024).withAtomicScratchWords(64);
  assert.deepEqual(Object.entries(dims.pipelineConstants()), [
    ["WORKGROUP_SIZE_X", 16],
    ["WORKGROUP_SIZE_Y", 8],
    ["WORKGROUP_SIZE_Z", 1],
    ["SCRATCH_SIZE", 1024],
    ["ATOMIC_SCRATCH_SIZE", 64],
  ]);
  throwsKind(() => WorkgroupConfig.linear(0).pipelineConstants(), "empty-workgroup");
});

test("constants use the names a namer returns", () => {
  const config = WorkgroupConfig.linear(32).withScratchWords(8);
  const constants = config.pipelineConstants((modulePath, name) => `${modulePath}::${name}`);
  assert.deepEqual(constants, {
    "workgroup::context::WORKGROUP_SIZE": 32,
    "workgroup::scratch::SCRATCH_SIZE": 8,
  });
});

test("sizes must be u32 values", () => {
  for (const value of [-1, 1.5, Number.NaN, Infinity, 2 ** 32]) {
    throwsKind(() => WorkgroupConfig.linear(value), "invalid-value");
    throwsKind(() => WorkgroupConfig.dims(1, value, 1), "invalid-value");
    throwsKind(() => WorkgroupConfig.linear(1).withScratchWords(value), "invalid-value");
    throwsKind(() => WorkgroupConfig.linear(1).withAtomicScratchWords(value), "invalid-value");
  }
  assert.equal(WorkgroupConfig.linear(0xffff_ffff).total(), 0xffff_ffff);
});

test("with methods return a new configuration", () => {
  const base = WorkgroupConfig.linear(64);
  const changed = base.withScratchWords(8);
  assert.notEqual(changed, base);
  assert.deepEqual(base.pipelineConstants(), { WORKGROUP_SIZE: 64 });
  assert.deepEqual(changed.pipelineConstants(), { WORKGROUP_SIZE: 64, SCRATCH_SIZE: 8 });
});
