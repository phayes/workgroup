/**
 * Configure the threads in a GPU workgroup and the temporary (scratch) memory
 * shared by those threads.
 *
 * Choose a {@link WorkgroupConfig} that matches your shader's `@workgroup_size`
 * declaration. Pass {@link WorkgroupConfig.pipelineConstants} to WebGPU pipeline
 * creation as `compute.constants`.
 *
 * @module
 */

/** Bytes of allocation bookkeeping to budget for each scratch buffer, in addition to its data. */
export const ARENA_METADATA_BYTES = 32;

/**
 * Minimum default atomic scratch capacity, in four-byte words; explicit capacities may be
 * smaller.
 */
const MIN_DEFAULT_ATOMIC_SCRATCH_WORDS = 32;

/** Largest unsigned 32-bit integer: 4294967295. */
const U32_MAX = 0xffff_ffff;

/** The reason a configuration value or calculation failed. */
export type WorkgroupConfigErrorKind =
  /** The workgroup contains no threads. */
  | "empty-workgroup"
  /** A workgroup-size product or default scratch capacity exceeds 4294967295. */
  | "overflow"
  /** A supplied size is not an integer between 0 and 4294967295, inclusive. */
  | "invalid-value";

/**
 * An invalid configuration value or size calculation. Use {@link WorkgroupConfigError.kind}
 * to distinguish an empty workgroup, an out-of-range argument, and overflow.
 */
export class WorkgroupConfigError extends Error {
  /** The category of configuration error. */
  readonly kind: WorkgroupConfigErrorKind;

  constructor(kind: WorkgroupConfigErrorKind, message: string) {
    super(message);
    this.name = "WorkgroupConfigError";
    this.kind = kind;
  }
}

/**
 * Maps an override's original name to its name in the linked WGSL shader.
 *
 * Receives the declaring WESL module path, such as `"workgroup::context"`, and
 * the declared override name, such as `"WORKGROUP_SIZE"`. Return the exact name
 * to use in the pipeline's constants.
 */
export type OverrideNamer = (modulePath: string, name: string) => string;

/** Thread counts and the form of `@workgroup_size` they configure. */
type WorkgroupSize =
  /** Thread count for `@workgroup_size(WORKGROUP_SIZE)`. */
  | { readonly mode: "linear"; readonly total: number }
  /** Thread counts for `@workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)`. */
  | { readonly mode: "dims"; readonly x: number; readonly y: number; readonly z: number };

/**
 * Thread counts and shared scratch capacities for a compute pipeline.
 *
 * Use {@link WorkgroupConfig.linear} for a single workgroup-size constant or
 * {@link WorkgroupConfig.dims} for separate X, Y, and Z constants. The `with*`
 * methods return new configurations without changing the original.
 *
 * All size arguments must be integers from 0 to 4294967295, inclusive (WGSL
 * `u32` values). Invalid arguments throw {@link WorkgroupConfigError} with
 * kind `"invalid-value"`. Construction permits zero sizes and does not check
 * the total: call {@link WorkgroupConfig.validate} to check the thread count.
 * Check device limits and shader-specific capacity requirements separately.
 *
 * Scratch capacities are measured in four-byte words. By default, `scratch`
 * holds four words per thread; `atomic_scratch` holds one per thread, with a
 * minimum of 32 words. Each buffer's stack and pool allocations share its
 * capacity, so allow room for all allocations held at the same time.
 *
 * Storage estimates include the data size rounded up to 16 bytes and
 * {@link ARENA_METADATA_BYTES} bytes of bookkeeping per buffer. They do not
 * validate the thread count when an explicit capacity is set. Calculating a
 * default capacity can throw an `"overflow"` error. To check
 * `device.limits.maxComputeWorkgroupStorageSize`, add the estimates for buffers
 * used by the linked shader and the sizes of any other workgroup variables,
 * rounding each variable's size up to 16 bytes.
 *
 * @example
 * ```ts
 * const config = WorkgroupConfig.linear(128).withScratchWords(1024);
 * config.validate();
 * const constants = config.pipelineConstants();
 * // { WORKGROUP_SIZE: 128, SCRATCH_SIZE: 1024 }
 * ```
 */
export class WorkgroupConfig {
  readonly #size: WorkgroupSize;
  /** Explicit scratch capacity in four-byte words, or `undefined` to use the shader default. */
  readonly #scratchWords: number | undefined;
  /**
   * Explicit atomic scratch capacity in four-byte words, or `undefined` to use the shader
   * default.
   */
  readonly #atomicScratchWords: number | undefined;

  private constructor(
    size: WorkgroupSize,
    scratchWords: number | undefined,
    atomicScratchWords: number | undefined,
  ) {
    this.#size = size;
    this.#scratchWords = scratchWords;
    this.#atomicScratchWords = atomicScratchWords;
  }

  /**
   * Creates a configuration for `@workgroup_size(WORKGROUP_SIZE)` with `total` threads and
   * default scratch capacities.
   */
  static linear(total: number): WorkgroupConfig {
    return new WorkgroupConfig({ mode: "linear", total: u32(total, "total") }, undefined, undefined);
  }

  /**
   * Creates a configuration for separate X, Y, and Z workgroup-size constants with default
   * scratch capacities.
   */
  static dims(x: number, y: number, z: number): WorkgroupConfig {
    const size = { mode: "dims", x: u32(x, "x"), y: u32(y, "y"), z: u32(z, "z") } as const;
    return new WorkgroupConfig(size, undefined, undefined);
  }

  /** Returns a new configuration with `scratch` capacity set to `words` four-byte words. */
  withScratchWords(words: number): WorkgroupConfig {
    return new WorkgroupConfig(this.#size, u32(words, "scratch words"), this.#atomicScratchWords);
  }

  /** Returns a new configuration with `atomic_scratch` capacity set to `words` four-byte words. */
  withAtomicScratchWords(words: number): WorkgroupConfig {
    return new WorkgroupConfig(this.#size, this.#scratchWords, u32(words, "atomic scratch words"));
  }

  /** Returns the entry point dimensions; a single size is equivalent to `[total, 1, 1]`. */
  #dimensions(): [number, number, number] {
    const size = this.#size;
    return size.mode === "linear" ? [size.total, 1, 1] : [size.x, size.y, size.z];
  }

  /**
   * Returns the number of threads in the workgroup.
   *
   * Throws an `"overflow"` {@link WorkgroupConfigError} if `x * y` or `x * y * z`
   * exceeds 4294967295, even when `z` is zero. Otherwise a zero total is returned;
   * {@link WorkgroupConfig.validate} rejects it.
   */
  total(): number {
    const [x, y, z] = this.#dimensions();
    return checkedMul(checkedMul(x, y), z);
  }

  /**
   * Checks that the workgroup has a positive thread count that fits in a `u32`.
   *
   * Throws a {@link WorkgroupConfigError} with kind `"empty-workgroup"` for zero
   * threads or `"overflow"` if {@link WorkgroupConfig.total} overflows.
   * Does not check scratch capacities or device limits.
   */
  validate(): void {
    if (this.total() === 0) {
      throw new WorkgroupConfigError("empty-workgroup", "the workgroup has no invocations");
    }
  }

  /**
   * Returns the explicit scratch capacity or four words per thread. Throws on overflow when
   * calculating the default.
   */
  #effectiveScratchWords(): number {
    return this.#scratchWords ?? checkedMul(this.total(), 4);
  }

  /**
   * Returns the explicit atomic scratch capacity or `max(total, 32)` words. Calculating the
   * default can throw if the total overflows.
   */
  #effectiveAtomicScratchWords(): number {
    return this.#atomicScratchWords ?? Math.max(this.total(), MIN_DEFAULT_ATOMIC_SCRATCH_WORDS);
  }

  /**
   * Returns override values for WebGPU's `compute.constants`.
   *
   * A linear configuration supplies `WORKGROUP_SIZE`; a dimensional configuration
   * supplies `WORKGROUP_SIZE_X`, `WORKGROUP_SIZE_Y`, and `WORKGROUP_SIZE_Z`.
   * Scratch capacities are included only when explicitly set. Only set capacities
   * for buffers used by the linked shader: WebGPU rejects constants whose
   * overrides are absent. Pool block-size overrides must be supplied separately.
   *
   * By default, keys are the overrides' declared names. If the linker renames an
   * override, pass a `name` callback that returns its name in the linked WGSL.
   * Renaming can occur with import aliases (`as`) or conflicting declarations.
   *
   * Throws if {@link WorkgroupConfig.validate} fails.
   */
  pipelineConstants(name: OverrideNamer = (_modulePath, item) => item): Record<string, number> {
    this.validate();
    const context = "workgroup::context";
    const scratch = "workgroup::scratch";
    const constants: Record<string, number> = {};

    // Match the override names to the selected workgroup-size declaration.
    const size = this.#size;
    if (size.mode === "linear") {
      constants[name(context, "WORKGROUP_SIZE")] = size.total;
    } else {
      constants[name(context, "WORKGROUP_SIZE_X")] = size.x;
      constants[name(context, "WORKGROUP_SIZE_Y")] = size.y;
      constants[name(context, "WORKGROUP_SIZE_Z")] = size.z;
    }

    // Omit unset capacities so the shader keeps its defaults.
    if (this.#scratchWords !== undefined) {
      constants[name(scratch, "SCRATCH_SIZE")] = this.#scratchWords;
    }
    if (this.#atomicScratchWords !== undefined) {
      constants[name(scratch, "ATOMIC_SCRATCH_SIZE")] = this.#atomicScratchWords;
    }
    return constants;
  }

  /**
   * Returns the workgroup storage budget for `scratch`, in bytes.
   * See {@link WorkgroupConfig} for rounding, defaults, and budgeting requirements.
   */
  scratchStorageBytes(): number {
    return bufferStorageBytes(this.#effectiveScratchWords());
  }

  /**
   * Returns the workgroup storage budget for `atomic_scratch`, in bytes.
   * See {@link WorkgroupConfig} for rounding, defaults, and budgeting requirements.
   */
  atomicScratchStorageBytes(): number {
    return bufferStorageBytes(this.#effectiveAtomicScratchWords());
  }
}

/**
 * Returns `value` if it is an unsigned 32-bit integer; otherwise throws an `"invalid-value"`
 * error identifying `what`.
 */
function u32(value: number, what: string): number {
  if (!Number.isInteger(value) || value < 0 || value > U32_MAX) {
    throw new WorkgroupConfigError(
      "invalid-value",
      `${what} must be an integer from 0 to ${U32_MAX}, got ${value}`,
    );
  }
  return value;
}

/**
 * Returns the product of two unsigned 32-bit integers; throws an `"overflow"` error if it
 * exceeds 4294967295.
 */
function checkedMul(a: number, b: number): number {
  const product = a * b;
  if (product > U32_MAX) {
    throw new WorkgroupConfigError(
      "overflow",
      "the workgroup or scratch size does not fit in a u32",
    );
  }
  return product;
}

/**
 * Returns the byte budget for `words` four-byte words, rounding the data up to 16 bytes and
 * adding allocation bookkeeping.
 */
function bufferStorageBytes(words: number): number {
  return Math.ceil((words * 4) / 16) * 16 + ARENA_METADATA_BYTES;
}
