/**
 * Helpers for configuring GPU workgroups and their shared temporary memory.
 *
 * - Import from `workgroup` to create pipeline constants and estimate workgroup
 *   storage without requiring WebGPU types.
 * - Import from `workgroup/webgpu` to read allocation-failure reports or select
 *   subgroup shader code for a device.
 * - Import the shader bundles from `workgroup/context`, `workgroup/scratch`, and
 *   `workgroup/arena` and pass them to the WESL linker's `libs` option.
 *
 * @module
 */

export {
  ARENA_METADATA_BYTES,
  WorkgroupConfig,
  WorkgroupConfigError,
  type OverrideNamer,
  type WorkgroupConfigErrorKind,
} from "./config.js";

/**
 * The WESL condition name for code that uses subgroups: smaller groups of
 * threads that cooperate within a workgroup.
 *
 * Use it in `link({ conditions: { [SUBGROUPS_FEATURE]: true }, ... })`.
 * Apply the condition to the whole linked shader, and enable it only when
 * the device and shader compiler support the required subgroup features.
 */
export const SUBGROUPS_FEATURE = "subgroups";
