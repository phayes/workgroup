# Toolchain support

The requirements depend on which parts of `workgroup` your shader uses:

- **Workgroup size and invocation context** need no optional features when
  subgroups are disabled. Both host examples start here.
- **Scratch buffers and capacity settings** can be used without the allocation
  functions. They do not require additional pointer support.
- **Scratch and arena allocation** require WGSL's
  `unrestricted_pointer_parameters` language feature, which Naga 31.0.1
  (used by wgpu 31.0.1 in this book) does not support.
- **Subgroup operations** require the device feature `wgpu::Features::SUBGROUP`
  in Rust or `"subgroups"` in WebGPU, plus the WESL `subgroups` flag. Browser
  use of `WorkgroupContext` also requires the WGSL `subgroup_id` language
  feature and the `enable subgroups;` directive.

WESL resolves imports and produces WGSL. The GPU API then validates that WGSL
and creates the pipeline. Successful linking alone does not establish that
your compiler or device supports the shader.

<a id="pointer-parameters"></a>

## Scratch allocation

The allocation functions pass pointers to shared workgroup memory between
functions. This requires WGSL's
[`unrestricted_pointer_parameters`](https://www.w3.org/TR/WGSL/#language_extension-unrestricted_pointer_parameters)
language feature. The requirement also applies to the scratch release and
reporting functions.

### Rust with wgpu

The book uses wgpu and Naga 31.0.1. Naga is wgpu's shader compiler, and this
version rejects workgroup pointers passed to functions. Shaders that call
the scratch or arena allocation functions therefore fail validation.
This limitation is expected to be resolved when support tracked in
[wgpu issue #5158](https://github.com/gfx-rs/wgpu/issues/5158) lands.

There is no Cargo feature or WESL flag that enables this compiler support.
You can still use workgroup configuration and context with subgroups
disabled, or access the scratch arrays directly without calling their
allocation functions. Using the allocators requires a compiler that supports
the language feature.

### Browser WebGPU

Once WebGPU is available, check the browser's WGSL support:

```ts
const supportsScratchAllocation =
  navigator.gpu.wgslLanguageFeatures.has("unrestricted_pointer_parameters");
```

If this returns `false`, the browser cannot compile these allocation
functions. If it returns `true`, no additional WESL flag or device feature
request is needed for pointer support. Device storage limits still apply.

See [shared scratch memory](scratch-memory.md) for an allocation example and
[allocation failures and retries](exhaustion.md) for reporting failures to
the host.

<a id="subgroups"></a>

## Enable subgroups

Subgroups let smaller groups of invocations cooperate within a workgroup.
Use this section if your shader or one of its libraries needs subgroup
operations. Otherwise, leave the WESL `subgroups` flag disabled.

Setup has two parts: enable support on the device, then select subgroup code
when linking. The WESL flag applies to the whole linked shader and adds
subgroup inputs to `WorkgroupContext`.

### Rust with wgpu

1. Check that `adapter.features()` contains `wgpu::Features::SUBGROUP`.
2. Include `wgpu::Features::SUBGROUP` in the device descriptor's
   `required_features` when requesting the device.
3. Set the WESL flag before compiling the shader.

With the crate's optional `wgpu` Cargo feature, the helper performs step 3
using the device's enabled features:

```rust
workgroup::wgpu::enable_subgroups(&mut options, &device);
```

For compilation that happens before a device exists, set the flag explicitly:

```rust
options.features.set(workgroup::SUBGROUPS_FEATURE, true);
```

Only use that shader on a device created with the subgroup feature enabled.

For Naga 31.0.1, omit the WGSL `enable subgroups;` directive: this version
rejects the directive even though it supports subgroup operations through
the device feature. It also requires one-dimensional workgroups when using
`WorkgroupContext` with subgroup inputs. Dimensional configuration is still
possible with Y and Z set to one.

### Browser WebGPU

The context uses `subgroup_id` and `num_subgroups`, so check both the
adapter feature and the browser's
[`subgroup_id` language feature](https://www.w3.org/TR/WGSL/#language_extension-subgroup_id):

```ts
const supportsSubgroups =
  adapter.features.has("subgroups") &&
  navigator.gpu.wgslLanguageFeatures.has("subgroup_id");
```

If either is unavailable, use a shader that does not require subgroups.
When both are available:

1. Include `"subgroups"` in `requiredFeatures` when requesting the device.
2. Set the WESL condition from that device and pass it to `link()`.
3. Include `enable subgroups;` at the top of the linked WGSL before creating
   the shader module.

For step 2:

```ts
import { enableSubgroups } from "workgroup/webgpu";

const conditions: Record<string, boolean> = {};
enableSubgroups(conditions, device);
// Pass `conditions` in the options to link().
```

The helper sets the linking condition; it does not request a device feature
or add the WGSL directive. See
[workgroup context](integration.md#builtin-inputs-in-library-functions) for
the inputs available to shader functions.

<a id="package-and-linker-setup"></a>

## Toolchains used by this book

The repository uses these versions:

- **Rust:** WESL 0.6.0, with wgpu and Naga 31.0.1.
- **TypeScript:** the JavaScript `wesl` linker 0.7.31. Browser capabilities
  are checked at runtime as described above.

The optional `workgroup` Cargo feature `wgpu` provides allocation-report
readback and subgroup configuration helpers. Use wgpu 31 in the application
so its types match those helpers. Enabling the Cargo feature does not change
the shader compiler's capabilities.

For dependencies and package registration, follow the
[Rust host example](rust-applications.md) or
[TypeScript host example](js-ts-applications.md). The
[Rust](host-api.md) and [TypeScript](typescript-helpers.md) helper guides
explain pipeline configuration and report readback.

<a id="compiler-problems"></a>

## Troubleshoot a failure

If compilation or pipeline creation fails, see the relevant symptom:

- [JavaScript linking fails at `public`](known_issues.md#javascript-linking-fails-at-public).
- [An override name is unknown](known_issues.md#an-override-name-is-unknown).
- [Division by zero during pipeline creation](known_issues.md#division-by-zero-during-pipeline-creation).
- [Metal reports an undeclared `index`](known_issues.md#metal-reports-an-undeclared-index).
