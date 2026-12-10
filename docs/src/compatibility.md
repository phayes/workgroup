# Toolchain support

The basic examples use workgroup sizes, invocation context, and shared scratch
without optional shader features. This page covers the additional setup for
subgroups and pointer parameters, along with the toolchains used by the book.

## Package and linker setup

Rust applications depend on the `workgroup` crate from crates.io and use
WESL 0.6.0. Register `workgroup::workgroup::PACKAGE` in
`CompileOptions::dependencies`, or use `PackageResolver::add_package` with a
custom resolver. The [Rust tutorial](rust-applications.md) includes the manifest.

The optional Cargo feature `wgpu` adds `ExhaustionReports`, which reads
allocation reports back from the GPU, and `enable_subgroups`. It uses wgpu 31.
Use the same major version in your application so its wgpu types match the
helper API.

JavaScript applications install the `workgroup` npm package and pass its
shader bundles, such as `workgroup/context`, to the `wesl` linker's `libs`
option. The book's examples are tested with `wesl` 0.7.31. That version does
not accept the `public` and `private` keywords, so the npm package's modules
omit them; leave them out of your own shaders too. The package also contains
the [TypeScript helpers](typescript-helpers.md).

## Subgroups

If your algorithm uses subgroup operations, enable the WESL `subgroups` flag
consistently for the entire linked shader. In Rust:

```rust
options.features.set(workgroup::SUBGROUPS_FEATURE, true);
```

This selects shader code at link time. Hardware support and device features
need separate setup. Before requesting a wgpu device, check that
`adapter.features()` contains `wgpu::Features::SUBGROUP` and include that
feature in the device's requested features.

If you link at runtime with the Cargo feature `wgpu`, you can set the flag
from the device instead. It is on only when the device was created with
`wgpu::Features::SUBGROUP`:

```rust
workgroup::wgpu::enable_subgroups(&mut options, &device);
```

For browser WebGPU, check the adapter's `"subgroups"` feature and
`navigator.gpu.wgslLanguageFeatures.has("subgroup_id")`. Request `"subgroups"`
on the device and include `enable subgroups;` in the linked WGSL. Native wgpu
30 rejected that directive, so omit it there.

With the flag enabled, `WorkgroupContext` adds `subgroup_id`, `num_subgroups`,
and `subgroup_size`. The subgroup size is a power of two from 4 to 128 and is
the same throughout a dispatch. A subgroup can contain fewer active
invocations than that size, such as the last subgroup of a workgroup.

Naga requires one-dimensional workgroups when the
context contains these subgroup builtins. You can still use dimensional
configuration with Y and Z set to one.

## Pointer parameters

Every function in `workgroup::arena` and `workgroup::scratch` takes or passes
a pointer that needs WGSL's `unrestricted_pointer_parameters` language
feature. The scratch functions hand their allocation state to the arena
functions by pointer. No WESL flag is needed: the functions always link, and
the shader compiler decides whether it accepts them.

Naga, and therefore wgpu 31, does not support this language feature yet. It
rejects a shader that calls these functions with an error such as:

```text
Argument 'arena' at index 0 is a pointer of space WorkGroup, which can't be passed into functions.
```

In a browser, check
`navigator.gpu.wgslLanguageFeatures.has("unrestricted_pointer_parameters")`
before using these modules.

Shaders that use only `workgroup::context`, or only the scratch buffers and
their capacity overrides, compile with any WGSL compiler.

## Compiler problems

If a valid shader fails on a particular backend, see
[troubleshooting](known_issues.md). It includes the recorded Metal name
collision, with a workaround and a link to its reproducer.
