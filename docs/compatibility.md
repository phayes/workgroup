# Toolchain support

The basic examples use workgroup sizes, invocation context, and shared scratch
without optional shader features. This page covers the additional setup for
subgroups and pointer parameters, along with the toolchains used by the book.

## Package and linker setup

The package is not published yet. Rust applications use a local path dependency
and WESL 0.6.0. Register `workgroup::workgroup::PACKAGE` in
`CompileOptions::dependencies`, or use `PackageResolver::add_package` with a
custom resolver. The [Rust tutorial](rust-applications.md) includes the manifest.

The optional Cargo feature `wgpu` enables device-limit checks and report
readback helpers. It uses the wgpu/Naga fork pinned in this repository's
`Cargo.toml`. Use that same revision in your application so its wgpu types
match the helper API.

The JavaScript example loads the shader sources as a local library. The
book's recorded test with `wesl` 0.7.31 rejected the package's `public`
qualifiers. The [browser chapter](js-ts-applications.md) preserves the intended
source syntax and identifies where linking is blocked. Verifying GPU execution also requires successful shader linking.

## Subgroups

If your algorithm uses subgroup operations, enable the WESL `subgroups` flag
consistently for the entire linked shader. In Rust:

```rust
options.features.set(workgroup::SUBGROUPS_FEATURE, true);
```

This selects shader code at link time. Hardware support and device features
need separate setup. Before requesting a wgpu device, check
`workgroup::wgpu::subgroups_supported(&adapter)` and include
`workgroup::wgpu::required_features(true)` in its requested features.

For browser WebGPU, check the adapter's `"subgroups"` feature and
`navigator.gpu.wgslLanguageFeatures.has("subgroup_id")`. Request `"subgroups"`
on the device and include `enable subgroups;` in the linked WGSL. The pinned
native wgpu 30 toolchain rejects that directive, so omit it there.

With the flag enabled, `WorkgroupContext` adds `subgroup_id`, `num_subgroups`,
and `subgroup_size`. The subgroup size is a power of two from 4 to 128 and is
the same throughout a dispatch. A subgroup can contain fewer active
invocations than that size, such as the last subgroup of a workgroup.

The pinned Naga toolchain requires one-dimensional workgroups when the
context contains these subgroup builtins. You can still use dimensional
configuration with Y and Z set to one.

## Pointer parameters

The caller-owned arena functions and `*_report_exhaustion` helpers take
pointers that need WGSL's `unrestricted_pointer_parameters` language feature.
Enable the matching WESL flag when using those APIs:

```rust
options.features.set(workgroup::POINTERS_FEATURE, true);
```

Use a compiler that supports the language feature. The repository's pinned
wgpu/Naga fork provides that support. A WESL flag selects declarations; it
cannot add a missing compiler feature.

The scratch-buffer acquire, release, and shortfall-getter functions, at both
the stack and pool ends, work with the flag off. To publish a report without pointer parameters, read the shortfall
collectively and have invocation zero call `atomicMax` on your storage atomic,
as in the [scratch example](scratch-memory.md).

## Compiler problems

If a valid shader fails on a particular backend, see
[troubleshooting](known_issues.md). It includes the recorded Metal name
collision, with a workaround and a link to its reproducer.
