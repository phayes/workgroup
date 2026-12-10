# Rust helpers

The companion crate packages the shader sources and helps a Rust application
configure pipelines, budget workgroup storage, and read allocation reports.
For a complete application, start with [Host Example: Rust](rust-applications.md).
For full Rust signatures and error types, run `cargo doc --all-features --open`.

## Shader package

Register the package before compiling a shader that imports `workgroup`:

```rust
let mut options = wesl::CompileOptions::default();
options.dependencies.push(&workgroup::workgroup::PACKAGE);
```

With a custom resolver, pass the package to `PackageResolver::add_package`.
A shader library packaged in Rust lists it in `StaticPackage::dependencies`.

`SUBGROUPS_FEATURE` is the WESL flag name for the optional subgroup API. With
the Cargo feature `wgpu`, `wgpu::enable_subgroups` sets it from a device's
features. See [toolchain support](compatibility.md#subgroups) before enabling
it.

## WorkgroupConfig

`config::WorkgroupConfig` holds the workgroup size and optional scratch
capacities for a pipeline. For a shader with a 16 by 8 workgroup that uses
ordinary scratch:

```rust
use wesl::mangler::EscapeMangler;
use workgroup::config::WorkgroupConfig;

let config = WorkgroupConfig::dims(16, 8, 1).with_scratch_words(1024);
let constants = config.pipeline_constants(&EscapeMangler)?;
```

`linear(total)` supplies `WORKGROUP_SIZE` directly. `dims(x, y, z)` supplies
the dimensions and lets the shader derive the total. `total()` calculates the
number of invocations, checking for overflow.

`validate()` rejects a zero total or overflow. A library's other requirements,
such as a power-of-two total, are checked by the shader at pipeline creation.

`with_scratch_words` and `with_atomic_scratch_words` set capacities in four-byte
words. Unset capacities keep the shader defaults: four ordinary words per
invocation, and one atomic word per invocation with a minimum of 32.

`pipeline_constants(mangler)` validates the size and returns linked-name/value
pairs. Use the same mangler as the shader compiler. It includes scratch
capacities only when you set them, so configure only buffers retained in the
linked shader. Pipeline creation rejects unknown override names.

## Workgroup storage

`scratch_storage_bytes()` and `atomic_scratch_storage_bytes()` return what each
scratch buffer costs against the device's `max_compute_workgroup_storage_size`:
its array rounded up to 16 bytes, plus 32 bytes of allocator state. Unset
capacities are counted at the shader defaults.

For a kernel whose only workgroup storage is ordinary scratch:

```rust
let bytes = config.scratch_storage_bytes()?;
let fits = bytes <= u64::from(device.limits().max_compute_workgroup_storage_size);
```

Count only the buffers the linked shader uses, and add the shader's other
workgroup variables, each rounded up to 16 bytes. Pipeline creation fails if
the total exceeds the limit, or if the workgroup dimensions or invocation
count exceed theirs.

If the adapter offers a higher storage limit than the device's default,
request the limit you need when creating the device. Pipeline capacities
must fit within that limit.

## Exhaustion reports

With the Cargo feature `wgpu`, `wgpu::ExhaustionReports` owns storage and
readback buffers for one or more shortfall slots. Use `buffer()` in the bind
group, `clear()` before dispatch, `copy_to_readback()` afterward, then `read()`
after submission. The [retry chapter](exhaustion.md#readback-in-rust) shows the
sequence, and how to grow a capacity by the reported shortfall.
