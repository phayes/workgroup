# Rust helpers

The companion crate packages the shader sources and helps a Rust application
configure pipelines, check device limits, and read allocation reports.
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

`SUBGROUPS_FEATURE` and `POINTERS_FEATURE` are the WESL flag names for optional
APIs. See [toolchain support](compatibility.md) before enabling them.

## WorkgroupConfig

`config::WorkgroupConfig` holds the workgroup size and optional scratch
capacities for a pipeline. For a shader with a 16 by 8 workgroup that uses
ordinary scratch:

```rust
use wesl::mangler::EscapeMangler;
use workgroup::config::WorkgroupConfig;

let config = WorkgroupConfig::dims(16, 8, 1).with_scratch_words(1024);
config.require_power_of_two()?;
let constants = config.pipeline_constants(&EscapeMangler)?;
```

`linear(total)` supplies `WORKGROUP_SIZE` directly. `dims(x, y, z)` supplies
the dimensions and lets the shader derive the total. `dimensions()` returns
the shape; `total()` calculates its product, checking for overflow.

`validate()` rejects a zero total or overflow. `require_dimensional()` and
`require_power_of_two()` also check the corresponding algorithm requirement.
Call the checks for your shader's requirements explicitly.

`with_scratch_words` and `with_atomic_scratch_words` set capacities in four-byte
words. Unset capacities keep the shader defaults: four ordinary words per
invocation, and one atomic word per invocation with a minimum of 32.
`effective_scratch_words()` and `effective_atomic_scratch_words()` return the
capacities after applying defaults, or an overflow error if the workgroup
total does not fit in a `u32`.

`pipeline_constants(mangler)` validates the size and returns linked-name/value
pairs. Use the same mangler as the shader compiler. It includes scratch
capacities only when you set them, so configure only buffers retained in the
linked shader. Pipeline creation rejects unknown override names.

## Device limits

With the Cargo feature `wgpu`, `wgpu::check_limits` checks each workgroup
dimension, the total invocations, and the storage size you provide against
`wgpu::Limits`.

For a kernel whose only workgroup storage is ordinary scratch:

```rust
use workgroup::config::Pools;
use workgroup::wgpu::check_limits;

let pools = Pools { ordinary: true, atomic: false };
let bytes = config.scratch_storage_bytes(pools)?;
check_limits(&config, bytes, &device.limits())?;
```

Set `Pools` to match the linked shader. `scratch_storage_bytes` counts each
selected array rounded up to 16 bytes, plus 32 bytes of allocator state per
buffer. Add the shader's other workgroup variables, each rounded up to 16 bytes,
before passing the total to `check_limits`.

If the adapter offers a higher storage limit than the device's default,
request the limit you need when creating the device. Pipeline capacities
must fit within that limit.

## Exhaustion reports

With the Cargo feature `wgpu`, `wgpu::ExhaustionReports` owns storage and
readback buffers for one or more shortfall slots. Use `buffer()` in the bind
group, `clear()` before dispatch, `copy_to_readback()` afterward, then `read()`
after submission. The [retry chapter](exhaustion.md#readback-in-rust) shows the
sequence.

`exhaustion::next_capacity(current, shortfall, max)` returns
`current + shortfall`, or an error if it exceeds `max`. All three values use
the buffer's units: words for the built-in scratch buffers. The caller determines
a limit that fits the device and the shader's other storage.

## Subgroup support

With the Cargo feature `wgpu`, `subgroups_supported(&adapter)` checks the
adapter's subgroup feature. `required_features(true)` returns
`wgpu::Features::SUBGROUP`; `required_features(false)` returns an empty set.
Include the returned features when requesting the device and use the matching
WESL feature setting when linking. See [subgroups](compatibility.md#subgroups)
for the remaining toolchain requirements.
