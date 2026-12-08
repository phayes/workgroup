# workgroup

`workgroup` is an **experimental [WESL](https://wesl-lang.dev) shader package**.
It aims to be a small foundational package that helps downstream shader
libraries and applications coordinate shared workgroup configuration and memory.

An application chooses the workgroup size and scratch capacities. Libraries
use that same configuration and borrow temporary memory from shared pools.
Sequential calls can reuse the same memory, while nested calls can keep their
own regions live without overwriting one another.

The shader package has four modules:

- [`context`](shaders/context.wesl): workgroup-size pipeline overrides,
  requirement checks, and invocation builtins passed through `WorkgroupContext`.
- [`scratch`](shaders/scratch.wesl): shared ordinary and atomic scratch pools.
- [`arena`](shaders/arena.wesl): stack allocation over workgroup arrays you
  declare yourself.
- [`dispatch`](shaders/dispatch.wesl): dispatch sizing and item indexing.

Collective algorithms such as reductions, scans, histograms, and sorting live
in downstream libraries such as [Nibe](https://github.com/phayes/nibe).
The APIs here are experimental and may change; the package is not published yet.

## Use from a shader library

Make this repository's `shaders/` modules available to your WESL linker as the
`workgroup` package, and declare it as a dependency of your shader package.
The application and all its libraries must resolve `workgroup` to the same
module instance so they share one configuration and one set of scratch pools.

Import `WORKGROUP_SIZE` instead of hard-coding a size, and accept a
`WorkgroupContext` from the caller. Borrow scratch space for the duration of
an operation, then release it. For example, a downstream module named
`example::exchange` could exchange each invocation's value with its next
neighbor:

```wesl
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::arena::ARENA_EXHAUSTED;
import workgroup::scratch::{scratch, scratch_acquire, scratch_release};

/// Returns the next invocation's value, wrapping around the workgroup.
/// Call collectively with the entry point's context.
/// Needs WORKGROUP_SIZE free ordinary scratch words.
/// Returns a placeholder on exhaustion; the caller must check the pool.
/// @scratch bits
public fn next_value(value: u32, ctx: WorkgroupContext) -> u32 {
    let first = scratch_acquire(WORKGROUP_SIZE, ctx);
    if first == ARENA_EXHAUSTED {
        return 0u;
    }

    scratch[first + ctx.index] = value;
    workgroupBarrier();
    let result = scratch[first + (ctx.index + 1u) % WORKGROUP_SIZE];

    scratch_release(first, ctx);
    return result;
}
```

Acquisition returns the same offset to every invocation. Each invocation writes
its own word; the barrier makes those writes available to its neighbors.
Release synchronizes the workgroup before making the region available again.

To compose safely with other libraries:

- Every invocation must acquire and release in the same order, with the same
  arguments, in workgroup-uniform control flow. Pass the entry point's `ctx`
  unchanged.
- Initialize acquired memory before reading it, and use barriers between
  writes and reads by different invocations.
- Release successful acquisitions in reverse order. Never access or release
  `ARENA_EXHAUSTED`, which also signals a zero-length request.
- Document the free capacity your function needs, including nested calls.
  Overlapping live regions add up; sequential calls reuse capacity.
- Declare pool use with `@scratch bits`, `@scratch atomic`, or
  `@scratch bits atomic`. These doc tags describe which pools a function
  reaches, including through callees; they do not specify capacity.

A library can also declare workgroup arrays sized by `WORKGROUP_SIZE`, or use
`arena` to manage caller-owned arrays. The shared pools are useful when callers
want several libraries to reuse the same temporary storage.

### Declare configuration requirements

Call the relevant helper from `workgroup::context` in any function that needs
its guarantee:

- `require_workgroup_config()`: a positive total workgroup size.
- `require_dimensional_config()`: dimensional configuration with a positive X.
- `require_power_of_two_workgroup()`: a positive, power-of-two total size.

A reachable call makes the requirement apply at pipeline creation, even inside
a runtime branch. An unmet requirement fails pipeline creation; unused helpers
impose no requirement. Scratch acquisition already requires a positive workgroup
size.

See [writing libraries on the scratch pools](docs/library-authors.md) for
borrowing regions, synchronization rules, and resource contracts.

## Use from a shader kernel application

The application owns the entry point, chooses pipeline constants, and passes
`WorkgroupContext` to the libraries it calls. Use `public import` for
host-configurable overrides; libraries use ordinary imports.

This kernel calls the `example::exchange` function above. Dispatch one workgroup,
provide at least `WORKGROUP_SIZE` output elements, and clear the `missing` storage
atomic to zero before dispatch:

```wesl
public import workgroup::context::WORKGROUP_SIZE;
public import workgroup::scratch::SCRATCH_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import example::exchange::next_value;

@group(0) @binding(0) var<storage, read_write> output: array<u32>;
@group(0) @binding(1) var<storage, read_write> missing: atomic<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext) {
    let result = next_value(ctx.index, ctx);
    let shortfall = scratch_max_missing(ctx);
    if shortfall == 0u {
        output[ctx.index] = result;
    }
    if ctx.index == 0u {
        atomicMax(&missing, shortfall);
    }
}
```

Set `WORKGROUP_SIZE` to a positive value such as 128 when creating the pipeline.
The GPU supplies `ctx.index` from `local_invocation_index`. With sufficient
scratch space, this example writes `1, 2, …, 127, 0`.

WESL mangles imported override names, including public imports. Your host must
use the **linked names** when supplying pipeline constants. Keep the entry
point's workgroup dimensions consistent with the shared configuration, and
check the device's invocation, dimension, and workgroup-storage limits.

### Choose the workgroup shape

For a one-dimensional workgroup, use `@workgroup_size(WORKGROUP_SIZE)` as above
and supply the total directly. For a shaped workgroup, import
`WORKGROUP_SIZE_X`, `WORKGROUP_SIZE_Y`, and `WORKGROUP_SIZE_Z` and use:

```wesl
@compute @workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y, WORKGROUP_SIZE_Z)
fn main(ctx: WorkgroupContext) {
    // Call your shader libraries here.
}
```

Supply X and optionally Y and Z, which default to one. Leave `WORKGROUP_SIZE`
unset so it derives the total as X × Y × Z. Libraries that only need the total
work in either mode.

### Size shared memory and handle exhaustion

The scratch pools are workgroup memory declared by the shader and need no
bind-group entries. They start empty in each workgroup and have independent
capacities, measured in **4-byte words**:

- `scratch` stores `u32` words; `SCRATCH_SIZE` defaults to `4 * WORKGROUP_SIZE`.
  Other values, such as floats, can be stored through bitcasts.
- `atomic_scratch` stores `atomic<u32>` words; `ATOMIC_SCRATCH_SIZE` defaults
  to 32. Use `atomic_scratch_acquire` and `atomic_scratch_release` for this pool.

Size each pool for peak simultaneous use across your kernel and its libraries.
Re-export the capacity overrides you need and set them when creating the
pipeline. Only set overrides for pools the linked shader uses: unused pools
and their overrides can be removed by linking.

A failed nonzero acquisition records the largest shortfall seen by that
workgroup. Read it collectively with `scratch_max_missing(ctx)` or
`atomic_scratch_max_missing(ctx)` before using results that depend on scratch
allocations. Releases do not clear the record.

The example above merges the shortfall into an application-owned storage
atomic. Give each pool its own zero-initialized report slot; workgroups sharing
a slot must use the same capacity. After GPU completion, a nonzero report means
the application must discard the attempt's results. To retry, increase the
capacity and create a new pipeline. The shortfall is a lower bound, so another
retry may be needed. Reset any application state changed by a failed attempt;
reporting does not roll back storage writes.

### Dispatches and optional shader features

For kernels processing a list, `workgroup::dispatch` provides
`dispatch_size_1d`, `linear_invocation_index`, and grid-stride helpers.
Dispatch counts are workgroups, while `WORKGROUP_SIZE` counts invocations per
workgroup. For example, 1,000 items with 128 invocations per workgroup need
eight workgroups. Bounds-check individual item accesses while keeping
collective calls reachable by every invocation. See the
[dispatch reference](docs/reference/dispatch.md) for complete patterns.

Two WESL feature flags enable additional APIs:

- `subgroups` adds subgroup builtins to `WorkgroupContext`. Set it consistently
  for the whole shader and enable the corresponding device support. The
  current Naga toolchain requires one-dimensional workgroups for this context.
- `unrestricted_pointer_parameters` enables the caller-owned `arena` functions
  and the `*_report_exhaustion` helpers that accept storage pointers. It
  requires a compiler supporting that WGSL language feature. The shared-pool
  examples above do not need it.

See the [integration guide](docs/integration.md),
[module reference](docs/reference/README.md), and
[known issues](docs/known_issues.md) for further details and toolchain constraints.

## Optional Rust tooling

The companion Rust crate packages the shader sources for the Rust WESL
compiler and provides host and validation helpers. The shader APIs can be used
with a compatible WESL toolchain and a host written in another language.

The crate is not published yet. For a local checkout, add a path dependency
(adjust the path to your checkout):

```toml
[dependencies]
workgroup = { path = "../workgroup" }
wesl = "=0.6.0"
```

Optional Cargo features are `wgpu` and `scratch-check`; both are off by default.
They use the wgpu/Naga fork pinned in [Cargo.toml](Cargo.toml) for
`unrestricted_pointer_parameters` support.

### Register the shader package

```rust
let mut options = wesl::CompileOptions::default();
options.dependencies.push(&workgroup::workgroup::PACKAGE);
```

For a custom resolver, register that package with
`wesl::resolver::PackageResolver::add_package`. A downstream Rust-packaged WESL
library lists `&workgroup::workgroup::PACKAGE` in its own
`StaticPackage::dependencies`.

### Configure pipelines and dispatches

`WorkgroupConfig` validates workgroup sizes, estimates scratch storage, and
produces pipeline constants using the same mangler as your shader linker:

```rust
use wesl::mangler::EscapeMangler;
use workgroup::config::WorkgroupConfig;

let config = WorkgroupConfig::linear(128).with_scratch_words(1024);
let constants = config.pipeline_constants(&EscapeMangler)?;
let constants: Vec<_> = constants
    .iter()
    .map(|(name, value)| (name.as_str(), *value))
    .collect();
// Supply these constants in your compute pipeline's compilation options.

let [x, y, z] = workgroup::dispatch::dispatch_size_1d(1000, 128, 65535)
    .expect("nonzero workgroup size and dispatch limit");
// Dispatch (x, y, z) workgroups. Use your device's actual limit in place of 65535.
```

Use `WorkgroupConfig::dims(16, 8, 1)` for dimensional mode. Its requirement
checks mirror the shader helpers and return readable errors before pipeline
creation. Use `with_atomic_scratch_words` when configuring a used atomic pool.

With `features = ["wgpu"]`, `workgroup::wgpu` adds:

- `check_limits`: compare configuration and total workgroup storage with device
  limits. Include application and library storage outside the scratch pools.
- `ExhaustionReports`: allocate report/readback buffers, clear them before
  dispatch, copy reports afterward, and read the shortfalls on the host.
  `exhaustion::next_capacity` computes a larger capacity for a retry.
- `subgroups_supported` and `required_features`: check adapter subgroup support
  and select device features.

The [host API](docs/host-api.md) and
[integration guide](docs/integration.md#host-side) show pipeline creation,
device-limit checks, and the exhaustion-readback sequence.

### Check a downstream library's scratch declarations

Enable `features = ["scratch-check"]` to use `ScratchChecker`. It links modules
under each combination of the two WESL feature flags, uses Naga to determine
which pools each public function reaches, and compares that with its `@scratch`
doc tag:

```rust
use wesl::resolver::{FileResolver, PackageResolver, Router};
use workgroup::scratch_check::ScratchChecker;

let mut packages = PackageResolver::new();
packages.add_package(&workgroup::workgroup::PACKAGE);
let mut router = Router::new();
router.mount_resolver("package".parse()?, FileResolver::new("shaders"));
router.mount_fallback_resolver(packages);

let checker = ScratchChecker::new(router);
let report = checker.check_module(&"package::exchange".parse()?)?;
assert!(report.mismatches.is_empty(), "{:?}", report.mismatches);
```

Run this against your downstream sources in a test or development tool. The
checker verifies pool declarations; it does not prove capacity requirements,
allocation lifetimes, or synchronization correctness.

### Testing and documentation

For development in this repository:

```sh
cargo test --all-features       # Rust tests; exhaustion_gpu needs a GPU
cargo doc --all-features --open # Rust API documentation
mdbook build                   # Book output: target/book/index.html
```

Shader tests live beside the modules as `*.test.wesl` and run separately with
[niffer](https://github.com/phayes/niffer), configured by `niffer.toml`:

```sh
niffer check # Compile shader tests without a GPU
niffer test  # Run shader tests on a GPU
```

`cargo test` does not run these shader tests. The entry points in
`tests/shaders/` are additional examples; they are not currently linked or
validated by the test suite.

## License

Licensed under either [Apache License, Version 2.0](LICENSE-APACHE) or the
[MIT license](LICENSE-MIT), at your option.
