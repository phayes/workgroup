
`workgroup` is an experimental [WESL](https://wesl-lang.dev) package for compute
shaders that share workgroup configuration and temporary memory across
libraries. It has the following goals:

1. A single place for host applications to declare workgroup geometry (workgroup-size, subgroups etc), where all downstream WESL package can reference the same shared value.

2. Cooperative management of workgroup memory, where all downstream WESL packages can cooperatively aquire and release workgroup memory. This relieves memory pressure for large complex kernels and enables better occupancy. 

The API is experimental and the package is not published yet.

## Getting started

Read the [workgroup book](https://phayes.github.io/workgroup/) online.

- [Host Example: Rust](docs/rust-applications.md): a complete application that
  links a shader, writes 1,000 values, and reads them back.
- [Host Example: JavaScript](docs/js-ts-applications.md): the browser equivalent,
  including the recorded JS linker compatibility blocker.
- [Workgroup size and context](docs/integration.md): pipeline constants,
  dimensions, and builtin inputs in library functions.
- [Shared scratch memory](docs/scratch-memory.md): a complete exchange example
  and the rules for capacity, lifetime, and synchronization.
- [Allocation failures and retries](docs/exhaustion.md): result checks,
  reporting, and retrying with more memory.
- [Writing library functions](docs/scratch-memory.md#writing-library-functions):
  what to document and test when sharing scratch memory with callers.

## Shader package

Make this repository's `shaders/` available to your WESL linker as `workgroup`.
The application and all its libraries must resolve it to the same package
instance so they share one configuration and one pair of scratch buffers.

The [module reference](https://phayes.github.io/workgroup/reference/index.html)
covers three modules:

- [`workgroup::context`](https://phayes.github.io/workgroup/reference/context.html):
  workgroup-size overrides, requirement checks, and invocation inputs in
  `WorkgroupContext`.
- [`workgroup::scratch`](https://phayes.github.io/workgroup/reference/scratch.html):
  shared ordinary and atomic scratch buffers.
- [`workgroup::arena`](https://phayes.github.io/workgroup/reference/arena.html):
  stack and pool allocation over workgroup arrays you declare yourself.

## Rust integration

The crate is not on crates.io yet, so add it as a git dependency:

```toml
[dependencies]
workgroup = { git = "https://github.com/phayes/workgroup" }
wesl = "=0.6.0"
```

Register the shader package before compiling your entry point:

```rust
let mut options = wesl::CompileOptions::default();
options.dependencies.push(&workgroup::workgroup::PACKAGE);
```

The crate also provides configuration and validation helpers. Its optional
`wgpu` feature adds device-limit checks and exhaustion-report readback using
the wgpu/Naga revision pinned in [Cargo.toml](Cargo.toml). See the
[Rust helper reference](docs/host-api.md) and [toolchain support](docs/compatibility.md).

## Building the book

Reference pages come from comments in the shader sources. After editing them,
regenerate the reference and build the book:

```sh
rust-script scripts/build_docs.rs
mdbook build
```

Open `target/book/index.html`, or use `mdbook serve` for a local preview.

Pushing a release tag such as `v1.2.3` publishes the book to
<https://phayes.github.io/workgroup/>.


## AI Usage Policy
AI use is allowed for the following:

 - Code exploration and understanding
 - Generating tests
 - Creating normal code / function blocks as long as the code is then reviewed by a human. 
