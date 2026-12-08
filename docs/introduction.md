# workgroup

`workgroup` is a small WESL package for coordinating compute-shader
workgroups, plus a Rust crate of host-side helpers that go with it. It gives an
application and every library it calls one shared answer to three questions:

- **How big is the workgroup?** `workgroup::context` holds the workgroup-size
  pipeline overrides and `WorkgroupContext`, which carries each invocation's
  index (and, with subgroups enabled, its subgroup ID and size) from the entry
  point into library code.
- **Where does temporary workgroup memory come from?** `workgroup::scratch`
  provides two shared buffers, one of ordinary 4-byte words and one of atomic
  words. Applications and libraries borrow regions of them in stack order, so
  one buffer serves many callers instead of each library declaring its own.
  `workgroup::arena` provides the same allocator over arrays you declare.
- **How many workgroups should a dispatch launch?** `workgroup::dispatch`
  sizes one-dimensional dispatches and maps invocations to item indices.

Because these values are shared, a library written against this package adapts
to whatever workgroup size the application picks, and rejects sizes it cannot
handle when the pipeline is created.

## What is not here

Collective algorithms, such as workgroup reductions, scans, broadcasts, votes,
histograms and sorting, live in [Nibe](https://github.com/phayes/nibe), a
general-purpose WESL library. Nibe's collectives borrow from the same kind of
scratch pools this package provides.

## Where to go next

- [Rust Applications](rust-applications.md) and
  [JS/TS Applications](js-ts-applications.md) show complete host examples, from
  linking a shader to reading its output.
- The [integration guide](integration.md) walks through an entry point and the
  host code that creates its pipeline.
- The [host API](host-api.md) page lists the Rust helpers.
- [Writing libraries on the scratch pools](library-authors.md) covers the
  rules for sharing scratch memory.
- The [WESL module reference](reference/README.md) summarizes each module. The
  doc comments in `shaders/` are the authoritative contracts.

## Using the package from Rust

Add the package to the `wesl` compiler's dependencies:

```rust
let mut options = wesl::CompileOptions::default();
options.dependencies.push(&workgroup::workgroup::PACKAGE);
```

With a custom resolver, register it with `wesl::resolver::PackageResolver`
instead. A WESL package that depends on `workgroup` lists
`&workgroup::workgroup::PACKAGE` in its own `StaticPackage::dependencies`.

The crate is not published yet: it depends on a fork of wgpu and Naga for
WGSL's `unrestricted_pointer_parameters` language feature.
