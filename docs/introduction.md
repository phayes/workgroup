# workgroup

When several shader libraries run in the same compute workgroup, they need to
agree on its size and share its limited temporary memory. `workgroup` is a WESL
package that gives them a common configuration and reusable scratch buffers.
The application chooses the sizes when it creates a pipeline. Library code
uses those values without needing its own set of configuration options.

For example, a kernel might call a reduction, then a sort. If each function
borrows temporary memory and releases it before returning, both can use the
same buffer. The application needs enough space for whichever operation uses
more memory. If one calls the other while keeping its own allocation, it needs
enough for both.

Reductions, scans, sorting, and other collective algorithms come from
libraries such as [Nibe](https://github.com/phayes/nibe).

## Your first shader

Start with [Rust and wgpu](rust-applications.md) for a complete example that
writes 1,000 values on the GPU and reads them back. The
[JavaScript and WebGPU](js-ts-applications.md) chapter shows the equivalent
browser application and explains a known linker compatibility blocker.

The package is experimental, its API may change, and it is not published yet.
The examples use a local checkout. Rust host helpers are optional; the shader
package can be used from any host language with a compatible WESL toolchain.

This book assumes you can read a small WGSL compute shader and are familiar
with buffers, bindings, and compute pipelines. WESL adds imports so a shader
can use functions and declarations from other modules.

## How the pieces fit together

The application owns the entry point and creates the pipeline. It sets the
workgroup size, chooses scratch capacities, binds storage buffers, and submits
the dispatch. Each *invocation* is one execution of the entry-point function;
a *workgroup* is a group of invocations that can share workgroup memory and
synchronize with barriers.

Inside the shader, `workgroup::context` supplies the shared size and
`WorkgroupContext`, which carries each invocation's builtin inputs into library
functions. `workgroup::scratch` supplies temporary memory. For an array you
want to manage yourself, `workgroup::arena` supplies the same allocator
separately: a stack end for temporary regions and a pool end for regions
released in any order.

The application and every shader dependency must resolve `workgroup` to the
same package instance. That is how they share one configuration and one pair
of scratch buffers. The getting-started examples show how to register it.

## Beyond the first example

[Workgroup size and context](integration.md) explains pipeline configuration
and passing builtin inputs to functions. [Shared scratch memory](scratch-memory.md)
walks through exchanging values between invocations, followed by
[allocation failures and retries](exhaustion.md).

If you are building a library for other shaders,
[reusable shader functions](library-authors.md) explains how to share memory
with callers and document your function's requirements.

Use the [shader reference](reference/index.md) and [Rust helper reference](host-api.md)
when you need a particular signature, default, or precondition.
