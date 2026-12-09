# workgroup

`workgroup` is an experimental [WESL](https://wesl-lang.dev) package for compute
shaders that share workgroup configuration and temporary memory across
libraries. The package is experimental, its API may change, and it is not published yet.

It has the following goals:

1. A single place for host applications to declare workgroup geometry (workgroup-size, subgroups etc), where all downstream WESL package can reference the same shared value.

2. Cooperative management of workgroup memory, where all downstream WESL packages can cooperatively aquire and release workgroup memory. This relieves memory pressure for large complex kernels and enables better occupancy. 

## Your first shader

Start with [Host Example: Rust](rust-applications.md) for a complete example that
writes 1,000 values on the GPU and reads them back. The
[Host Example: JavaScript](js-ts-applications.md) chapter shows the equivalent
browser application and explains a known linker compatibility blocker.

## How the pieces fit together

The host application decides how much work to run on the GPU. It provides the
shader’s entry-point function, sets the workgroup size, and launches the work.

For example, a workgroup size of 128 means that 128 *invocations* each run the
entry-point function. Together, they form one *workgroup*. They can exchange
values through shared memory and use barriers to wait for one another.

`workgroup` helps the shader and its libraries agree on the workgroup size and
share temporary memory:

- `workgroup::context` provides the shared size and a `WorkgroupContext`. Each
  invocation passes its context to library functions so they know, for example,
  its index within the workgroup.
- `workgroup::scratch` provides temporary memory that functions can borrow and
  release. Each workgroup has its own scratch buffers.
- `workgroup::arena` provides the allocator separately, for code that needs to
  manage its own workgroup array.

Suppose the shader calls two library functions in sequence. The first borrows
scratch memory and releases it when finished. The second can then reuse that
space. This lets both libraries work within one shared memory budget.

For this to work, the host application and its shader libraries must all use
the same instance of the `workgroup` package. The getting-started examples show
how to register it with the WESL linker.

## Beyond the first example

[Workgroup size and context](integration.md) explains pipeline configuration
and passing builtin inputs to functions. [Shared scratch memory](scratch-memory.md)
walks through exchanging values between invocations, followed by
[allocation failures and retries](exhaustion.md).

If you are building a library for other shaders,
[writing library functions](scratch-memory.md#writing-library-functions)
explains what to document and test.

Use the [shader reference](reference/index.md) and [Rust helper reference](host-api.md)
when you need a particular signature, default, or precondition.
