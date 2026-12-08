# WESL module reference

The package has four public modules. Each page is generated from the doc
comments in the repository's `shaders/` directory: the module's introduction,
then every public constant, pipeline override, module-scope variable, struct
and function with its declaration and contract. To change a page, edit the
shader's comments and run `rust-script scripts/build_docs.rs`.

| Module | What it provides |
| --- | --- |
| [`workgroup::context`](context.md) | Workgroup-size overrides, requirement checks, `WorkgroupContext`. |
| [`workgroup::arena`](arena.md) | A stack allocator over a workgroup array you declare. |
| [`workgroup::scratch`](scratch.md) | Two shared scratch buffers with built-in allocators. |
| [`workgroup::dispatch`](dispatch.md) | Dispatch sizing and item indexing for one-dimensional jobs. |

`workgroup::internal::integer` holds helpers the other modules use. It is not
part of the supported API.

Functions marked **collective** must be reached by every invocation of the
workgroup, in workgroup-uniform control flow, with the same arguments where
noted. They run in the compute stage only.
