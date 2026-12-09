# Shader modules

Use these pages to look up declarations, defaults, and call requirements.
For worked examples, start with [workgroup size and context](../integration.md)
and [shared scratch memory](../scratch-memory.md).

- [`context`](context.md) contains workgroup-size overrides, configuration
  checks, and `WorkgroupContext`.
- [`scratch`](scratch.md) provides shared ordinary and atomic buffers, their
  allocators, and allocation-failure reports.
- [`arena`](arena.md) provides a two-ended allocator for workgroup arrays you
  own: a stack end for nested temporary regions and a pool end for regions
  released in any order.

All paths begin with `workgroup::`. Register one package instance so the
application and its libraries use the same configuration and scratch buffers.
