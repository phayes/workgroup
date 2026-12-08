# `workgroup::scratch`

Two shared workgroup buffers that an application and its libraries borrow
from, each with its own [arena](arena.md)-style allocator that starts empty
in every workgroup. See [built-in scratch buffers](../integration.md#built-in-scratch-buffers)
and [writing libraries on the scratch pools](../library-authors.md).

## Pipeline overrides

| Override | Default | Meaning |
| --- | --- | --- |
| `SCRATCH_SIZE` | `4 * WORKGROUP_SIZE` | Ordinary pool capacity in 4-byte words. |
| `ATOMIC_SCRATCH_SIZE` | `32` | Atomic pool capacity in 4-byte words. |

Linking removes a pool the shader never reaches, along with its override.

## Buffers

| Variable | Type |
| --- | --- |
| `scratch` | `array<u32, SCRATCH_SIZE>` |
| `atomic_scratch` | `array<atomic<u32>, ATOMIC_SCRATCH_SIZE>` |

Access them only inside a live acquired region.

## Functions

Each function exists for both pools: the `atomic_` versions use the atomic
pool. All are collective.

| Function | Meaning |
| --- | --- |
| `scratch_acquire(length, ctx)` | Reserves `length` words; returns the first offset or `ARENA_EXHAUSTED`. |
| `scratch_release(first, ctx)` | Releases the most recent successful claim. |
| `scratch_max_missing(ctx)` | The pool's largest shortfall so far in this workgroup, in words. Workgroup-uniform. |
| `scratch_report_exhaustion(destination, ctx)` | Merges that shortfall into a storage `atomic<u32>`. Needs `unrestricted_pointer_parameters`. |

The `@scratch bits` or `@scratch atomic` tag on each function names the pool it
uses.
