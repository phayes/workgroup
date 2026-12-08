# `workgroup::arena`

A stack allocator over a workgroup array that you declare. Acquire a region,
use it, then release it, most recent first. Nested calls can acquire their own
regions while their caller's regions stay live. The built-in
[scratch pools](scratch.md) use the same allocator.

The functions that take an `Arena` pointer need the
`unrestricted_pointer_parameters` WESL feature.

## Items

| Item | Kind | Meaning |
| --- | --- | --- |
| `ARENA_EXHAUSTED` | constant | `0xffffffff`, returned by a failed or zero-length acquisition. |
| `Arena` | struct | Allocator state (16 bytes). Declare one in workgroup memory; do not touch its fields. |
| `BufferSlice` | struct | A `(first, length)` pair describing a region, for passing to helpers. |
| `arena_init(arena, capacity, ctx)` | collective | Empties the arena and sets its capacity in backing-array elements. Resets the exhaustion record. |
| `arena_acquire(arena, length, ctx)` | collective | Reserves `length` elements; returns the first index or `ARENA_EXHAUSTED`. The result is workgroup-uniform. |
| `arena_release(arena, first, ctx)` | collective | Releases the most recent successful claim. |
| `arena_max_missing(arena, ctx)` | collective | The largest shortfall of a failed nonzero request since `arena_init`. |
| `arena_report_exhaustion(arena, destination, ctx)` | collective | Merges that shortfall into a storage `atomic<u32>` with `atomicMax`. |

## Rules

- Every invocation calls `arena_init`, `arena_acquire` and `arena_release` in
  the same order, in workgroup-uniform control flow, with the same arguments.
- Capacity and lengths count elements of the backing array; no padding is
  added. Keep the `Arena` itself outside the managed array.
- Acquired contents are unspecified. Synchronize accesses within a region
  yourself; release synchronizes workgroup memory before reuse.
- The allocator does not check ownership, release order, or accesses to the
  backing array.
- Reinitialize only after every claim has been released. Report exhaustion
  before reinitializing.
