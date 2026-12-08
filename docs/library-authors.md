# Writing libraries on the scratch pools

A library can borrow temporary regions from `workgroup::scratch` instead of
declaring its own workgroup arrays. Its callers then size one shared buffer
for the whole shader, and sequential calls to different libraries reuse the
same memory. This page lists the rules a library must follow to share the
pools safely.

## Choose a pool and document the capacity

- `scratch` holds ordinary `u32` words, sized by `SCRATCH_SIZE` (default
  `4 * WORKGROUP_SIZE`).
- `atomic_scratch` holds `atomic<u32>` words, sized by `ATOMIC_SCRATCH_SIZE`
  (default 32).

Store other types through bitcasts. To avoid a known Apple Silicon compiler
defect with two-word workgroup exchanges, store vector components in
consecutive scalar words rather than declaring `vec2` workgroup arrays.

Document the **free** capacity each public function needs, including what
nested calls need. Sequential phases reuse capacity; live regions that overlap
add together. Small algorithm-local variables, such as counters and
publication slots, may stay in the library's own module; list them in its
resource contract.

## Acquire, borrow and release

`scratch_acquire(length, ctx)` and `atomic_scratch_acquire(length, ctx)`
reserve a region and return a workgroup-uniform offset. A zero-length request
or one that does not fit returns `ARENA_EXHAUSTED` without changing existing
claims.

- Every invocation must call acquire and release with the same arguments, in
  workgroup-uniform control flow, passing the entry point's `ctx` unchanged.
- Release successful claims in reverse acquisition order. Each acquire and
  release uses two workgroup barriers.
- Region contents are uninitialized when acquired.
- After a failed acquisition, take a uniform path that neither indexes nor
  releases the failed region. Results computed without the region must be
  discarded; the shortfall the allocator recorded tells the caller so. Callers
  check `scratch_max_missing(ctx)` before using results.

A caller can keep a region live across calls to your library; your function
allocates after it. Helpers that work on the same operation can borrow their
caller's region by offset instead of allocating again. A borrower must finish
before the owner releases the region.

For counters that must persist across several calls, accept a pointer to a
caller-owned atomic array (which may itself be a region of `atomic_scratch`)
and let the caller acquire and release it. `workgroup::arena` offers the same
allocator over arrays the caller declares.

## Synchronize access and reuse

1. Initialize every word before it is read.
2. Separate writes and reads by different invocations with workgroup barriers.
3. Protect a phase's last reads before another phase overwrites the region.
4. Finish every invocation's accesses before releasing a region. Release
   synchronizes workgroup memory, not storage-buffer writes.

Use `workgroupUniformLoad` for a published value that controls a branch or
loop containing barriers; ordinary loads do not make a value
workgroup-uniform. Keep allocation and release outside divergent branches, and
balance every early return.

Test repeated calls, nonzero offsets (a live parent region), exhaustion, and
that a caller's live region survives your function.
