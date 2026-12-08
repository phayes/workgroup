# Known issues

## Naga Metal workgroup initialization name collision

**Platforms:** Naga 30.0.2 and the pinned Naga commit `2227b0f` (MSL backend).
Reproduced on Apple M1 Max, macOS 26.7.3.

**Status:** open.

A compute entry point that takes `WorkgroupContext` can fail Metal
compilation if another function has a parameter named `index`. Naga renames
the flattened `local_invocation_index` parameter but uses the old name when it
initializes workgroup memory, so Metal reports an undeclared identifier
`index`. The WGSL itself is valid.

**Workaround:** rename the colliding parameter in your helper, for example to
`slot`. Nibe's
[write-up](https://github.com/phayes/nibe/tree/master/docs/dev/issues/naga-msl-workgroup-init-name)
has a standalone reproducer.

## Unsigned division of large constants on Apple Silicon

**Platforms:** Metal on Apple Silicon. Observed on an Apple M1 Max with macOS
26.5.2 and 26.7.3.

**Status:** open in Apple's shader compiler. This package works around it;
your own shader code is still affected.

Apple's Metal compiler can return a wrong result for `u32` division (`/`) or
remainder (`%`) when the dividend is a constant the compiler can see, from
`4294967168` upward, and the divisor is known only at run time. For example,
`4294967291u / d` with `d == 1u` has returned `4294967294`. A constant reaches
a function when a caller passes a literal and the call is inlined.

**In this package:** `dispatch_size_1d` divides through an internal helper
that halves the dividend first, so it never divides a value of 2^31 or more.
Without the workaround, `dispatch_size_1d(4294967168u, 1u, 7u)` returned
`(7, 7, 87652394)` instead of `(7, 7, 87652392)`.

**In your code:** avoid constant dividends of `4294967168` or more with
run-time divisors, or add a zero the shader reads at run time, such as one
from a uniform buffer, to the dividend. Nibe's
[investigation](https://github.com/phayes/nibe/tree/master/docs/dev/issues/metal-u32-divmod)
has the reproductions and probe results.
