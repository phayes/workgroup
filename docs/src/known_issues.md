# Troubleshooting

Start with the symptom below. Compiler-specific notes describe the versions
and platforms where each problem was reproduced.

## Division by zero during pipeline creation

A workgroup requirement may have failed. Check that you supplied a positive
total, or positive dimensions for a dimensional entry point. If a function
requires a power-of-two total, a size such as 96 will fail even though it is
a valid size for other shaders.

The shader's requirement checks use division by zero to reject incompatible
pipeline constants. In Rust, call `WorkgroupConfig::validate()` and the
relevant `require_*` methods before pipeline creation for a readable error.
See [workgroup requirements](integration.md#workgroup-requirements).

## An override name is unknown

Use the name in the linked WGSL. Rust's default `EscapeMangler` renames
imported overrides even when they are publicly imported. `pipeline_constants`
constructs those names for you when given the same mangler as the compiler.

Also check whether the shader uses the corresponding scratch buffer. Linking
can remove an unused buffer and its size override; omit that capacity from the
host configuration. See [pipeline constants](integration.md#pipeline-constants-on-the-host).

## A nonzero scratch report

At least one nonzero allocation did not fit. Discard the attempt's results,
increase the relevant capacity within device limits, and restore modified
input state before retrying. A report gives the additional words needed by a
failed allocation. See [allocation failures and retries](exhaustion.md).

## JavaScript linking fails at `public`

The book's recorded test with `wesl` 0.7.31 rejected this package's visibility
qualifiers. The [browser example](js-ts-applications.md) is blocked at shader
linking with that version even if TypeScript checking and bundling succeed.
It requires a linker that supports the package's syntax.

## Metal reports an undeclared `index`

This was reproduced with Naga 30.0.2 and the pinned Naga commit `2227b0f`
(MSL backend), on an Apple M1 Max running macOS 26.7.3.

A compute entry point taking `WorkgroupContext` can fail Metal compilation
when another function has a parameter named `index`. Naga renames the
flattened `local_invocation_index` parameter, then uses the old name when
initializing workgroup memory. The WGSL is valid, but Metal sees an undeclared
identifier.

Rename the colliding helper parameter, for example to `slot`. Nibe's
[issue write-up](https://github.com/phayes/nibe/tree/master/docs/dev/issues/naga-msl-workgroup-init-name)
contains a standalone reproducer. This repository records the issue as open.
