//! Host-side tests that link shaders against the `workgroup` package.
//! Shader behaviour itself is tested by the `*.test.wesl` files in `shaders/`.

#[cfg(feature = "wgpu")]
mod exhaustion_gpu;
mod overrides;
#[cfg(feature = "wgpu")]
mod subgroups_gpu;
