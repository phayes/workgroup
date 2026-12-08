//! Host helpers for wgpu: limits checks, exhaustion-report readback and
//! subgroup setup. Requires the `wgpu` feature.

use crate::config::{ConfigError, WorkgroupConfig};
use std::{fmt, sync::mpsc};

/// Why a configuration does not fit a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimitError {
    /// The configuration itself is invalid.
    Config(ConfigError),
    /// One workgroup dimension exceeds the device's per-dimension limit.
    Dimension {
        /// `0` for X, `1` for Y, `2` for Z.
        axis: usize,
        /// The requested size along that axis.
        size: u32,
        /// The device's limit for that axis.
        max: u32,
    },
    /// The total invocations exceed `max_compute_invocations_per_workgroup`.
    Invocations {
        /// The requested total.
        total: u32,
        /// The device's limit.
        max: u32,
    },
    /// The workgroup storage exceeds `max_compute_workgroup_storage_size`.
    Storage {
        /// The bytes the caller said the shader needs.
        bytes: u64,
        /// The device's limit.
        max: u32,
    },
}

impl fmt::Display for LimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(error) => error.fmt(f),
            Self::Dimension { axis, size, max } => {
                let name = ["X", "Y", "Z"][*axis];
                write!(
                    f,
                    "workgroup size {size} along {name} exceeds the device limit {max}"
                )
            }
            Self::Invocations { total, max } => {
                write!(
                    f,
                    "{total} invocations per workgroup exceed the device limit {max}"
                )
            }
            Self::Storage { bytes, max } => {
                write!(
                    f,
                    "{bytes} bytes of workgroup storage exceed the device limit {max}"
                )
            }
        }
    }
}

impl std::error::Error for LimitError {}

impl From<ConfigError> for LimitError {
    fn from(error: ConfigError) -> Self {
        Self::Config(error)
    }
}

/// Checks that `config` and `storage_bytes` of workgroup storage fit `limits`:
/// each dimension, the invocations per workgroup, and the storage size.
///
/// `storage_bytes` is the shader's total workgroup storage: start from
/// [`WorkgroupConfig::scratch_storage_bytes`] and add the shader's other
/// workgroup variables, each rounded up to 16 bytes. Pass the limits of the
/// device you will create the pipeline on, which may be lower than its
/// adapter's.
pub fn check_limits(
    config: &WorkgroupConfig,
    storage_bytes: u64,
    limits: &::wgpu::Limits,
) -> Result<(), LimitError> {
    config.validate()?;

    // Each dimension, then the total.
    let maxima = [
        limits.max_compute_workgroup_size_x,
        limits.max_compute_workgroup_size_y,
        limits.max_compute_workgroup_size_z,
    ];
    for (axis, (size, max)) in config.dimensions().into_iter().zip(maxima).enumerate() {
        if size > max {
            return Err(LimitError::Dimension { axis, size, max });
        }
    }
    let total = config.total()?;
    if total > limits.max_compute_invocations_per_workgroup {
        return Err(LimitError::Invocations {
            total,
            max: limits.max_compute_invocations_per_workgroup,
        });
    }

    // Workgroup storage.
    if storage_bytes > u64::from(limits.max_compute_workgroup_storage_size) {
        return Err(LimitError::Storage {
            bytes: storage_bytes,
            max: limits.max_compute_workgroup_storage_size,
        });
    }
    Ok(())
}

/// Returns whether `adapter` supports the subgroup operations that the
/// `subgroups` WESL feature uses.
pub fn subgroups_supported(adapter: &::wgpu::Adapter) -> bool {
    adapter.features().contains(::wgpu::Features::SUBGROUP)
}

/// The device features to request for shaders linked with the `subgroups` WESL
/// feature set to `subgroups`: `SUBGROUP` when it is on, none otherwise.
pub fn required_features(subgroups: bool) -> ::wgpu::Features {
    match subgroups {
        true => ::wgpu::Features::SUBGROUP,
        false => ::wgpu::Features::empty(),
    }
}

/// Why exhaustion reports could not be read back.
#[derive(Debug)]
pub enum ReadError {
    /// Waiting for the submission failed.
    Poll(::wgpu::PollError),
    /// Mapping the readback buffer failed.
    Map(::wgpu::BufferAsyncError),
    /// The mapped range could not be viewed.
    View(::wgpu::MapRangeError),
    /// The map callback was dropped without running.
    Cancelled,
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Poll(error) => write!(f, "waiting for the submission failed: {error}"),
            Self::Map(error) => write!(f, "mapping the readback buffer failed: {error}"),
            Self::View(error) => write!(f, "viewing the mapped reports failed: {error}"),
            Self::Cancelled => write!(f, "the readback was cancelled before it completed"),
        }
    }
}

impl std::error::Error for ReadError {}

/// Storage and readback buffers for allocation-failure reports from the GPU.
///
/// Bind [`Self::buffer`] as
/// `var<storage, read_write> reports: array<atomic<u32>, N>`. Give each scratch
/// buffer or independently sized custom arena its own slot. Workgroups using
/// the same capacity and units can share a slot: `atomicMax` keeps the largest
/// reported shortfall. The shader's `*_report_exhaustion` helpers require the
/// `unrestricted_pointer_parameters` WESL feature.
///
/// For each attempt:
///
/// 1. Call [`Self::clear`] before the compute pass, on the same encoder.
/// 2. Have every workgroup report, including on allocation-failure paths.
/// 3. Call [`Self::copy_to_readback`] after the pass ends.
/// 4. Submit the commands, then call [`Self::read`] with that submission.
///
/// A zero slot means no nonzero allocation failure was reported. A nonzero
/// slot gives the shortfall in words for scratch buffers, or elements for a
/// custom arena. Discard results that depend on failed allocations and use
/// [`crate::exhaustion::next_capacity`] to choose a capacity for retrying.
/// Increasing capacity alone may not resolve pool fragmentation or block limits.
pub struct ExhaustionReports {
    reports: ::wgpu::Buffer,
    readback: ::wgpu::Buffer,
}

impl ExhaustionReports {
    /// Creates buffers for `slots` report slots.
    ///
    /// # Panics
    ///
    /// Panics if `slots` is zero.
    pub fn new(device: &::wgpu::Device, slots: u32) -> Self {
        assert!(slots > 0, "exhaustion reports need at least one slot");
        let size = u64::from(slots) * 4;
        let reports = device.create_buffer(&::wgpu::BufferDescriptor {
            label: Some("workgroup exhaustion reports"),
            size,
            usage: ::wgpu::BufferUsages::STORAGE
                | ::wgpu::BufferUsages::COPY_DST
                | ::wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&::wgpu::BufferDescriptor {
            label: Some("workgroup exhaustion readback"),
            size,
            usage: ::wgpu::BufferUsages::COPY_DST | ::wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self { reports, readback }
    }

    /// The storage buffer to bind for the shader's report slots.
    pub fn buffer(&self) -> &::wgpu::Buffer {
        &self.reports
    }

    /// Records a command that zeroes every slot. Call it before the compute
    /// pass of each attempt.
    pub fn clear(&self, encoder: &mut ::wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.reports, 0, None);
    }

    /// Records a copy of the slots into the readback buffer. Call it after the
    /// compute pass ends.
    pub fn copy_to_readback(&self, encoder: &mut ::wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.reports, 0, &self.readback, 0, None);
    }

    /// Waits for `submission`, the value `Queue::submit` returned for the
    /// commands containing [`Self::copy_to_readback`], then returns one
    /// shortfall per slot. `None` waits for the most recent submission.
    ///
    /// Blocks the calling thread. Not for use on the web, where `poll` cannot wait.
    pub fn read(
        &self,
        device: &::wgpu::Device,
        submission: Option<::wgpu::SubmissionIndex>,
    ) -> Result<Vec<u32>, ReadError> {
        // Map the readback buffer and wait for the submission.
        let (send, receive) = mpsc::channel();
        self.readback
            .map_async(::wgpu::MapMode::Read, .., move |result| {
                let _ = send.send(result);
            });
        device
            .poll(::wgpu::PollType::Wait {
                submission_index: submission,
                timeout: None,
            })
            .map_err(ReadError::Poll)?;
        receive
            .recv()
            .map_err(|_| ReadError::Cancelled)?
            .map_err(ReadError::Map)?;

        // Decode the little-endian words, then unmap for the next attempt.
        let words = {
            let bytes = self
                .readback
                .get_mapped_range(..)
                .map_err(ReadError::View)?;
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect()
        };
        self.readback.unmap();
        Ok(words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_reject_each_overrun() {
        let limits = ::wgpu::Limits::default();
        assert_eq!(
            check_limits(&WorkgroupConfig::linear(256), 2064, &limits),
            Ok(())
        );
        assert_eq!(
            check_limits(&WorkgroupConfig::linear(512), 0, &limits),
            Err(LimitError::Dimension {
                axis: 0,
                size: 512,
                max: 256
            })
        );
        assert_eq!(
            check_limits(&WorkgroupConfig::dims(1, 1, 128), 0, &limits),
            Err(LimitError::Dimension {
                axis: 2,
                size: 128,
                max: 64
            })
        );
        assert_eq!(
            check_limits(&WorkgroupConfig::dims(16, 32, 1), 0, &limits),
            Err(LimitError::Invocations {
                total: 512,
                max: 256
            })
        );
        assert_eq!(
            check_limits(&WorkgroupConfig::linear(64), 16385, &limits),
            Err(LimitError::Storage {
                bytes: 16385,
                max: 16384
            })
        );
        assert_eq!(
            check_limits(&WorkgroupConfig::linear(0), 0, &limits),
            Err(LimitError::Config(ConfigError::EmptyWorkgroup))
        );
    }

    #[test]
    fn subgroup_features_follow_flag() {
        assert_eq!(required_features(true), ::wgpu::Features::SUBGROUP);
        assert_eq!(required_features(false), ::wgpu::Features::empty());
    }
}
