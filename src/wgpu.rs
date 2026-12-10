//! Read GPU reports of failed allocations so your application can retry with
//! more scratch memory. Enable the `wgpu` Cargo feature to use this module.
//!
//! [`ExhaustionReports`] manages the buffers used to collect these reports and
//! read them back to the CPU. [`enable_subgroups`] configures WESL compilation
//! to use subgroup features when they are enabled on your device.

use std::{fmt, sync::mpsc};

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

/// Reports how much extra memory GPU allocations needed when they failed.
///
/// `N` is the number of report slots, chosen at compile time. Calling
/// [`Self::new`] with `N = 0` is a compile error.
///
/// Each slot tracks a scratch buffer or custom arena (a region of memory
/// managed by an allocator). Bind [`Self::buffer`] in your shader as
/// `var<storage, read_write> reports: array<atomic<u32>, N>`, with the same
/// slot count. Workgroups can share a slot if their buffers have the same
/// capacity and measure allocations in the same units.
///
/// wgpu 31.0.1 rejects shaders that call the `*_report_exhaustion` helpers.
/// See [toolchain support] before using these helpers to write reports.
///
/// [toolchain support]:
/// https://phayes.github.io/workgroup/compatibility.html#pointer-parameters
///
/// For each attempt:
///
/// 1. Call [`Self::clear`] before the compute pass, on the same encoder.
/// 2. Run the compute pass and have every workgroup report, even if an allocation fails.
/// 3. Call [`Self::copy_to_readback`] after the pass ends.
/// 4. Submit the commands, then call [`Self::read`] with that submission.
///
/// [`Self::read`] returns a `[u32; N]` array in the shader's slot order. You can
/// assign a name to each slot's value by destructuring the array:
///
/// ```ignore
/// let reports = ExhaustionReports::<2>::new(&device);
/// // Clear the slots, run the compute pass, and copy the reports as described above.
/// let submission = queue.submit([encoder.finish()]);
/// let [scratch_missing, atomic_missing] = reports.read(&device, submission)?;
/// ```
///
/// Each value is the largest shortfall reported to that slot.
/// A shortfall is the number of extra four-byte words a scratch
/// buffer needed, or extra elements a custom arena needed. Zero means no failed
/// request for memory was reported. The values cover allocations the shader
/// attempted and reported.
///
/// Discard results that depend on failed allocations. For a retry, increase each
/// affected buffer or arena's capacity by at least its reported shortfall,
/// staying within device limits. For example, a capacity of 7 words and a
/// shortfall of 3 suggests at least 10 words. You may need to retry again if a
/// failure caused the shader to skip later allocations. Adding memory may not
/// help if free space is split into pieces too small for an allocation, or if
/// the pool has reached its limit on the number of blocks.
pub struct ExhaustionReports<const N: usize> {
    reports: ::wgpu::Buffer,
    readback: ::wgpu::Buffer,
}

impl<const N: usize> ExhaustionReports<N> {
    /// Creates the buffers needed to collect and read back the reports on `device`.
    pub fn new(device: &::wgpu::Device) -> Self {
        const { assert!(N > 0, "exhaustion reports need at least one slot") };
        let size = N as u64 * 4;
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

    /// Waits for the GPU and reads the copied reports into an array.
    ///
    /// Pass the value returned by `Queue::submit` for the commands containing
    /// [`Self::copy_to_readback`], or `None` to wait for the most recent
    /// submission. This blocks the calling thread and requires a native target.
    pub fn read(
        &self,
        device: &::wgpu::Device,
        submission: Option<::wgpu::SubmissionIndex>,
    ) -> Result<[u32; N], ReadError> {
        // Always unmap after the read attempt, including on error, so the
        // buffer is available for the next GPU copy.
        let shortfalls = self.map_and_decode(device, submission);
        self.readback.unmap();
        shortfalls
    }

    /// Makes the readback bytes accessible to the CPU, waits for the submitted
    /// work, and decodes the report slots. The caller must unmap afterward,
    /// including when an error leaves a mapping pending.
    fn map_and_decode(
        &self,
        device: &::wgpu::Device,
        submission: Option<::wgpu::SubmissionIndex>,
    ) -> Result<[u32; N], ReadError> {
        // Request CPU access, then drive GPU completion and the map callback
        // before accessing the buffer's bytes.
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

        // Decode the N slots in order, reading each group of four bytes as a
        // little-endian u32.
        let bytes = self
            .readback
            .get_mapped_range(..)
            .map_err(ReadError::View)?;
        let (slots, _) = bytes.as_chunks::<4>();
        Ok(std::array::from_fn(|slot| u32::from_le_bytes(slots[slot])))
    }
}

/// Configures the WESL `subgroups` feature for shaders used on `device`.
/// Subgroups are groups of shader invocations that can cooperate within a
/// workgroup. Enabling it can unlock performance improvements for certain
/// functions.
///
/// Pass the compilation `options` you will use to link shaders for `device`.
/// Sets [`SUBGROUPS_FEATURE`](crate::SUBGROUPS_FEATURE) to `true` if the device
/// was created with `wgpu::Features::SUBGROUP`. Hardware support alone is not
/// enough: the feature must be enabled when creating the device.
pub fn enable_subgroups(options: &mut wesl::CompileOptions, device: &::wgpu::Device) {
    let enabled = device.features().contains(::wgpu::Features::SUBGROUP);
    options.features.set(crate::SUBGROUPS_FEATURE, enabled);
}
