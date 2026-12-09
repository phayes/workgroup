//! Read GPU reports of failed allocations so your application can retry with
//! more scratch memory. Enable the `wgpu` Cargo feature to use this module.
//!
//! [`ExhaustionReports`] manages the buffers used to collect these reports and
//! read them back to the CPU.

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

/// Collects allocation-failure reports from the GPU and reads them back to the CPU.
///
/// Bind [`Self::buffer`] as
/// `var<storage, read_write> reports: array<atomic<u32>, N>`, where `N` is the
/// number of slots passed to [`Self::new`]. Give each scratch buffer or custom
/// arena (a region of memory managed by an allocator) its own slot. Workgroups
/// using the same capacity and units can share a slot; it keeps the largest
/// reported shortfall, rather than adding the reports together. The shader's
/// `*_report_exhaustion` helpers require the `unrestricted_pointer_parameters`
/// WESL feature.
///
/// For each attempt:
///
/// 1. Call [`Self::clear`] before the compute pass, on the same encoder.
/// 2. Have every workgroup report, including when an allocation fails.
/// 3. Call [`Self::copy_to_readback`] after the pass ends.
/// 4. Submit the commands, then call [`Self::read`] with that submission.
///
/// Each returned value is the largest reported shortfall: how many more
/// four-byte words a scratch buffer needed, or how many more elements a custom
/// arena needed. Zero means no failed nonzero request was reported; it does not
/// account for allocations the shader skipped or chose not to report.
///
/// Discard results that depend on failed allocations. For a retry, increase each
/// affected capacity by at least its reported shortfall, staying within device
/// limits. For example, a capacity of 7 words and a shortfall of 3 suggests at
/// least 10 words. Another retry may still be needed if failures caused the
/// shader to skip later allocations. More capacity also may not help when free
/// space is split into unusable pieces or the pool's block limit is reached.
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

    /// Waits for the GPU and returns the reports in slot order.
    ///
    /// Pass the value returned by `Queue::submit` for the commands containing
    /// [`Self::copy_to_readback`]. `None` waits for the most recent submission.
    /// This blocks the calling thread and is not supported on the web, where
    /// device polling cannot wait for completion.
    ///
    /// The readback buffer is released for reuse on both success and error.
    pub fn read(
        &self,
        device: &::wgpu::Device,
        submission: Option<::wgpu::SubmissionIndex>,
    ) -> Result<Vec<u32>, ReadError> {
        // Always unmap after the read attempt, including on error, so the
        // buffer is available for the next GPU copy.
        let words = self.map_and_decode(device, submission);
        self.readback.unmap();
        words
    }

    /// Makes the readback bytes accessible to the CPU, waits for the submitted
    /// work, and decodes the report slots. The caller must unmap afterward,
    /// including when an error leaves a mapping pending.
    fn map_and_decode(
        &self,
        device: &::wgpu::Device,
        submission: Option<::wgpu::SubmissionIndex>,
    ) -> Result<Vec<u32>, ReadError> {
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

        // Each report slot is one little-endian u32.
        let bytes = self
            .readback
            .get_mapped_range(..)
            .map_err(ReadError::View)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect())
    }
}
