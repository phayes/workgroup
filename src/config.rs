//! Workgroup and scratch configuration for one compute pipeline.
//!
//! A [`WorkgroupConfig`] holds the values the host supplies when it creates a
//! pipeline: the workgroup size, in one of the two modes that
//! `workgroup::context` supports, and optional capacities for the two scratch
//! pools in `workgroup::scratch`. It turns them into the pipeline constants the
//! linked shader expects and checks, before pipeline creation, the requirements
//! the shader would otherwise reject with a division-by-zero error.
//!
//! ```
//! use wesl::mangler::EscapeMangler;
//! use workgroup::config::WorkgroupConfig;
//!
//! let config = WorkgroupConfig::linear(128).with_scratch_words(1024);
//! config.validate()?;
//! let constants = config.pipeline_constants(&EscapeMangler)?;
//! assert_eq!(constants.len(), 2);
//! # Ok::<(), workgroup::config::ConfigError>(())
//! ```

use std::fmt;
use wesl::{Mangler, syntax::ModulePath};

/// The default atomic scratch capacity in 4-byte words, matching the shader's
/// `ATOMIC_SCRATCH_SIZE` default.
pub const DEFAULT_ATOMIC_SCRATCH_WORDS: u32 = 32;

/// Bytes of allocator state each scratch pool adds to workgroup storage.
pub const ARENA_METADATA_BYTES: u64 = 16;

/// How the entry point declares its workgroup size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkgroupSize {
    /// Scalar mode: `@workgroup_size(WORKGROUP_SIZE)` with this total.
    Linear(u32),
    /// Dimensional mode: `@workgroup_size(WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y,
    /// WORKGROUP_SIZE_Z)`. The shader derives `WORKGROUP_SIZE` as `x * y * z`.
    Dims {
        /// Invocations along X.
        x: u32,
        /// Invocations along Y.
        y: u32,
        /// Invocations along Z.
        z: u32,
    },
}

/// Pipeline-creation values for `workgroup::context` and `workgroup::scratch`.
///
/// Scratch capacities left as `None` keep the shader's defaults: four words
/// per invocation for the ordinary pool and
/// [`DEFAULT_ATOMIC_SCRATCH_WORDS`] for the atomic pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkgroupConfig {
    /// The workgroup size and the mode the entry point uses to declare it.
    pub size: WorkgroupSize,
    /// Ordinary scratch capacity (`SCRATCH_SIZE`) in 4-byte words, if overridden.
    pub scratch_words: Option<u32>,
    /// Atomic scratch capacity (`ATOMIC_SCRATCH_SIZE`) in 4-byte words, if overridden.
    pub atomic_scratch_words: Option<u32>,
}

/// Which scratch pools a linked shader keeps. Linking removes a pool the shader
/// never reaches, together with its override.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pools {
    /// The ordinary pool, `scratch`.
    pub ordinary: bool,
    /// The atomic pool, `atomic_scratch`.
    pub atomic: bool,
}

/// A configuration the shader would reject, or one whose values overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// The total number of invocations is zero.
    EmptyWorkgroup,
    /// `X * Y * Z`, or a scratch size derived from it, does not fit in a `u32`.
    Overflow,
    /// A library requires dimensional mode, but the configuration is scalar or
    /// has a zero X dimension.
    NotDimensional,
    /// A library requires a power-of-two total, and this total is not one.
    NotPowerOfTwo(u32),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyWorkgroup => write!(f, "the workgroup has no invocations"),
            Self::Overflow => write!(f, "the workgroup or scratch size does not fit in a u32"),
            Self::NotDimensional => write!(
                f,
                "dimensional configuration is required, with a nonzero WORKGROUP_SIZE_X"
            ),
            Self::NotPowerOfTwo(total) => {
                write!(
                    f,
                    "a power-of-two workgroup is required, but the total is {total}"
                )
            }
        }
    }
}

impl std::error::Error for ConfigError {}

impl WorkgroupConfig {
    /// A scalar-mode configuration with `total` invocations and default scratch sizes.
    pub fn linear(total: u32) -> Self {
        Self {
            size: WorkgroupSize::Linear(total),
            scratch_words: None,
            atomic_scratch_words: None,
        }
    }

    /// A dimensional-mode configuration with default scratch sizes.
    pub fn dims(x: u32, y: u32, z: u32) -> Self {
        Self {
            size: WorkgroupSize::Dims { x, y, z },
            scratch_words: None,
            atomic_scratch_words: None,
        }
    }

    /// Returns this configuration with the ordinary pool set to `words` 4-byte words.
    pub fn with_scratch_words(mut self, words: u32) -> Self {
        self.scratch_words = Some(words);
        self
    }

    /// Returns this configuration with the atomic pool set to `words` 4-byte words.
    pub fn with_atomic_scratch_words(mut self, words: u32) -> Self {
        self.atomic_scratch_words = Some(words);
        self
    }

    /// The workgroup's X, Y and Z sizes. Scalar mode gives `[total, 1, 1]`,
    /// which is what a scalar `@workgroup_size(WORKGROUP_SIZE)` declares.
    pub fn dimensions(&self) -> [u32; 3] {
        match self.size {
            WorkgroupSize::Linear(total) => [total, 1, 1],
            WorkgroupSize::Dims { x, y, z } => [x, y, z],
        }
    }

    /// The total number of invocations, `WORKGROUP_SIZE` in the shader.
    ///
    /// Fails with [`ConfigError::Overflow`] if `x * y * z` does not fit in a `u32`.
    /// A zero total is returned as is; [`Self::validate`] rejects it.
    pub fn total(&self) -> Result<u32, ConfigError> {
        let [x, y, z] = self.dimensions();
        x.checked_mul(y)
            .and_then(|xy| xy.checked_mul(z))
            .ok_or(ConfigError::Overflow)
    }

    /// Checks what every workgroup library requires: a positive total that fits
    /// in a `u32`. Matches the shader's `require_workgroup_config()`.
    pub fn validate(&self) -> Result<(), ConfigError> {
        match self.total()? {
            0 => Err(ConfigError::EmptyWorkgroup),
            _ => Ok(()),
        }
    }

    /// Checks for dimensional mode with a nonzero X, as the shader's
    /// `require_dimensional_config()` does, in addition to [`Self::validate`].
    pub fn require_dimensional(&self) -> Result<(), ConfigError> {
        self.validate()?;
        match self.size {
            WorkgroupSize::Dims { x, .. } if x > 0 => Ok(()),
            _ => Err(ConfigError::NotDimensional),
        }
    }

    /// Checks for a power-of-two total, as the shader's
    /// `require_power_of_two_workgroup()` does, in addition to [`Self::validate`].
    pub fn require_power_of_two(&self) -> Result<(), ConfigError> {
        self.validate()?;
        let total = self.total()?;
        match total.is_power_of_two() {
            true => Ok(()),
            false => Err(ConfigError::NotPowerOfTwo(total)),
        }
    }

    /// The ordinary pool's capacity in 4-byte words: the override if set,
    /// otherwise four words per invocation.
    ///
    /// Fails with [`ConfigError::Overflow`] if the default does not fit in a `u32`.
    pub fn effective_scratch_words(&self) -> Result<u32, ConfigError> {
        match self.scratch_words {
            Some(words) => Ok(words),
            None => self.total()?.checked_mul(4).ok_or(ConfigError::Overflow),
        }
    }

    /// The atomic pool's capacity in 4-byte words: the override if set,
    /// otherwise [`DEFAULT_ATOMIC_SCRATCH_WORDS`].
    pub fn effective_atomic_scratch_words(&self) -> u32 {
        self.atomic_scratch_words
            .unwrap_or(DEFAULT_ATOMIC_SCRATCH_WORDS)
    }

    /// The pipeline constants for this configuration, as `(name, value)` pairs
    /// for `wgpu::PipelineCompilationOptions::constants` or a similar API.
    ///
    /// Names are mangled with `mangler`, which must be the mangler used to link
    /// the shader (WESL's default is `wesl::mangler::EscapeMangler`).
    ///
    /// Scalar mode supplies `WORKGROUP_SIZE`; dimensional mode supplies
    /// `WORKGROUP_SIZE_X`, `_Y` and `_Z`. Scratch capacities are included only
    /// when set. Pipeline creation rejects a constant whose override the linked
    /// shader does not contain, and linking removes a scratch pool's override
    /// when the shader never reaches that pool. So set a scratch capacity only
    /// for pools the shader uses.
    ///
    /// Fails if [`Self::validate`] fails.
    pub fn pipeline_constants(
        &self,
        mangler: &impl Mangler,
    ) -> Result<Vec<(String, f64)>, ConfigError> {
        self.validate()?;
        let context = module_path("workgroup::context");
        let scratch = module_path("workgroup::scratch");

        // Workgroup size, in the mode the entry point declares.
        let mut constants = match self.size {
            WorkgroupSize::Linear(total) => {
                vec![(mangler.mangle(&context, "WORKGROUP_SIZE"), f64::from(total))]
            }
            WorkgroupSize::Dims { x, y, z } => vec![
                (mangler.mangle(&context, "WORKGROUP_SIZE_X"), f64::from(x)),
                (mangler.mangle(&context, "WORKGROUP_SIZE_Y"), f64::from(y)),
                (mangler.mangle(&context, "WORKGROUP_SIZE_Z"), f64::from(z)),
            ],
        };

        // Scratch capacities that were explicitly set.
        if let Some(words) = self.scratch_words {
            constants.push((mangler.mangle(&scratch, "SCRATCH_SIZE"), f64::from(words)));
        }
        if let Some(words) = self.atomic_scratch_words {
            constants.push((
                mangler.mangle(&scratch, "ATOMIC_SCRATCH_SIZE"),
                f64::from(words),
            ));
        }
        Ok(constants)
    }

    /// Workgroup storage in bytes used by the scratch pools in `pools`: each
    /// pool's array plus its [`ARENA_METADATA_BYTES`] of allocator state, with
    /// each variable rounded up to 16 bytes as devices count it.
    ///
    /// Add the shader's other workgroup variables before comparing the total
    /// with the device's `max_compute_workgroup_storage_size`.
    ///
    /// Fails with [`ConfigError::Overflow`] if the default ordinary capacity does
    /// not fit in a `u32`.
    pub fn scratch_storage_bytes(&self, pools: Pools) -> Result<u64, ConfigError> {
        let mut bytes = 0;
        if pools.ordinary {
            bytes +=
                round_up_16(u64::from(self.effective_scratch_words()?) * 4) + ARENA_METADATA_BYTES;
        }
        if pools.atomic {
            bytes += round_up_16(u64::from(self.effective_atomic_scratch_words()) * 4)
                + ARENA_METADATA_BYTES;
        }
        Ok(bytes)
    }
}

/// Parses one of this package's module paths, which are fixed and always valid.
fn module_path(path: &str) -> ModulePath {
    path.parse().expect("package module paths are valid")
}

/// Rounds `bytes` up to a multiple of 16.
fn round_up_16(bytes: u64) -> u64 {
    bytes.div_ceil(16) * 16
}

#[cfg(test)]
mod tests {
    use super::*;
    use wesl::mangler::EscapeMangler;

    #[test]
    fn totals_and_overflow() {
        assert_eq!(WorkgroupConfig::linear(256).total(), Ok(256));
        assert_eq!(WorkgroupConfig::dims(16, 8, 2).total(), Ok(256));
        assert_eq!(WorkgroupConfig::dims(16, 8, 2).dimensions(), [16, 8, 2]);
        assert_eq!(WorkgroupConfig::linear(7).dimensions(), [7, 1, 1]);
        assert_eq!(
            WorkgroupConfig::dims(65536, 65536, 1).total(),
            Err(ConfigError::Overflow)
        );
        assert_eq!(
            WorkgroupConfig::dims(65536, 65535, 1).total(),
            Ok(4294901760)
        );
    }

    #[test]
    fn requirements_match_shader_helpers() {
        assert_eq!(
            WorkgroupConfig::linear(0).validate(),
            Err(ConfigError::EmptyWorkgroup)
        );
        assert_eq!(
            WorkgroupConfig::dims(8, 0, 1).validate(),
            Err(ConfigError::EmptyWorkgroup)
        );
        assert_eq!(WorkgroupConfig::linear(1).validate(), Ok(()));

        assert_eq!(
            WorkgroupConfig::linear(64).require_dimensional(),
            Err(ConfigError::NotDimensional)
        );
        assert_eq!(WorkgroupConfig::dims(8, 8, 1).require_dimensional(), Ok(()));
        assert_eq!(
            WorkgroupConfig::dims(0, 8, 1).require_dimensional(),
            Err(ConfigError::EmptyWorkgroup)
        );

        assert_eq!(WorkgroupConfig::linear(64).require_power_of_two(), Ok(()));
        assert_eq!(
            WorkgroupConfig::dims(16, 8, 1).require_power_of_two(),
            Ok(())
        );
        assert_eq!(
            WorkgroupConfig::linear(96).require_power_of_two(),
            Err(ConfigError::NotPowerOfTwo(96))
        );
        assert_eq!(
            WorkgroupConfig::dims(3, 1, 1).require_power_of_two(),
            Err(ConfigError::NotPowerOfTwo(3))
        );
    }

    #[test]
    fn scratch_defaults_and_overrides() {
        let config = WorkgroupConfig::linear(128);
        assert_eq!(config.effective_scratch_words(), Ok(512));
        assert_eq!(config.effective_atomic_scratch_words(), 32);
        let config = config.with_scratch_words(100).with_atomic_scratch_words(7);
        assert_eq!(config.effective_scratch_words(), Ok(100));
        assert_eq!(config.effective_atomic_scratch_words(), 7);
        assert_eq!(
            WorkgroupConfig::linear(1 << 30).effective_scratch_words(),
            Err(ConfigError::Overflow)
        );
    }

    #[test]
    fn constants_use_linked_names() {
        let scalar = WorkgroupConfig::linear(128)
            .pipeline_constants(&EscapeMangler)
            .unwrap();
        assert_eq!(
            scalar,
            vec![("workgroup_context__1WORKGROUP_SIZE".to_owned(), 128.0)]
        );

        let dims = WorkgroupConfig::dims(16, 8, 1)
            .with_scratch_words(1024)
            .with_atomic_scratch_words(64)
            .pipeline_constants(&EscapeMangler)
            .unwrap();
        assert_eq!(
            dims,
            vec![
                ("workgroup_context__2WORKGROUP_SIZE_X".to_owned(), 16.0),
                ("workgroup_context__2WORKGROUP_SIZE_Y".to_owned(), 8.0),
                ("workgroup_context__2WORKGROUP_SIZE_Z".to_owned(), 1.0),
                ("workgroup_scratch__1SCRATCH_SIZE".to_owned(), 1024.0),
                ("workgroup_scratch__2ATOMIC_SCRATCH_SIZE".to_owned(), 64.0),
            ]
        );
        assert_eq!(
            WorkgroupConfig::linear(0).pipeline_constants(&EscapeMangler),
            Err(ConfigError::EmptyWorkgroup)
        );
    }

    #[test]
    fn storage_counts_arrays_and_metadata() {
        let config = WorkgroupConfig::linear(128);
        let none = Pools::default();
        let ordinary = Pools {
            ordinary: true,
            atomic: false,
        };
        let both = Pools {
            ordinary: true,
            atomic: true,
        };
        assert_eq!(config.scratch_storage_bytes(none), Ok(0));
        // 512 words = 2048 bytes, plus 16 bytes of arena state.
        assert_eq!(config.scratch_storage_bytes(ordinary), Ok(2064));
        // Plus 32 atomic words = 128 bytes and their 16 bytes of state.
        assert_eq!(config.scratch_storage_bytes(both), Ok(2208));
        // 3 words = 12 bytes, rounded up to 16.
        let odd = WorkgroupConfig::linear(1).with_scratch_words(3);
        assert_eq!(odd.scratch_storage_bytes(ordinary), Ok(32));
    }
}
