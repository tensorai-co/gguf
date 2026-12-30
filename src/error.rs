use std::{
    fmt, io,
    path::{Path, PathBuf},
    str::Utf8Error,
};

use crate::{Dtype, ValueType};

/// A `Result` whose error is [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Everything that can go wrong while reading or writing a GGUF file.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The file ended before a required field could be read.
    UnexpectedEof,
    /// The first 4 bytes are not `"GGUF"`.
    InvalidMagic([u8; 4]),
    /// The file was written with the opposite byte order.
    UnsupportedEndianness {
        /// The raw version field as read in little-endian.
        raw_version: u32,
    },
    /// The GGUF format version is not supported (only versions 2 and 3 are supported).
    UnsupportedVersion(u32),
    /// A header count or length exceeds the allowed bound or the remaining bytes.
    LimitExceeded {
        /// What exceeded the limit.
        what: &'static str,
        /// The declared value.
        len: u64,
        /// The maximum allowed value.
        limit: u64,
    },
    /// A metadata key or tensor name is invalid.
    InvalidKey {
        /// The offending key or name.
        key: String,
        /// Why it is invalid.
        reason: &'static str,
    },
    /// Two metadata entries have the same key.
    DuplicateKey {
        /// The duplicated key.
        key: String,
    },
    /// A metadata value type ID is outside `0..=12`.
    InvalidValueType(u32),
    /// A boolean byte was neither `0` nor `1`.
    InvalidBool(u8),
    /// A nested array was encountered where not allowed, or nesting exceeded the depth limit.
    NestedArray {
        /// The metadata key containing the array.
        key: String,
    },
    /// A string is not valid UTF-8.
    InvalidUtf8(Utf8Error),
    /// `general.alignment` has the wrong type or an invalid value.
    InvalidAlignment {
        /// Why the alignment is invalid.
        reason: String,
    },
    /// A tensor's `ggml_type` ID is unknown or removed.
    UnknownDtypeId {
        /// The tensor name.
        tensor: String,
        /// The numeric ID from the file.
        id: u32,
    },
    /// A tensor's dtype, dimensions, or byte range are invalid.
    Layout {
        /// The tensor's name, if known.
        tensor: Option<String>,
        /// What is wrong.
        source: LayoutError,
    },
    /// Padding bytes between the header and tensor data were not all zero.
    NonZeroPadding,
    /// Two tensors have the same name.
    DuplicateTensor {
        /// The duplicated tensor name.
        name: String,
    },
    /// There is no tensor with this name.
    TensorNotFound {
        /// The requested tensor name.
        name: String,
    },
    /// The tensor holds a different dtype from the one requested.
    DtypeMismatch {
        /// The dtype of the requested Rust type.
        requested: Dtype,
        /// The dtype of the tensor.
        actual: Dtype,
    },
    /// A metadata value had a different type than expected.
    ValueTypeMismatch {
        /// The metadata key.
        key: String,
        /// The expected type.
        expected: ValueType,
        /// The actual type.
        actual: ValueType,
    },
    /// The buffer passed to `read_into` is not exactly as long as the tensor.
    BufferLength {
        /// The tensor's length in bytes.
        expected: u64,
        /// The buffer's length in bytes.
        actual: u64,
    },
    /// A multi-shard GGUF model is incomplete or inconsistent.
    Split(SplitError),
    /// Reading or writing failed.
    Io(io::Error),
    /// Any of the other errors, annotated with the file it happened in.
    InFile {
        /// The file.
        path: PathBuf,
        /// What went wrong.
        source: Box<Error>,
    },
}

/// Why a tensor's dtype, dimensions, or byte range do not fit together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LayoutError {
    /// A tensor has more than 4 dimensions (`GGML_MAX_DIMS`).
    TooManyDimensions {
        /// The declared dimension count.
        n_dims: u32,
    },
    /// A dimension exceeds `i64::MAX`.
    DimensionTooLarge {
        /// The offending dimension.
        dim: u64,
    },
    /// The innermost dimension is not a multiple of the dtype's block size.
    BlockMultiple {
        /// The innermost dimension (`dimensions[0]`).
        dim: u64,
        /// The required block size (`dtype.block_elements()`).
        block: u64,
    },
    /// Size or offset arithmetic overflowed `u64` or `usize`.
    SizeOverflow,
    /// A tensor offset is not aligned to the file's alignment.
    UnalignedOffset {
        /// The tensor's offset relative to `data_start`.
        offset: u64,
        /// The required alignment.
        alignment: u64,
    },
    /// Tensor offsets are not sequential, or two tensors overlap.
    Offsets,
    /// A tensor extends past the end of the file or buffer.
    PastEnd {
        /// End of the tensor from the start of the file.
        end: u64,
        /// Total length of the file or buffer.
        file_len: u64,
    },
    /// The data slice length does not match what the dtype and dimensions require.
    ByteLength {
        /// Expected byte length.
        expected: u64,
        /// Actual byte length.
        actual: u64,
    },
}

/// Why a split GGUF checkpoint cannot be opened or written.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SplitError {
    /// The directory contains no `.gguf` files.
    NoFiles,
    /// The directory contains multiple unrelated `.gguf` models.
    AmbiguousDirectory {
        /// Number of distinct `.gguf` files or sets found.
        count: usize,
    },
    /// A shard filename is missing from the expected `1..=count` sequence.
    MissingShard {
        /// Expected sibling filename.
        file: String,
    },
    /// A shard's `split.*` metadata disagrees with its filename or siblings.
    MetadataMismatch {
        /// Description of the mismatch.
        detail: String,
    },
    /// A split prefix is empty or contains path separators.
    UnsafeName {
        /// The offending name.
        name: String,
    },
    /// `max_shard_bytes` is zero or too small for a single tensor's header and data.
    InvalidShardSize {
        /// Requested maximum shard size.
        max_shard_bytes: u64,
    },
}

impl Error {
    /// The underlying error, unwrapping any [`Error::InFile`] wrapper.
    pub fn inner(&self) -> &Error {
        match self {
            Error::InFile { source, .. } => source.inner(),
            other => other,
        }
    }

    pub(crate) fn layout(tensor: impl Into<Option<String>>, source: LayoutError) -> Self {
        Error::Layout {
            tensor: tensor.into(),
            source,
        }
    }

    pub(crate) fn in_file(self, path: &Path) -> Self {
        match self {
            Error::InFile { .. } => self,
            other => Error::InFile {
                path: path.to_path_buf(),
                source: Box::new(other),
            },
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnexpectedEof => f.write_str("unexpected end of GGUF file"),
            Error::InvalidMagic(bytes) => {
                write!(f, "invalid magic {bytes:02x?}, expected `GGUF`")
            }
            Error::UnsupportedEndianness { raw_version } => write!(
                f,
                "unsupported GGUF endianness (version field read as 0x{raw_version:08x})"
            ),
            Error::UnsupportedVersion(version) => {
                write!(f, "unsupported GGUF version {version} (expected 2 or 3)")
            }
            Error::LimitExceeded { what, len, limit } => {
                write!(f, "{what} of {len} exceeds limit of {limit}")
            }
            Error::InvalidKey { key, reason } => write!(f, "invalid key `{key}`: {reason}"),
            Error::DuplicateKey { key } => write!(f, "duplicate metadata key `{key}`"),
            Error::InvalidValueType(id) => write!(f, "unknown GGUF metadata value type {id}"),
            Error::InvalidBool(value) => write!(
                f,
                "invalid boolean byte {value} (`Conformance::Reference` allows any non-zero byte)"
            ),
            Error::NestedArray { key } => {
                write!(f, "metadata key `{key}` contains a disallowed nested array")
            }
            Error::InvalidUtf8(error) => write!(f, "invalid UTF-8 string: {error}"),
            Error::InvalidAlignment { reason } => write!(f, "invalid alignment: {reason}"),
            Error::UnknownDtypeId { tensor, id } => {
                write!(f, "tensor `{tensor}` has unknown or removed ggml_type {id}")
            }
            Error::Layout {
                tensor: Some(name),
                source,
            } => write!(f, "tensor `{name}`: {source}"),
            Error::Layout {
                tensor: None,
                source,
            } => write!(f, "tensor: {source}"),
            Error::NonZeroPadding => f.write_str(
                "header padding contains non-zero bytes \
                 (`Conformance::Reference` skips padding bytes)",
            ),
            Error::DuplicateTensor { name } => write!(f, "duplicate tensor `{name}`"),
            Error::TensorNotFound { name } => write!(f, "no tensor named `{name}`"),
            Error::DtypeMismatch { requested, actual } => {
                write!(f, "asked for {requested} values but tensor holds {actual}")
            }
            Error::ValueTypeMismatch {
                key,
                expected,
                actual,
            } => write!(
                f,
                "metadata `{key}` has type {actual:?}, expected {expected:?}"
            ),
            Error::BufferLength { expected, actual } => {
                write!(f, "tensor is {expected} bytes but the buffer is {actual}")
            }
            Error::Split(error) => write!(f, "invalid split GGUF: {error}"),
            Error::Io(error) => error.fmt(f),
            Error::InFile { path, source } => write!(f, "{}: {source}", path.display()),
        }
    }
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LayoutError::TooManyDimensions { n_dims } => {
                write!(f, "{n_dims} dimensions exceeds the maximum of 4")
            }
            LayoutError::DimensionTooLarge { dim } => {
                write!(f, "dimension {dim} exceeds i64::MAX")
            }
            LayoutError::BlockMultiple { dim, block } => {
                write!(
                    f,
                    "innermost dimension {dim} is not a multiple of block size {block}"
                )
            }
            LayoutError::SizeOverflow => f.write_str("size or offset arithmetic overflowed"),
            LayoutError::UnalignedOffset { offset, alignment } => {
                write!(f, "offset {offset} is not aligned to {alignment}")
            }
            LayoutError::Offsets => f.write_str("tensor offsets overlap or are not sequential"),
            LayoutError::PastEnd { end, file_len } => {
                write!(f, "tensor ends at byte {end}, past file length {file_len}")
            }
            LayoutError::ByteLength { expected, actual } => {
                write!(
                    f,
                    "dtype and dimensions need {expected} bytes, got {actual}"
                )
            }
        }
    }
}

impl fmt::Display for SplitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SplitError::NoFiles => f.write_str("directory contains no .gguf files"),
            SplitError::AmbiguousDirectory { count } => write!(
                f,
                "directory contains {count} unrelated .gguf files; open one explicitly"
            ),
            SplitError::MissingShard { file } => write!(f, "missing shard `{file}`"),
            SplitError::MetadataMismatch { detail } => f.write_str(detail),
            SplitError::UnsafeName { name } => write!(f, "`{name}` is not a plain file name"),
            SplitError::InvalidShardSize { max_shard_bytes } => {
                write!(f, "invalid max shard size {max_shard_bytes}")
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::InvalidUtf8(error) => Some(error),
            Error::Layout { source, .. } => Some(source),
            Error::Split(error) => Some(error),
            Error::Io(error) => Some(error),
            Error::InFile { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl std::error::Error for LayoutError {}
impl std::error::Error for SplitError {}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Error::Io(error)
    }
}

impl From<Utf8Error> for Error {
    fn from(error: Utf8Error) -> Self {
        Error::InvalidUtf8(error)
    }
}

impl From<SplitError> for Error {
    fn from(error: SplitError) -> Self {
        Error::Split(error)
    }
}
