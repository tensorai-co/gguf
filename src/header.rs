use std::{
    collections::HashMap,
    io::{self, Cursor, Read, Seek, SeekFrom},
};

use crate::{Array, Dtype, Error, LayoutError, Metadata, Result, Value, ValueType};

/// The 4-byte magic prefix at the start of every GGUF file.
pub const MAGIC: [u8; 4] = *b"GGUF";
/// The default alignment in bytes when `general.alignment` is omitted.
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// Metadata key that overrides the file alignment.
pub const ALIGNMENT_KEY: &str = "general.alignment";
/// Maximum dimensions per tensor (`GGML_MAX_DIMS`).
pub const MAX_DIMS: u32 = 4;
/// Maximum byte length of a string in a GGUF header (1 GiB, as in `gguf.cpp`).
pub const MAX_STRING_LEN: u64 = 1024 * 1024 * 1024;
/// Maximum number of elements in a GGUF metadata array (1 GiB, as in `gguf.cpp`).
pub const MAX_ARRAY_LEN: u64 = 1024 * 1024 * 1024;
/// Maximum metadata key length in `Conformance::Spec` (2^16 - 1 bytes).
pub const MAX_SPEC_KEY_LEN: usize = 65_535;
/// Maximum tensor name length in `Conformance::Spec`.
pub const MAX_SPEC_TENSOR_NAME_LEN: usize = 64;
/// Maximum tensor name length in `Conformance::Reference` (`GGML_MAX_NAME - 1`).
pub const MAX_REFERENCE_TENSOR_NAME_LEN: usize = 63;
/// Maximum nesting depth for `Conformance::Spec` nested arrays.
const MAX_NESTING_DEPTH: usize = 16;

/// Which set of format rules a reader enforces.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Conformance {
    /// The written GGUF specification (`docs/gguf.md`).
    #[default]
    Spec,
    /// What the reference `ggml/src/gguf.cpp` implementation accepts.
    Reference,
}

/// Options controlling how a GGUF header is parsed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReadOptions {
    conformance: Conformance,
    skip_arrays_over: Option<u64>,
}

impl ReadOptions {
    /// Default options: [`Conformance::Spec`] with all metadata arrays loaded.
    pub const fn new() -> Self {
        Self {
            conformance: Conformance::Spec,
            skip_arrays_over: None,
        }
    }

    /// Chooses the [`Conformance`] mode.
    #[must_use]
    pub const fn conformance(mut self, conformance: Conformance) -> Self {
        self.conformance = conformance;
        self
    }

    /// Skips all metadata arrays, replacing them with [`Value::Skipped`].
    #[must_use]
    pub const fn skip_arrays(mut self) -> Self {
        self.skip_arrays_over = Some(0);
        self
    }

    /// Skips metadata arrays with strictly more than `limit` elements, replacing
    /// them with [`Value::Skipped`].
    ///
    /// Useful for fast header inspection without allocating 256k-entry
    /// vocabulary arrays.
    #[must_use]
    pub const fn skip_arrays_over(mut self, limit: u64) -> Self {
        self.skip_arrays_over = Some(limit);
        self
    }

    /// Returns the configured [`Conformance`] mode.
    pub const fn get_conformance(self) -> Conformance {
        self.conformance
    }
}

impl From<Conformance> for ReadOptions {
    fn from(conformance: Conformance) -> Self {
        Self::new().conformance(conformance)
    }
}

/// Metadata describing one tensor in a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// The element or block quantization type.
    pub dtype: Dtype,
    /// Dimensions in GGUF/GGML wire order (`dimensions[0]` is innermost / contiguous).
    pub dimensions: Vec<u64>,
    /// Offset of the tensor's bytes relative to [`Header::data_start`].
    pub offset: u64,
    byte_len: u64,
}

impl TensorInfo {
    /// Exact byte length of this tensor's data (excluding alignment padding).
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    /// Total number of logical elements in this tensor.
    pub fn elements(&self) -> u64 {
        self.dimensions.iter().copied().product()
    }

    /// Dimensions reversed into row-major order (`[out, in]`), matching
    /// PyTorch, `safetensors`, and `nn`.
    ///
    /// # Errors
    ///
    /// Fails with [`LayoutError::SizeOverflow`] if a dimension does not fit in `usize`.
    pub fn row_major_shape(&self) -> Result<Vec<usize>> {
        self.dimensions
            .iter()
            .rev()
            .map(|&d| {
                usize::try_from(d).map_err(|_| Error::layout(None, LayoutError::SizeOverflow))
            })
            .collect()
    }
}

/// The parsed header of one GGUF file.
///
/// Can be parsed from a file, a byte slice, or a stream (such as an HTTP range
/// request) without reading tensor data.
#[derive(Debug, Clone, PartialEq)]
pub struct Header {
    version: u32,
    alignment: u64,
    header_end: u64,
    data_start: u64,
    metadata: Metadata,
    tensors: Vec<(String, TensorInfo)>,
    tensor_index: HashMap<String, usize>,
}

impl Header {
    /// Parses a header from bytes in memory using [`Conformance::Spec`].
    ///
    /// `bytes` may be either a whole file or a prefix containing at least the
    /// header (and alignment padding if `tensor_count > 0`).
    ///
    /// # Errors
    ///
    /// Fails if the header is truncated or breaks any rule of [`Conformance::Spec`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_with(bytes, ReadOptions::new())
    }

    /// Like [`from_bytes`](Self::from_bytes), with custom [`ReadOptions`] or [`Conformance`].
    ///
    /// # Errors
    ///
    /// Fails if the header is truncated or breaks the rules of `options`.
    pub fn from_bytes_with(bytes: &[u8], options: impl Into<ReadOptions>) -> Result<Self> {
        let len = bytes.len() as u64;
        let mut cursor = Cursor::new(bytes);
        Self::parse(&mut cursor, len, options.into())
    }

    /// Parses a header from a seekable reader using [`Conformance::Spec`].
    ///
    /// `total_len` is the total byte length available in `reader` (for example
    /// the file size), used to bound allocations before reading.
    ///
    /// # Errors
    ///
    /// Fails if reading fails or the header breaks any rule of [`Conformance::Spec`].
    pub fn from_reader<R: Read + Seek>(reader: &mut R, total_len: u64) -> Result<Self> {
        Self::from_reader_with(reader, total_len, ReadOptions::new())
    }

    /// Like [`from_reader`](Self::from_reader), with custom [`ReadOptions`] or [`Conformance`].
    ///
    /// # Errors
    ///
    /// Fails if reading fails or the header breaks the rules of `options`.
    pub fn from_reader_with<R: Read + Seek>(
        reader: &mut R,
        total_len: u64,
        options: impl Into<ReadOptions>,
    ) -> Result<Self> {
        Self::parse(reader, total_len, options.into())
    }

    /// The GGUF format version (`2` or `3`).
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// The file's alignment in bytes (default `32`).
    pub const fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Byte offset where the tensor data section begins (relative to start of file).
    pub const fn data_start(&self) -> u64 {
        self.data_start
    }

    /// The parsed key-value metadata table.
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Looks up one tensor entry by name.
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&pos| &self.tensors[pos].1)
    }

    /// Like [`get`](Self::get), returning [`Error::TensorNotFound`] if missing.
    ///
    /// # Errors
    ///
    /// Fails if there is no tensor named `name`.
    pub fn require(&self, name: &str) -> Result<&TensorInfo> {
        self.get(name).ok_or_else(|| Error::TensorNotFound {
            name: name.to_owned(),
        })
    }

    /// Every tensor entry, in file order.
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = (&str, &TensorInfo)> {
        self.tensors
            .iter()
            .map(|(name, info)| (name.as_str(), info))
    }

    /// Verifies that every tensor's byte range fits inside a file of `file_len` bytes.
    ///
    /// # Errors
    ///
    /// Fails if any tensor extends past `file_len` or if arithmetic overflows.
    pub fn check_file_len(&self, file_len: u64) -> Result<()> {
        if self.tensors.is_empty() {
            return Ok(());
        }
        if self.data_start > file_len {
            return Err(Error::Layout {
                tensor: None,
                source: LayoutError::PastEnd {
                    end: self.data_start,
                    file_len,
                },
            });
        }
        for (name, info) in &self.tensors {
            let end = self
                .data_start
                .checked_add(info.offset)
                .and_then(|start| start.checked_add(info.byte_len))
                .ok_or_else(|| Error::layout(name.clone(), LayoutError::SizeOverflow))?;
            if end > file_len {
                return Err(Error::layout(
                    name.clone(),
                    LayoutError::PastEnd { end, file_len },
                ));
            }
        }
        Ok(())
    }

    fn parse<R: Read + Seek>(reader: &mut R, total_len: u64, options: ReadOptions) -> Result<Self> {
        let start_pos = reader.stream_position()?;
        let mut r = BoundedReader::new(reader, start_pos, total_len);
        let conformance = options.conformance;

        // H1: magic "GGUF"
        let magic = r.read_array::<4>()?;
        if magic != MAGIC {
            return Err(Error::InvalidMagic(magic));
        }

        // H2: version (2 or 3, little-endian)
        let version = r.read_u32()?;
        if version != 0 && (version & 0x0000_FFFF) == 0 {
            return Err(Error::UnsupportedEndianness {
                raw_version: version,
            });
        }
        if version != 2 && version != 3 {
            return Err(Error::UnsupportedVersion(version));
        }

        // H3 & H4: counts bounded before allocation
        let tensor_count = r.read_u64()?;
        if tensor_count > i64::MAX as u64 {
            return Err(Error::LimitExceeded {
                what: "tensor_count",
                len: tensor_count,
                limit: i64::MAX as u64,
            });
        }
        let kv_count = r.read_u64()?;
        if kv_count > i64::MAX as u64 {
            return Err(Error::LimitExceeded {
                what: "metadata_kv_count",
                len: kv_count,
                limit: i64::MAX as u64,
            });
        }

        // Each KV needs at least: 8 (key len) + 1 (non-empty key) + 4 (type) + 1 (min value) = 14 bytes.
        let max_possible_kv = r.remaining() / 14;
        if kv_count > max_possible_kv {
            return Err(Error::LimitExceeded {
                what: "metadata_kv_count",
                len: kv_count,
                limit: max_possible_kv,
            });
        }
        let kv_cap = usize::try_from(kv_count).map_err(|_| Error::LimitExceeded {
            what: "metadata_kv_count",
            len: kv_count,
            limit: usize::MAX as u64,
        })?;

        let mut metadata = Metadata::with_capacity(kv_cap.min(4096));
        for _ in 0..kv_count {
            let key = r.read_string()?;
            validate_metadata_key(&key, conformance)?;
            let raw_type = r.read_u32()?;
            let value_type =
                ValueType::from_id(raw_type).ok_or(Error::InvalidValueType(raw_type))?;
            let value = r.read_value(&key, value_type, options, 0)?;
            if !metadata.insert_unique(key.clone(), value) {
                return Err(Error::DuplicateKey { key });
            }
        }

        // M8: alignment
        let alignment = parse_alignment(&metadata, conformance)?;

        // Each tensor info needs at least: 8 (name len) + 1 (name) + 4 (n_dims) + 4 (dtype) + 8 (offset) = 25 bytes.
        let max_possible_tensors = r.remaining() / 25;
        if tensor_count > max_possible_tensors {
            return Err(Error::LimitExceeded {
                what: "tensor_count",
                len: tensor_count,
                limit: max_possible_tensors,
            });
        }
        let tensor_cap = usize::try_from(tensor_count).map_err(|_| Error::LimitExceeded {
            what: "tensor_count",
            len: tensor_count,
            limit: usize::MAX as u64,
        })?;

        let mut tensors = Vec::with_capacity(tensor_cap.min(4096));
        let mut tensor_index = HashMap::with_capacity(tensor_cap.min(4096));

        for _ in 0..tensor_count {
            let name = r.read_string()?;
            validate_tensor_name(&name, conformance)?;

            let n_dims = r.read_u32()?;
            if n_dims > MAX_DIMS {
                return Err(Error::layout(
                    name,
                    LayoutError::TooManyDimensions { n_dims },
                ));
            }
            let mut dimensions = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dimensions.push(r.read_u64()?);
            }

            let raw_dtype = r.read_u32()?;
            let dtype = Dtype::from_id(raw_dtype).ok_or_else(|| Error::UnknownDtypeId {
                tensor: name.clone(),
                id: raw_dtype,
            })?;
            let byte_len = dtype
                .byte_len(&dimensions)
                .map_err(|error| Error::layout(name.clone(), error))?;

            let offset = r.read_u64()?;
            if offset % alignment != 0 {
                return Err(Error::layout(
                    name,
                    LayoutError::UnalignedOffset { offset, alignment },
                ));
            }

            let pos = tensors.len();
            if tensor_index.insert(name.clone(), pos).is_some() {
                return Err(Error::DuplicateTensor { name });
            }
            tensors.push((
                name,
                TensorInfo {
                    dtype,
                    dimensions,
                    offset,
                    byte_len,
                },
            ));
        }

        // Validate tensor offsets (D2, D3, D4).
        validate_tensor_offsets(&tensors, alignment, conformance)?;

        let header_end = r.relative_pos();
        let data_start = if tensors.is_empty() {
            header_end
        } else {
            let aligned = align_up(header_end, alignment)
                .ok_or_else(|| Error::layout(None, LayoutError::SizeOverflow))?;
            let pad_len = aligned - header_end;
            if pad_len > 0 {
                match conformance {
                    Conformance::Spec => r.check_zero_padding(pad_len)?,
                    Conformance::Reference => {
                        if pad_len <= r.remaining() {
                            r.skip_bytes(pad_len)?;
                        }
                    }
                }
            }
            aligned
        };

        Ok(Self {
            version,
            alignment,
            header_end,
            data_start,
            metadata,
            tensors,
            tensor_index,
        })
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) const fn header_end(&self) -> u64 {
        self.header_end
    }
}

pub(crate) fn align_up(offset: u64, alignment: u64) -> Option<u64> {
    let rem = offset % alignment;
    if rem == 0 {
        Some(offset)
    } else {
        offset.checked_add(alignment - rem)
    }
}

pub(crate) fn validate_metadata_key(key: &str, conformance: Conformance) -> Result<()> {
    if key.is_empty() {
        return Err(Error::InvalidKey {
            key: String::new(),
            reason: "key must not be empty",
        });
    }
    if key.as_bytes().contains(&0) {
        return Err(Error::InvalidKey {
            key: key.to_owned(),
            reason: "key must not contain NUL bytes",
        });
    }
    if conformance == Conformance::Spec {
        if key.len() > MAX_SPEC_KEY_LEN {
            return Err(Error::InvalidKey {
                key: key.to_owned(),
                reason: "key exceeds 65535 bytes (`Conformance::Reference` allows longer keys)",
            });
        }
        if !is_spec_key(key) {
            return Err(Error::InvalidKey {
                key: key.to_owned(),
                reason: "key must be ASCII lower_snake_case segments separated by `.` \
                         (`Conformance::Reference` accepts arbitrary non-empty keys)",
            });
        }
    }
    Ok(())
}

/// Checks `docs/gguf.md`'s rule: ASCII `lower_snake_case` dot-separated segments.
fn is_spec_key(key: &str) -> bool {
    key.split('.').all(|segment| {
        !segment.is_empty()
            && segment
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    })
}

pub(crate) fn validate_tensor_name(name: &str, conformance: Conformance) -> Result<()> {
    if name.is_empty() {
        return Err(Error::InvalidKey {
            key: String::new(),
            reason: "tensor name must not be empty",
        });
    }
    if name.as_bytes().contains(&0) {
        return Err(Error::InvalidKey {
            key: name.to_owned(),
            reason: "tensor name must not contain NUL bytes",
        });
    }
    let max_len = match conformance {
        Conformance::Spec => MAX_SPEC_TENSOR_NAME_LEN,
        Conformance::Reference => MAX_REFERENCE_TENSOR_NAME_LEN,
    };
    if name.len() > max_len {
        return Err(Error::InvalidKey {
            key: name.to_owned(),
            reason: match conformance {
                Conformance::Spec => "tensor name exceeds 64 bytes",
                Conformance::Reference => "tensor name must be fewer than 64 bytes",
            },
        });
    }
    Ok(())
}

fn parse_alignment(metadata: &Metadata, conformance: Conformance) -> Result<u64> {
    let Some(value) = metadata.get(ALIGNMENT_KEY) else {
        return Ok(DEFAULT_ALIGNMENT);
    };
    let Value::U32(raw) = *value else {
        return Err(Error::ValueTypeMismatch {
            key: ALIGNMENT_KEY.to_owned(),
            expected: ValueType::U32,
            actual: value.value_type(),
        });
    };
    let alignment = u64::from(raw);
    match conformance {
        Conformance::Spec => {
            if alignment == 0 || alignment % 8 != 0 {
                return Err(Error::InvalidAlignment {
                    reason: format!("{alignment} is not a non-zero multiple of 8"),
                });
            }
        }
        Conformance::Reference => {
            if alignment == 0 || !alignment.is_power_of_two() {
                return Err(Error::InvalidAlignment {
                    reason: format!("{alignment} is not a power of two"),
                });
            }
        }
    }
    Ok(alignment)
}

fn validate_tensor_offsets(
    tensors: &[(String, TensorInfo)],
    alignment: u64,
    conformance: Conformance,
) -> Result<()> {
    match conformance {
        Conformance::Reference => {
            let mut expected: u64 = 0;
            for (name, info) in tensors {
                if info.offset != expected {
                    return Err(Error::layout(name.clone(), LayoutError::Offsets));
                }
                let padded = align_up(info.byte_len, alignment)
                    .ok_or_else(|| Error::layout(name.clone(), LayoutError::SizeOverflow))?;
                expected = expected
                    .checked_add(padded)
                    .ok_or_else(|| Error::layout(name.clone(), LayoutError::SizeOverflow))?;
            }
        }
        Conformance::Spec => {
            let mut ranges = Vec::with_capacity(tensors.len());
            for (name, info) in tensors {
                let end = info
                    .offset
                    .checked_add(info.byte_len)
                    .ok_or_else(|| Error::layout(name.clone(), LayoutError::SizeOverflow))?;
                ranges.push((info.offset, end, name.as_str()));
            }
            ranges.sort_unstable_by_key(|&(start, end, _)| (start, end));
            let mut prev_end: u64 = 0;
            for (start, end, name) in ranges {
                if start < prev_end {
                    return Err(Error::layout(name.to_owned(), LayoutError::Offsets));
                }
                prev_end = end;
            }
        }
    }
    Ok(())
}

struct BoundedReader<'a, R> {
    inner: &'a mut R,
    start_pos: u64,
    pos: u64,
    limit: u64,
}

impl<'a, R: Read + Seek> BoundedReader<'a, R> {
    fn new(inner: &'a mut R, start_pos: u64, total_len: u64) -> Self {
        Self {
            inner,
            start_pos,
            pos: 0,
            limit: total_len,
        }
    }

    fn relative_pos(&self) -> u64 {
        self.pos
    }

    fn remaining(&self) -> u64 {
        self.limit.saturating_sub(self.pos)
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        let len = buf.len() as u64;
        if len > self.remaining() {
            return Err(Error::UnexpectedEof);
        }
        match self.inner.read_exact(buf) {
            Ok(()) => {
                self.pos += len;
                Ok(())
            }
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Err(Error::UnexpectedEof),
            Err(error) => Err(Error::Io(error)),
        }
    }

    fn skip_bytes(&mut self, count: u64) -> Result<()> {
        if count > self.remaining() {
            return Err(Error::UnexpectedEof);
        }
        let target = self
            .start_pos
            .checked_add(self.pos)
            .and_then(|p| p.checked_add(count))
            .ok_or(Error::UnexpectedEof)?;
        self.inner.seek(SeekFrom::Start(target))?;
        self.pos += count;
        Ok(())
    }

    fn check_zero_padding(&mut self, count: u64) -> Result<()> {
        if count > self.remaining() {
            return Err(Error::UnexpectedEof);
        }
        let mut remaining = count;
        let mut buf = [0_u8; 4096];
        while remaining > 0 {
            let chunk = remaining.min(buf.len() as u64) as usize;
            self.read_exact(&mut buf[..chunk])?;
            if buf[..chunk].iter().any(|&b| b != 0) {
                return Err(Error::NonZeroPadding);
            }
            remaining -= chunk as u64;
        }
        Ok(())
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut buf = [0_u8; N];
        self.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_array::<1>()?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_array::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_bool(&mut self, conformance: Conformance) -> Result<bool> {
        let byte = self.read_u8()?;
        match byte {
            0 => Ok(false),
            1 => Ok(true),
            _ if conformance == Conformance::Reference => Ok(true),
            other => Err(Error::InvalidBool(other)),
        }
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()?;
        if len > MAX_STRING_LEN {
            return Err(Error::LimitExceeded {
                what: "string length",
                len,
                limit: MAX_STRING_LEN,
            });
        }
        if len > self.remaining() {
            return Err(Error::UnexpectedEof);
        }
        let len = usize::try_from(len).map_err(|_| Error::LimitExceeded {
            what: "string length",
            len,
            limit: usize::MAX as u64,
        })?;
        let mut bytes = vec![0_u8; len];
        self.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|error| Error::InvalidUtf8(error.utf8_error()))
    }

    fn skip_string(&mut self) -> Result<()> {
        let len = self.read_u64()?;
        if len > MAX_STRING_LEN {
            return Err(Error::LimitExceeded {
                what: "string length",
                len,
                limit: MAX_STRING_LEN,
            });
        }
        self.skip_bytes(len)
    }

    fn read_value(
        &mut self,
        key: &str,
        value_type: ValueType,
        options: ReadOptions,
        depth: usize,
    ) -> Result<Value> {
        match value_type {
            ValueType::U8 => Ok(Value::U8(self.read_u8()?)),
            ValueType::I8 => Ok(Value::I8(self.read_i8()?)),
            ValueType::U16 => Ok(Value::U16(self.read_u16()?)),
            ValueType::I16 => Ok(Value::I16(self.read_i16()?)),
            ValueType::U32 => Ok(Value::U32(self.read_u32()?)),
            ValueType::I32 => Ok(Value::I32(self.read_i32()?)),
            ValueType::F32 => Ok(Value::F32(self.read_f32()?)),
            ValueType::Bool => Ok(Value::Bool(self.read_bool(options.conformance)?)),
            ValueType::String => Ok(Value::String(self.read_string()?)),
            ValueType::U64 => Ok(Value::U64(self.read_u64()?)),
            ValueType::I64 => Ok(Value::I64(self.read_i64()?)),
            ValueType::F64 => Ok(Value::F64(self.read_f64()?)),
            ValueType::Array => self.read_array_value(key, options, depth),
        }
    }

    fn read_array_value(&mut self, key: &str, options: ReadOptions, depth: usize) -> Result<Value> {
        let (elem_type, len) = self.read_array_header(key, options.conformance, depth)?;
        if let Some(limit) = options.skip_arrays_over
            && len > limit
        {
            self.skip_array_elements(key, elem_type, len, options.conformance, depth)?;
            return Ok(Value::Skipped {
                element_type: elem_type,
                len,
            });
        }
        let array = self.read_array_elements(key, elem_type, len, options, depth)?;
        Ok(Value::Array(array))
    }

    fn read_array_header(
        &mut self,
        key: &str,
        conformance: Conformance,
        depth: usize,
    ) -> Result<(ValueType, u64)> {
        let raw_elem = self.read_u32()?;
        let elem_type = ValueType::from_id(raw_elem).ok_or(Error::InvalidValueType(raw_elem))?;
        if elem_type == ValueType::Array
            && (conformance == Conformance::Reference || depth >= MAX_NESTING_DEPTH)
        {
            return Err(Error::NestedArray {
                key: key.to_owned(),
            });
        }
        let len = self.read_u64()?;
        if len > MAX_ARRAY_LEN {
            return Err(Error::LimitExceeded {
                what: "array length",
                len,
                limit: MAX_ARRAY_LEN,
            });
        }
        let min_bytes = len
            .checked_mul(elem_type.min_bytes())
            .ok_or(Error::LimitExceeded {
                what: "array byte size",
                len,
                limit: self.remaining(),
            })?;
        if min_bytes > self.remaining() {
            return Err(Error::UnexpectedEof);
        }
        Ok((elem_type, len))
    }

    fn skip_array_elements(
        &mut self,
        key: &str,
        elem_type: ValueType,
        len: u64,
        conformance: Conformance,
        depth: usize,
    ) -> Result<()> {
        if let Some(size) = elem_type.scalar_bytes() {
            let bytes = len.checked_mul(size).ok_or(Error::UnexpectedEof)?;
            if elem_type == ValueType::Bool && conformance == Conformance::Spec {
                for _ in 0..len {
                    let _ = self.read_bool(conformance)?;
                }
                return Ok(());
            }
            return self.skip_bytes(bytes);
        }
        match elem_type {
            ValueType::String => {
                for _ in 0..len {
                    self.skip_string()?;
                }
                Ok(())
            }
            ValueType::Array => {
                for _ in 0..len {
                    let (inner_type, inner_len) =
                        self.read_array_header(key, conformance, depth + 1)?;
                    self.skip_array_elements(key, inner_type, inner_len, conformance, depth + 1)?;
                }
                Ok(())
            }
            _ => unreachable!("handled by scalar_bytes"),
        }
    }

    fn read_array_elements(
        &mut self,
        key: &str,
        elem_type: ValueType,
        len: u64,
        options: ReadOptions,
        depth: usize,
    ) -> Result<Array> {
        let count = usize::try_from(len).map_err(|_| Error::LimitExceeded {
            what: "array length",
            len,
            limit: usize::MAX as u64,
        })?;
        let conformance = options.conformance;
        let array = match elem_type {
            ValueType::U8 => {
                let mut v = vec![0_u8; count];
                self.read_exact(&mut v)?;
                Array::U8(v)
            }
            ValueType::I8 => {
                let mut raw = vec![0_u8; count];
                self.read_exact(&mut raw)?;
                Array::I8(raw.into_iter().map(|b| b as i8).collect())
            }
            ValueType::U16 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_u16()?);
                }
                Array::U16(v)
            }
            ValueType::I16 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_i16()?);
                }
                Array::I16(v)
            }
            ValueType::U32 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_u32()?);
                }
                Array::U32(v)
            }
            ValueType::I32 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_i32()?);
                }
                Array::I32(v)
            }
            ValueType::F32 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_f32()?);
                }
                Array::F32(v)
            }
            ValueType::Bool => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_bool(conformance)?);
                }
                Array::Bool(v)
            }
            ValueType::String => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_string()?);
                }
                Array::String(v)
            }
            ValueType::Array => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    let (inner_type, inner_len) =
                        self.read_array_header(key, conformance, depth + 1)?;
                    v.push(self.read_array_elements(
                        key,
                        inner_type,
                        inner_len,
                        options,
                        depth + 1,
                    )?);
                }
                Array::Nested(v)
            }
            ValueType::U64 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_u64()?);
                }
                Array::U64(v)
            }
            ValueType::I64 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_i64()?);
                }
                Array::I64(v)
            }
            ValueType::F64 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_f64()?);
                }
                Array::F64(v)
            }
        };
        Ok(array)
    }
}
