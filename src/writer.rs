use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicU64, Ordering},
};

use crate::{
    Array, Conformance, Dtype, Error, LayoutError, Result, SplitError, TensorView, Value,
    header::{
        ALIGNMENT_KEY, DEFAULT_ALIGNMENT, MAGIC, MAX_DIMS, align_up, validate_metadata_key,
        validate_tensor_name,
    },
    split::{
        SPLIT_COUNT_KEY, SPLIT_NO_KEY, SPLIT_TENSORS_COUNT_KEY, SplitFilename, is_plain_file_name,
    },
};

/// A tensor that can be streamed into a [`Writer`].
///
/// [`TensorView`] implements this. Implement it yourself to write tensors that
/// are not in memory as one contiguous slice (such as GPU buffers).
pub trait TensorSource {
    /// The element or block quantization type.
    fn dtype(&self) -> Dtype;

    /// Dimensions in GGUF/GGML wire order (`dimensions[0]` innermost).
    fn dimensions(&self) -> &[u64];

    /// Writes the tensor's little-endian bytes.
    ///
    /// Must write exactly as many bytes as `dtype` and `dimensions` require.
    ///
    /// # Errors
    ///
    /// Returns errors from `out` or from producing the data.
    fn write_to(&self, out: &mut dyn Write) -> io::Result<()>;
}

impl TensorSource for TensorView<'_> {
    fn dtype(&self) -> Dtype {
        self.dtype()
    }

    fn dimensions(&self) -> &[u64] {
        self.dimensions()
    }

    fn write_to(&self, out: &mut dyn Write) -> io::Result<()> {
        out.write_all(self.data())
    }
}

/// Collects metadata and tensors, then writes them as a GGUF v3 file (or split shards).
///
/// Output is deterministic and satisfies both [`Conformance::Spec`] and
/// [`Conformance::Reference`].
///
/// ```no_run
/// use gguf::{TensorView, Writer};
///
/// let norm = [1.0_f32, 1.0, 1.0, 1.0];
///
/// let mut writer = Writer::new();
/// writer
///     .metadata("general.architecture", "qwen3")
///     .metadata("qwen3.block_count", 1_u32)
///     .tensor("output_norm.weight", TensorView::from_slice([4], &norm)?)?;
/// writer.save("demo.gguf")?;
/// # Ok::<(), gguf::Error>(())
/// ```
pub struct Writer<'a> {
    alignment: u64,
    metadata: BTreeMap<String, Value>,
    tensors: Vec<Entry<'a>>,
    tensor_names: BTreeMap<String, usize>,
}

struct Entry<'a> {
    name: String,
    source: Box<dyn TensorSource + 'a>,
    dtype: Dtype,
    dimensions: Vec<u64>,
    byte_len: u64,
}

impl Default for Writer<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> Writer<'a> {
    /// Starts an empty GGUF v3 writer with default alignment (`32` bytes).
    pub fn new() -> Self {
        Self {
            alignment: DEFAULT_ALIGNMENT,
            metadata: BTreeMap::new(),
            tensors: Vec::new(),
            tensor_names: BTreeMap::new(),
        }
    }

    /// Sets the data alignment in bytes.
    ///
    /// Must be a power of two `>= 8` so the output satisfies both
    /// [`Conformance::Spec`] and [`Conformance::Reference`].
    ///
    /// # Errors
    ///
    /// Fails if `alignment` is not a power of two `>= 8` or does not fit in `u32`.
    pub fn alignment(&mut self, alignment: u64) -> Result<&mut Self> {
        if alignment < 8 || !alignment.is_power_of_two() || u32::try_from(alignment).is_err() {
            return Err(Error::InvalidAlignment {
                reason: format!("{alignment} must be a power of two >= 8 and <= u32::MAX"),
            });
        }
        self.alignment = alignment;
        Ok(self)
    }

    /// Adds or replaces a metadata entry.
    pub fn metadata(&mut self, key: impl Into<String>, value: impl Into<Value>) -> &mut Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Adds a tensor. Its data is not read until the file is written.
    ///
    /// # Errors
    ///
    /// Fails if `name` is empty, contains NUL bytes, is `>= 64` bytes, is a
    /// duplicate, or if `source`'s dtype and dimensions are invalid.
    pub fn tensor(
        &mut self,
        name: impl Into<String>,
        source: impl TensorSource + 'a,
    ) -> Result<&mut Self> {
        let name = name.into();
        // Enforce `< 64` bytes so output passes both Spec and Reference.
        validate_tensor_name(&name, Conformance::Reference)?;
        if self.tensor_names.contains_key(&name) {
            return Err(Error::DuplicateTensor { name });
        }
        let dtype = source.dtype();
        let dimensions = source.dimensions().to_vec();
        if dimensions.len() > MAX_DIMS as usize {
            return Err(Error::layout(
                name,
                LayoutError::TooManyDimensions {
                    n_dims: dimensions.len() as u32,
                },
            ));
        }
        let byte_len = dtype
            .byte_len(&dimensions)
            .map_err(|error| Error::layout(name.clone(), error))?;
        let idx = self.tensors.len();
        self.tensor_names.insert(name.clone(), idx);
        self.tensors.push(Entry {
            name,
            source: Box::new(source),
            dtype,
            dimensions,
            byte_len,
        });
        Ok(self)
    }

    /// Serializes the GGUF v3 file to a `Vec<u8>`.
    ///
    /// # Errors
    ///
    /// Fails if metadata is invalid or a [`TensorSource`] fails.
    pub fn to_vec(&self) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.write_to(&mut bytes)?;
        Ok(bytes)
    }

    /// Writes the file atomically to `path`.
    ///
    /// Writes to a temporary file in the same directory, preserves existing
    /// permissions, syncs to disk, and renames into place.
    ///
    /// # Errors
    ///
    /// Fails if metadata is invalid, a [`TensorSource`] fails, or I/O fails.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let entries: Vec<&Entry<'a>> = self.tensors.iter().collect();
        let metadata = self.effective_metadata(None)?;
        save_atomic(path, self.alignment, &metadata, &entries).map_err(|error| error.in_file(path))
    }

    /// Writes the GGUF v3 file to any [`Write`] sink and flushes it.
    ///
    /// # Errors
    ///
    /// Fails if metadata is invalid, if `out` fails, or if a [`TensorSource`]
    /// writes the wrong number of bytes.
    pub fn write_to(&self, out: impl Write) -> Result<()> {
        let entries: Vec<&Entry<'a>> = self.tensors.iter().collect();
        let metadata = self.effective_metadata(None)?;
        write_shard(out, self.alignment, &metadata, &entries)
    }

    /// Writes tensors split across `<prefix>-00001-of-0000N.gguf` shards in `dir`.
    ///
    /// Each shard is kept at or below `max_shard_bytes` when possible (a single
    /// tensor larger than `max_shard_bytes` is placed alone in its own shard).
    /// Shard 0 receives all metadata plus `split.*` keys; subsequent shards
    /// receive `split.*` (and `general.alignment` if non-default).
    ///
    /// Returns the paths of the created shards in order.
    ///
    /// # Errors
    ///
    /// Fails if `prefix` is not a plain name, if `max_shard_bytes` is 0, if
    /// metadata is invalid, or if writing fails.
    pub fn save_split(
        &self,
        dir: impl AsRef<Path>,
        prefix: &str,
        max_shard_bytes: u64,
    ) -> Result<Vec<PathBuf>> {
        if !is_plain_file_name(prefix) {
            return Err(SplitError::UnsafeName {
                name: prefix.to_owned(),
            }
            .into());
        }
        if max_shard_bytes == 0 {
            return Err(SplitError::InvalidShardSize { max_shard_bytes }.into());
        }
        let dir = dir.as_ref();
        fs::create_dir_all(dir).map_err(|error| Error::from(error).in_file(dir))?;

        let groups = self.partition_shards(max_shard_bytes)?;
        let shard_count = u16::try_from(groups.len())
            .map_err(|_| SplitError::InvalidShardSize { max_shard_bytes })?;
        let total_tensors = i32::try_from(self.tensors.len())
            .map_err(|_| Error::layout(None, LayoutError::SizeOverflow))?;

        let mut paths = Vec::with_capacity(groups.len());
        for (idx, entries) in groups.into_iter().enumerate() {
            let filename =
                SplitFilename::format(prefix, (idx + 1) as u32, groups_len_u32(shard_count));
            let path = dir.join(filename);
            let split_meta = Some((idx as u16, shard_count, total_tensors));
            let metadata = self.effective_metadata(split_meta)?;
            save_atomic(&path, self.alignment, &metadata, &entries)
                .map_err(|error| error.in_file(&path))?;
            paths.push(path);
        }
        Ok(paths)
    }

    fn partition_shards(&self, max_shard_bytes: u64) -> Result<Vec<Vec<&Entry<'a>>>> {
        if self.tensors.is_empty() {
            return Ok(vec![Vec::new()]);
        }
        let mut shards: Vec<Vec<&Entry<'a>>> = Vec::new();
        let mut current: Vec<&Entry<'a>> = Vec::new();
        // Conservative header reserve for shard metadata + split keys.
        let base_meta_bytes = estimate_metadata_bytes(&self.metadata) + 256;
        let mut current_bytes: u64 = base_meta_bytes;

        for entry in &self.tensors {
            let padded = align_up(entry.byte_len, self.alignment)
                .ok_or_else(|| Error::layout(entry.name.clone(), LayoutError::SizeOverflow))?;
            let entry_overhead =
                8 + entry.name.len() as u64 + 4 + 8 * entry.dimensions.len() as u64 + 12;
            let needed = padded.saturating_add(entry_overhead);

            if !current.is_empty() && current_bytes.saturating_add(needed) > max_shard_bytes {
                shards.push(current);
                current = Vec::new();
                current_bytes = 256;
            }
            current.push(entry);
            current_bytes = current_bytes.saturating_add(needed);
        }
        if !current.is_empty() {
            shards.push(current);
        }
        Ok(shards)
    }

    fn effective_metadata(
        &self,
        split: Option<(u16, u16, i32)>,
    ) -> Result<BTreeMap<String, Value>> {
        let mut out = match split {
            None | Some((0, _, _)) => self.metadata.clone(),
            Some(_) => BTreeMap::new(),
        };
        if self.alignment != DEFAULT_ALIGNMENT {
            out.insert(ALIGNMENT_KEY.to_owned(), Value::U32(self.alignment as u32));
        } else {
            out.remove(ALIGNMENT_KEY);
        }
        if let Some((no, count, tensors)) = split {
            out.insert(SPLIT_NO_KEY.to_owned(), Value::U16(no));
            out.insert(SPLIT_COUNT_KEY.to_owned(), Value::U16(count));
            out.insert(SPLIT_TENSORS_COUNT_KEY.to_owned(), Value::I32(tensors));
        }
        for (key, value) in &out {
            validate_metadata_key(key, Conformance::Reference)?;
            if matches!(value, Value::Skipped { .. }) {
                return Err(Error::InvalidKey {
                    key: key.clone(),
                    reason: "cannot serialize a skipped metadata array",
                });
            }
        }
        Ok(out)
    }
}

fn groups_len_u32(count: u16) -> u32 {
    u32::from(count)
}

fn estimate_metadata_bytes(metadata: &BTreeMap<String, Value>) -> u64 {
    let mut total = 24_u64;
    for (key, value) in metadata {
        total = total.saturating_add(12 + key.len() as u64 + estimate_value_bytes(value));
    }
    total
}

fn estimate_value_bytes(value: &Value) -> u64 {
    match value {
        Value::U8(_) | Value::I8(_) | Value::Bool(_) => 1,
        Value::U16(_) | Value::I16(_) => 2,
        Value::U32(_) | Value::I32(_) | Value::F32(_) => 4,
        Value::U64(_) | Value::I64(_) | Value::F64(_) => 8,
        Value::String(s) => 8 + s.len() as u64,
        Value::Array(arr) => 12 + estimate_array_bytes(arr),
        Value::Skipped { .. } => 0,
    }
}

fn estimate_array_bytes(arr: &Array) -> u64 {
    match arr {
        Array::U8(v) => v.len() as u64,
        Array::I8(v) => v.len() as u64,
        Array::Bool(v) => v.len() as u64,
        Array::U16(v) => v.len() as u64 * 2,
        Array::I16(v) => v.len() as u64 * 2,
        Array::U32(v) => v.len() as u64 * 4,
        Array::I32(v) => v.len() as u64 * 4,
        Array::F32(v) => v.len() as u64 * 4,
        Array::U64(v) => v.len() as u64 * 8,
        Array::I64(v) => v.len() as u64 * 8,
        Array::F64(v) => v.len() as u64 * 8,
        Array::String(v) => v.iter().map(|s| 8 + s.len() as u64).sum(),
        Array::Nested(v) => v.iter().map(|a| 12 + estimate_array_bytes(a)).sum(),
    }
}

fn save_atomic(
    path: &Path,
    alignment: u64,
    metadata: &BTreeMap<String, Value>,
    entries: &[&Entry<'_>],
) -> Result<()> {
    let temporary = temporary_path(path)?;
    let file = File::create_new(&temporary)?;
    let result = (|| {
        if let Ok(existing) = fs::metadata(path) {
            file.set_permissions(existing.permissions())?;
        }
        write_shard(
            BufWriter::with_capacity(1 << 20, &file),
            alignment,
            metadata,
            entries,
        )?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn write_shard(
    mut out: impl Write,
    alignment: u64,
    metadata: &BTreeMap<String, Value>,
    entries: &[&Entry<'_>],
) -> Result<()> {
    let mut cw = CountingWriter {
        inner: &mut out,
        written: 0,
    };

    // Header: magic, version 3, tensor_count, metadata_kv_count
    cw.write_all(&MAGIC)?;
    cw.write_all(&3_u32.to_le_bytes())?;
    cw.write_all(&(entries.len() as u64).to_le_bytes())?;
    cw.write_all(&(metadata.len() as u64).to_le_bytes())?;

    // Metadata KV pairs
    for (key, value) in metadata {
        write_string(&mut cw, key)?;
        cw.write_all(&value.value_type().id().to_le_bytes())?;
        write_value(&mut cw, value)?;
    }

    // Tensor infos with sequential aligned offsets
    let mut offset: u64 = 0;
    for entry in entries {
        write_string(&mut cw, &entry.name)?;
        cw.write_all(&(entry.dimensions.len() as u32).to_le_bytes())?;
        for &dim in &entry.dimensions {
            cw.write_all(&dim.to_le_bytes())?;
        }
        cw.write_all(&entry.dtype.id().to_le_bytes())?;
        cw.write_all(&offset.to_le_bytes())?;

        let padded = align_up(entry.byte_len, alignment)
            .ok_or_else(|| Error::layout(entry.name.clone(), LayoutError::SizeOverflow))?;
        offset = offset
            .checked_add(padded)
            .ok_or_else(|| Error::layout(entry.name.clone(), LayoutError::SizeOverflow))?;
    }

    if !entries.is_empty() {
        cw.pad(alignment)?;
    }

    // Tensor data
    for entry in entries {
        let mut exact = ExactWriter {
            out: &mut cw,
            remaining: entry.byte_len,
        };
        entry.source.write_to(&mut exact)?;
        if exact.remaining != 0 {
            return Err(io::Error::other(format!(
                "source of tensor `{}` wrote {} bytes too few",
                entry.name, exact.remaining
            ))
            .into());
        }
        cw.pad(alignment)?;
    }

    out.flush()?;
    Ok(())
}

fn write_string(out: &mut impl Write, text: &str) -> io::Result<()> {
    out.write_all(&(text.len() as u64).to_le_bytes())?;
    out.write_all(text.as_bytes())
}

fn write_value(out: &mut impl Write, value: &Value) -> io::Result<()> {
    match value {
        Value::U8(v) => out.write_all(&[*v]),
        Value::I8(v) => out.write_all(&[*v as u8]),
        Value::U16(v) => out.write_all(&v.to_le_bytes()),
        Value::I16(v) => out.write_all(&v.to_le_bytes()),
        Value::U32(v) => out.write_all(&v.to_le_bytes()),
        Value::I32(v) => out.write_all(&v.to_le_bytes()),
        Value::F32(v) => out.write_all(&v.to_le_bytes()),
        Value::Bool(v) => out.write_all(&[u8::from(*v)]),
        Value::String(s) => write_string(out, s),
        Value::U64(v) => out.write_all(&v.to_le_bytes()),
        Value::I64(v) => out.write_all(&v.to_le_bytes()),
        Value::F64(v) => out.write_all(&v.to_le_bytes()),
        Value::Array(arr) => write_array(out, arr),
        Value::Skipped { .. } => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "cannot write skipped array",
        )),
    }
}

fn write_array(out: &mut impl Write, array: &Array) -> io::Result<()> {
    out.write_all(&array.element_type().id().to_le_bytes())?;
    out.write_all(&(array.len() as u64).to_le_bytes())?;
    match array {
        Array::U8(v) => out.write_all(v),
        Array::I8(v) => {
            for &x in v {
                out.write_all(&[x as u8])?;
            }
            Ok(())
        }
        Array::U16(v) => {
            for &x in v {
                out.write_all(&x.to_le_bytes())?;
            }
            Ok(())
        }
        Array::I16(v) => {
            for &x in v {
                out.write_all(&x.to_le_bytes())?;
            }
            Ok(())
        }
        Array::U32(v) => {
            for &x in v {
                out.write_all(&x.to_le_bytes())?;
            }
            Ok(())
        }
        Array::I32(v) => {
            for &x in v {
                out.write_all(&x.to_le_bytes())?;
            }
            Ok(())
        }
        Array::F32(v) => {
            for &x in v {
                out.write_all(&x.to_le_bytes())?;
            }
            Ok(())
        }
        Array::Bool(v) => {
            for &x in v {
                out.write_all(&[u8::from(x)])?;
            }
            Ok(())
        }
        Array::String(v) => {
            for s in v {
                write_string(out, s)?;
            }
            Ok(())
        }
        Array::Nested(v) => {
            for inner in v {
                write_array(out, inner)?;
            }
            Ok(())
        }
        Array::U64(v) => {
            for &x in v {
                out.write_all(&x.to_le_bytes())?;
            }
            Ok(())
        }
        Array::I64(v) => {
            for &x in v {
                out.write_all(&x.to_le_bytes())?;
            }
            Ok(())
        }
        Array::F64(v) => {
            for &x in v {
                out.write_all(&x.to_le_bytes())?;
            }
            Ok(())
        }
    }
}

struct CountingWriter<W> {
    inner: W,
    written: u64,
}

impl<W: Write> CountingWriter<W> {
    fn pad(&mut self, alignment: u64) -> io::Result<()> {
        let rem = self.written % alignment;
        if rem == 0 {
            return Ok(());
        }
        let mut needed = alignment - rem;
        let zeros = [0_u8; 256];
        while needed > 0 {
            let chunk = needed.min(zeros.len() as u64) as usize;
            self.write_all(&zeros[..chunk])?;
            needed -= chunk as u64;
        }
        Ok(())
    }
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct ExactWriter<'a, W> {
    out: &'a mut W,
    remaining: u64,
}

impl<W: Write> Write for ExactWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let len = buf.len() as u64;
        if len > self.remaining {
            return Err(io::Error::other(
                "tensor source wrote more bytes than declared",
            ));
        }
        let written = self.out.write(buf)?;
        self.remaining -= written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

fn temporary_path(target: &Path) -> Result<PathBuf> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let name = target.file_name().and_then(|n| n.to_str()).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "target path has no file name")
    })?;
    let pid = process::id();
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    Ok(target.with_file_name(format!(".{name}.tmp-{pid}-{seq}")))
}
