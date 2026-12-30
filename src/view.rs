use std::borrow::Cow;

use crate::{Dtype, Element, Error, Header, LayoutError, ReadOptions, Result, TensorInfo};

/// One tensor: its dtype, its GGML dimensions, and its raw bytes.
///
/// Bytes are little-endian. Dimensions are in GGML wire order (`dimensions[0]`
/// is innermost / contiguous); call [`row_major_shape`](Self::row_major_shape)
/// for reversed `[out, in]` dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorView<'a> {
    dtype: Dtype,
    dimensions: Vec<u64>,
    data: &'a [u8],
}

impl<'a> TensorView<'a> {
    /// Describes bytes as a tensor.
    ///
    /// # Errors
    ///
    /// Fails if `dimensions` are invalid for `dtype` or if `data.len()` does
    /// not match the required byte length.
    pub fn new(dtype: Dtype, dimensions: impl Into<Vec<u64>>, data: &'a [u8]) -> Result<Self> {
        let dimensions = dimensions.into();
        if dimensions.len() > crate::header::MAX_DIMS as usize {
            return Err(Error::layout(
                None,
                LayoutError::TooManyDimensions {
                    n_dims: dimensions.len() as u32,
                },
            ));
        }
        let actual = data.len() as u64;
        match dtype.byte_len(&dimensions) {
            Ok(expected) if expected == actual => Ok(Self {
                dtype,
                dimensions,
                data,
            }),
            Ok(expected) => Err(Error::layout(
                None,
                LayoutError::ByteLength { expected, actual },
            )),
            Err(error) => Err(Error::layout(None, error)),
        }
    }

    /// Describes a slice of unquantized elements as a tensor without copying.
    ///
    /// Only available on little-endian machines, because GGUF files are
    /// little-endian.
    ///
    /// # Errors
    ///
    /// Fails if `dimensions` do not hold exactly `values.len()` elements.
    #[cfg(target_endian = "little")]
    pub fn from_slice<T: Element>(
        dimensions: impl Into<Vec<u64>>,
        values: &'a [T],
    ) -> Result<Self> {
        Self::new(T::DTYPE, dimensions, bytemuck::cast_slice(values))
    }

    /// The element or block quantization type.
    pub const fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Dimensions in GGUF/GGML wire order (`dimensions[0]` innermost).
    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }

    /// Dimensions reversed into row-major order (`[out, in]`).
    ///
    /// # Errors
    ///
    /// Fails if any dimension does not fit in `usize`.
    pub fn row_major_shape(&self) -> Result<Vec<usize>> {
        self.dimensions
            .iter()
            .rev()
            .map(|&d| {
                usize::try_from(d).map_err(|_| Error::layout(None, LayoutError::SizeOverflow))
            })
            .collect()
    }

    /// Raw bytes of this tensor.
    pub const fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Interprets an unquantized tensor as Rust values.
    ///
    /// Borrows without copying when the bytes are aligned for `T` on a
    /// little-endian host, and copies otherwise.
    ///
    /// # Errors
    ///
    /// Fails with [`Error::DtypeMismatch`] if `T::DTYPE` does not match this
    /// tensor's dtype (including when this tensor is quantized).
    pub fn values<T: Element>(&self) -> Result<Cow<'a, [T]>> {
        if T::DTYPE != self.dtype {
            return Err(Error::DtypeMismatch {
                requested: T::DTYPE,
                actual: self.dtype,
            });
        }
        if cfg!(target_endian = "little")
            && let Ok(values) = bytemuck::try_cast_slice(self.data)
        {
            return Ok(Cow::Borrowed(values));
        }
        let values = self.data.chunks_exact(size_of::<T>()).map(T::from_le);
        Ok(Cow::Owned(values.collect()))
    }
}

/// A GGUF file whose bytes are already in memory.
///
/// ```no_run
/// use gguf::Gguf;
///
/// let bytes = std::fs::read("model.gguf")?;
/// let file = Gguf::from_bytes(&bytes)?;
/// println!("{:?}", file.tensor("output_norm.weight")?.dimensions());
/// # Ok::<(), gguf::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Gguf<'a> {
    header: Header,
    data: &'a [u8],
}

impl<'a> Gguf<'a> {
    /// Parses a whole GGUF file from memory using [`Conformance::Spec`](crate::Conformance::Spec).
    ///
    /// # Errors
    ///
    /// Fails if the file breaks any rule of [`Conformance::Spec`](crate::Conformance::Spec).
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self> {
        Self::from_bytes_with(bytes, ReadOptions::new())
    }

    /// Like [`from_bytes`](Self::from_bytes), with custom [`ReadOptions`] or
    /// [`Conformance`](crate::Conformance).
    ///
    /// # Errors
    ///
    /// Fails if the file breaks the rules of `options`.
    pub fn from_bytes_with(bytes: &'a [u8], options: impl Into<ReadOptions>) -> Result<Self> {
        let (header, data) = split(bytes, options.into())?;
        Ok(Self { header, data })
    }

    /// The parsed header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// One tensor, by name.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor.
    pub fn tensor(&self, name: &str) -> Result<TensorView<'a>> {
        tensor(&self.header, self.data, name)
    }

    /// Every tensor, in file order.
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = (&str, TensorView<'a>)> {
        tensors(&self.header, self.data)
    }
}

/// Parses and validates a complete file in memory, returning its header and data slice.
pub(crate) fn split(bytes: &[u8], options: ReadOptions) -> Result<(Header, &[u8])> {
    let header = Header::from_bytes_with(bytes, options)?;
    header.check_file_len(bytes.len() as u64)?;
    let data_start = usize::try_from(header.data_start())
        .map_err(|_| Error::layout(None, LayoutError::SizeOverflow))?;
    let data = bytes.get(data_start..).unwrap_or(&[]);
    Ok((header, data))
}

pub(crate) fn tensor<'a>(header: &Header, data: &'a [u8], name: &str) -> Result<TensorView<'a>> {
    view(header.require(name)?, data)
}

pub(crate) fn tensors<'h, 'a>(
    header: &'h Header,
    data: &'a [u8],
) -> impl ExactSizeIterator<Item = (&'h str, TensorView<'a>)> {
    header.tensors().map(move |(name, info)| {
        // `split` verified that every tensor fits in `data` and `usize`.
        let start = info.offset as usize;
        let end = start + info.byte_len() as usize;
        (
            name,
            TensorView {
                dtype: info.dtype,
                dimensions: info.dimensions.clone(),
                data: &data[start..end],
            },
        )
    })
}

fn view<'a>(info: &TensorInfo, data: &'a [u8]) -> Result<TensorView<'a>> {
    let start =
        usize::try_from(info.offset).map_err(|_| Error::layout(None, LayoutError::SizeOverflow))?;
    let len = usize::try_from(info.byte_len())
        .map_err(|_| Error::layout(None, LayoutError::SizeOverflow))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| Error::layout(None, LayoutError::SizeOverflow))?;
    let slice = data.get(start..end).ok_or_else(|| {
        Error::layout(
            None,
            LayoutError::PastEnd {
                end: end as u64,
                file_len: data.len() as u64,
            },
        )
    })?;
    Ok(TensorView {
        dtype: info.dtype,
        dimensions: info.dimensions.clone(),
        data: slice,
    })
}
