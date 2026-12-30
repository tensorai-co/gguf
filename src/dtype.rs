use std::{fmt, str::FromStr};

use bytemuck::Pod;

use crate::LayoutError;

macro_rules! dtypes {
    ($($(#[$doc:meta])* $name:ident = ($id:literal, $block_elements:literal, $block_bytes:literal),)*) => {
        /// The element or block quantization type of a GGUF tensor (`enum ggml_type`).
        ///
        /// Numeric IDs and block layouts follow `include/ggml.h` and
        /// `gguf-py/gguf/constants.py`.
        #[allow(non_camel_case_types)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum Dtype {
            $($(#[$doc])* $name,)*
        }

        impl Dtype {
            /// Every known, non-removed dtype in `ggml_type` ID order.
            pub const ALL: &'static [Dtype] = &[$(Dtype::$name,)*];

            /// The numeric `ggml_type` ID stored on disk.
            pub const fn id(self) -> u32 {
                match self { $(Dtype::$name => $id,)* }
            }

            /// Looks up a dtype by its numeric `ggml_type` ID.
            ///
            /// Removed or reserved IDs return `None`.
            pub const fn from_id(id: u32) -> Option<Self> {
                match id {
                    $($id => Some(Dtype::$name),)*
                    _ => None,
                }
            }

            /// The number of elements in one storage block (`1` for unquantized types).
            pub const fn block_elements(self) -> u64 {
                match self { $(Dtype::$name => $block_elements,)* }
            }

            /// The size of one storage block, in bytes.
            pub const fn block_bytes(self) -> u64 {
                match self { $(Dtype::$name => $block_bytes,)* }
            }

            /// Whether this dtype stores packed quantization blocks rather than plain scalars.
            pub const fn is_quantized(self) -> bool {
                self.block_elements() > 1
            }

            /// The canonical uppercase name, such as `"F32"` or `"Q4_K"`.
            pub const fn as_str(self) -> &'static str {
                match self { $(Dtype::$name => stringify!($name),)* }
            }
        }
    };
}

dtypes! {
    /// 32-bit IEEE 754 float.
    F32 = (0, 1, 4),
    /// 16-bit IEEE 754 float.
    F16 = (1, 1, 2),
    /// 4-bit legacy quantization (32 elements, 18 bytes).
    Q4_0 = (2, 32, 18),
    /// 4-bit legacy quantization with minimum (32 elements, 20 bytes).
    Q4_1 = (3, 32, 20),
    /// 5-bit legacy quantization (32 elements, 22 bytes).
    Q5_0 = (6, 32, 22),
    /// 5-bit legacy quantization with minimum (32 elements, 24 bytes).
    Q5_1 = (7, 32, 24),
    /// 8-bit quantization (32 elements, 34 bytes).
    Q8_0 = (8, 32, 34),
    /// 8-bit quantization with sum (32 elements, 36 bytes).
    Q8_1 = (9, 32, 36),
    /// 2-bit K-quant (256 elements, 84 bytes).
    Q2_K = (10, 256, 84),
    /// 3-bit K-quant (256 elements, 110 bytes).
    Q3_K = (11, 256, 110),
    /// 4-bit K-quant (256 elements, 144 bytes).
    Q4_K = (12, 256, 144),
    /// 5-bit K-quant (256 elements, 176 bytes).
    Q5_K = (13, 256, 176),
    /// 6-bit K-quant (256 elements, 210 bytes).
    Q6_K = (14, 256, 210),
    /// 8-bit K-quant (256 elements, 292 bytes).
    Q8_K = (15, 256, 292),
    /// 2-bit importance quantization, XXS (256 elements, 66 bytes).
    IQ2_XXS = (16, 256, 66),
    /// 2-bit importance quantization, XS (256 elements, 74 bytes).
    IQ2_XS = (17, 256, 74),
    /// 3-bit importance quantization, XXS (256 elements, 98 bytes).
    IQ3_XXS = (18, 256, 98),
    /// 1-bit importance quantization, S (256 elements, 50 bytes).
    IQ1_S = (19, 256, 50),
    /// 4-bit non-linear quantization (32 elements, 18 bytes).
    IQ4_NL = (20, 32, 18),
    /// 3-bit importance quantization, S (256 elements, 110 bytes).
    IQ3_S = (21, 256, 110),
    /// 2-bit importance quantization, S (256 elements, 82 bytes).
    IQ2_S = (22, 256, 82),
    /// 4-bit importance quantization, XS (256 elements, 136 bytes).
    IQ4_XS = (23, 256, 136),
    /// Signed 8-bit integer.
    I8 = (24, 1, 1),
    /// Signed 16-bit integer.
    I16 = (25, 1, 2),
    /// Signed 32-bit integer.
    I32 = (26, 1, 4),
    /// Signed 64-bit integer.
    I64 = (27, 1, 8),
    /// 64-bit IEEE 754 float.
    F64 = (28, 1, 8),
    /// 1-bit importance quantization, M (256 elements, 56 bytes).
    IQ1_M = (29, 256, 56),
    /// 16-bit brain float.
    BF16 = (30, 1, 2),
    /// 1.69-bit ternary quantization (256 elements, 54 bytes).
    TQ1_0 = (34, 256, 54),
    /// 2.06-bit ternary quantization (256 elements, 66 bytes).
    TQ2_0 = (35, 256, 66),
    /// Microscaling 4-bit float, 1 block of 32 elements with E8M0 scale (17 bytes).
    MXFP4 = (39, 32, 17),
    /// NVIDIA 4-bit float, 4 blocks of 16 elements with E4M3 scales (64 elements, 36 bytes).
    NVFP4 = (40, 64, 36),
    /// 1-bit quantization (128 elements, 18 bytes).
    Q1_0 = (41, 128, 18),
    /// 2-bit quantization (64 elements, 18 bytes).
    Q2_0 = (42, 64, 18),
    /// 8-bit float, 4 exponent and 3 mantissa bits.
    F8_E4M3 = (43, 1, 1),
    /// Packed ternary quantization, group 128 (128 elements, 28 bytes).
    PTQ1_0 = (143, 128, 28),
}

impl Dtype {
    /// Computes the byte length required for a tensor with GGML `dimensions`
    /// (`dimensions[0]` innermost).
    ///
    /// # Errors
    ///
    /// Fails if a dimension exceeds `i64::MAX`, if `dimensions[0]` is not a
    /// multiple of [`block_elements`](Self::block_elements), or if the size
    /// overflows `u64`.
    pub fn byte_len(self, dimensions: &[u64]) -> Result<u64, LayoutError> {
        let mut elements: u64 = 1;
        for &dim in dimensions {
            if dim > i64::MAX as u64 {
                return Err(LayoutError::DimensionTooLarge { dim });
            }
            elements = elements.checked_mul(dim).ok_or(LayoutError::SizeOverflow)?;
        }

        let block_elements = self.block_elements();
        let block_bytes = self.block_bytes();
        let Some((&first, rest)) = dimensions.split_first() else {
            if self.is_quantized() {
                return Err(LayoutError::BlockMultiple {
                    dim: 1,
                    block: block_elements,
                });
            }
            return Ok(block_bytes);
        };

        if first % block_elements != 0 {
            return Err(LayoutError::BlockMultiple {
                dim: first,
                block: block_elements,
            });
        }
        if elements == 0 {
            return Ok(0);
        }

        let blocks_per_row = first / block_elements;
        let rows = rest
            .iter()
            .try_fold(1_u64, |acc, &d| acc.checked_mul(d))
            .ok_or(LayoutError::SizeOverflow)?;
        blocks_per_row
            .checked_mul(rows)
            .and_then(|blocks| blocks.checked_mul(block_bytes))
            .ok_or(LayoutError::SizeOverflow)
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

impl FromStr for Dtype {
    type Err = UnknownDtype;

    fn from_str(name: &str) -> Result<Self, UnknownDtype> {
        Dtype::ALL
            .iter()
            .copied()
            .find(|dtype| dtype.as_str() == name)
            .ok_or_else(|| UnknownDtype(name.to_owned()))
    }
}

/// The error for a dtype name that does not exist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownDtype(String);

impl fmt::Display for UnknownDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown dtype `{}`", self.0)
    }
}

impl std::error::Error for UnknownDtype {}

mod sealed {
    pub trait Sealed: Sized {
        /// Reads one value from exactly `size_of::<Self>()` little-endian bytes.
        fn from_le(bytes: &[u8]) -> Self;
    }
}

/// A Rust type with the same layout as an unquantized GGUF [`Dtype`].
///
/// This trait is sealed: only this crate implements it.
pub trait Element: sealed::Sealed + Pod {
    /// The matching dtype.
    const DTYPE: Dtype;
}

macro_rules! elements {
    ($($(#[$attr:meta])* $type:ty => $dtype:ident,)*) => {$(
        $(#[$attr])*
        impl sealed::Sealed for $type {
            fn from_le(bytes: &[u8]) -> Self {
                <$type>::from_le_bytes(bytes.try_into().expect("one element"))
            }
        }

        $(#[$attr])*
        impl Element for $type {
            const DTYPE: Dtype = Dtype::$dtype;
        }
    )*};
}

elements! {
    i8 => I8,
    i16 => I16,
    i32 => I32,
    i64 => I64,
    f32 => F32,
    f64 => F64,
    #[cfg(feature = "half")]
    half::f16 => F16,
    #[cfg(feature = "half")]
    half::bf16 => BF16,
}
