use std::collections::HashMap;

/// The wire type tag of a GGUF metadata value (`gguf_metadata_value_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ValueType {
    /// 8-bit unsigned integer (`0`).
    U8,
    /// 8-bit signed integer (`1`).
    I8,
    /// 16-bit unsigned integer (`2`).
    U16,
    /// 16-bit signed integer (`3`).
    I16,
    /// 32-bit unsigned integer (`4`).
    U32,
    /// 32-bit signed integer (`5`).
    I32,
    /// 32-bit IEEE 754 float (`6`).
    F32,
    /// 1-byte boolean (`7`).
    Bool,
    /// Length-prefixed UTF-8 string (`8`).
    String,
    /// Homogeneous array (`9`).
    Array,
    /// 64-bit unsigned integer (`10`).
    U64,
    /// 64-bit signed integer (`11`).
    I64,
    /// 64-bit IEEE 754 float (`12`).
    F64,
}

impl ValueType {
    /// The numeric wire ID (`0..=12`).
    pub const fn id(self) -> u32 {
        match self {
            Self::U8 => 0,
            Self::I8 => 1,
            Self::U16 => 2,
            Self::I16 => 3,
            Self::U32 => 4,
            Self::I32 => 5,
            Self::F32 => 6,
            Self::Bool => 7,
            Self::String => 8,
            Self::Array => 9,
            Self::U64 => 10,
            Self::I64 => 11,
            Self::F64 => 12,
        }
    }

    /// Parses a numeric wire ID (`0..=12`).
    pub const fn from_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::U8),
            1 => Some(Self::I8),
            2 => Some(Self::U16),
            3 => Some(Self::I16),
            4 => Some(Self::U32),
            5 => Some(Self::I32),
            6 => Some(Self::F32),
            7 => Some(Self::Bool),
            8 => Some(Self::String),
            9 => Some(Self::Array),
            10 => Some(Self::U64),
            11 => Some(Self::I64),
            12 => Some(Self::F64),
            _ => None,
        }
    }

    /// Fixed byte size for scalar types, or `None` for strings and arrays.
    pub const fn scalar_bytes(self) -> Option<u64> {
        match self {
            Self::U8 | Self::I8 | Self::Bool => Some(1),
            Self::U16 | Self::I16 => Some(2),
            Self::U32 | Self::I32 | Self::F32 => Some(4),
            Self::U64 | Self::I64 | Self::F64 => Some(8),
            Self::String | Self::Array => None,
        }
    }

    /// Minimum serialized bytes for one element of this type (used for bounds checks).
    pub const fn min_bytes(self) -> u64 {
        match self.scalar_bytes() {
            Some(size) => size,
            // String: 8-byte length prefix.
            None if matches!(self, Self::String) => 8,
            // Nested array: 4-byte element type + 8-byte length.
            None => 12,
        }
    }
}

/// A typed, homogeneous GGUF metadata array.
///
/// Storing primitive arrays as typed `Vec`s avoids per-element enum overhead on
/// large tokenizer tables (such as 256k-entry score and token-type arrays).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Array {
    /// Array of `u8`.
    U8(Vec<u8>),
    /// Array of `i8`.
    I8(Vec<i8>),
    /// Array of `u16`.
    U16(Vec<u16>),
    /// Array of `i16`.
    I16(Vec<i16>),
    /// Array of `u32`.
    U32(Vec<u32>),
    /// Array of `i32`.
    I32(Vec<i32>),
    /// Array of `f32`.
    F32(Vec<f32>),
    /// Array of `bool`.
    Bool(Vec<bool>),
    /// Array of UTF-8 strings.
    String(Vec<String>),
    /// Array of nested arrays (`Conformance::Spec` only).
    Nested(Vec<Array>),
    /// Array of `u64`.
    U64(Vec<u64>),
    /// Array of `i64`.
    I64(Vec<i64>),
    /// Array of `f64`.
    F64(Vec<f64>),
}

impl Array {
    /// The element [`ValueType`] of this array.
    pub fn element_type(&self) -> ValueType {
        match self {
            Self::U8(_) => ValueType::U8,
            Self::I8(_) => ValueType::I8,
            Self::U16(_) => ValueType::U16,
            Self::I16(_) => ValueType::I16,
            Self::U32(_) => ValueType::U32,
            Self::I32(_) => ValueType::I32,
            Self::F32(_) => ValueType::F32,
            Self::Bool(_) => ValueType::Bool,
            Self::String(_) => ValueType::String,
            Self::Nested(_) => ValueType::Array,
            Self::U64(_) => ValueType::U64,
            Self::I64(_) => ValueType::I64,
            Self::F64(_) => ValueType::F64,
        }
    }

    /// Number of elements in the array.
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::String(v) => v.len(),
            Self::Nested(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    /// Whether the array has zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows string elements, if this is [`Array::String`].
    pub fn as_strings(&self) -> Option<&[String]> {
        match self {
            Self::String(v) => Some(v),
            _ => None,
        }
    }

    /// Borrows `f32` elements, if this is [`Array::F32`].
    pub fn as_f32s(&self) -> Option<&[f32]> {
        match self {
            Self::F32(v) => Some(v),
            _ => None,
        }
    }

    /// Borrows `i32` elements, if this is [`Array::I32`].
    pub fn as_i32s(&self) -> Option<&[i32]> {
        match self {
            Self::I32(v) => Some(v),
            _ => None,
        }
    }

    /// Borrows `u32` elements, if this is [`Array::U32`].
    pub fn as_u32s(&self) -> Option<&[u32]> {
        match self {
            Self::U32(v) => Some(v),
            _ => None,
        }
    }
}

/// A typed GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Value {
    /// 8-bit unsigned integer.
    U8(u8),
    /// 8-bit signed integer.
    I8(i8),
    /// 16-bit unsigned integer.
    U16(u16),
    /// 16-bit signed integer.
    I16(i16),
    /// 32-bit unsigned integer.
    U32(u32),
    /// 32-bit signed integer.
    I32(i32),
    /// 32-bit IEEE 754 float.
    F32(f32),
    /// Boolean.
    Bool(bool),
    /// UTF-8 string.
    String(String),
    /// Homogeneous array.
    Array(Array),
    /// 64-bit unsigned integer.
    U64(u64),
    /// 64-bit signed integer.
    I64(i64),
    /// 64-bit IEEE 754 float.
    F64(f64),
    /// An array whose elements were skipped during parsing via
    /// [`ReadOptions::skip_arrays`](crate::ReadOptions::skip_arrays) or
    /// [`ReadOptions::skip_arrays_over`](crate::ReadOptions::skip_arrays_over).
    Skipped {
        /// The element type of the skipped array.
        element_type: ValueType,
        /// The number of elements in the skipped array.
        len: u64,
    },
}

impl Value {
    /// The wire [`ValueType`] of this value.
    pub fn value_type(&self) -> ValueType {
        match self {
            Self::U8(_) => ValueType::U8,
            Self::I8(_) => ValueType::I8,
            Self::U16(_) => ValueType::U16,
            Self::I16(_) => ValueType::I16,
            Self::U32(_) => ValueType::U32,
            Self::I32(_) => ValueType::I32,
            Self::F32(_) => ValueType::F32,
            Self::Bool(_) => ValueType::Bool,
            Self::String(_) => ValueType::String,
            Self::Array(_) | Self::Skipped { .. } => ValueType::Array,
            Self::U64(_) => ValueType::U64,
            Self::I64(_) => ValueType::I64,
            Self::F64(_) => ValueType::F64,
        }
    }

    /// Returns this value as a `&str`, if it is [`Value::String`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// Returns this value as a `bool`, if it is [`Value::Bool`].
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns this value as a `u32`, if it is [`Value::U32`].
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns this value as a `u64`, if it is [`Value::U64`].
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns this value as a `u64` if it is any unsigned integer (`u8`, `u16`, `u32`, `u64`).
    ///
    /// The GGUF specification recommends readers accept both `u32` and `u64`
    /// for counts and lengths.
    pub fn as_count(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(u64::from(*v)),
            Self::U16(v) => Some(u64::from(*v)),
            Self::U32(v) => Some(u64::from(*v)),
            Self::U64(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns this value as an `i32`, if it is [`Value::I32`].
    pub fn as_i32(&self) -> Option<i32> {
        match self {
            Self::I32(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns this value as an `i64`, if it is [`Value::I64`].
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::I64(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns this value as an `f32`, if it is [`Value::F32`].
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns this value as an `f64`, if it is [`Value::F64`].
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns this value as an [`Array`], if it is [`Value::Array`].
    pub fn as_array(&self) -> Option<&Array> {
        match self {
            Self::Array(array) => Some(array),
            _ => None,
        }
    }
}

macro_rules! impl_from_value {
    ($($ty:ty => $variant:ident,)*) => {$(
        impl From<$ty> for Value {
            fn from(value: $ty) -> Self {
                Self::$variant(value)
            }
        }
    )*};
}

impl_from_value! {
    u8 => U8,
    i8 => I8,
    u16 => U16,
    i16 => I16,
    u32 => U32,
    i32 => I32,
    f32 => F32,
    bool => Bool,
    String => String,
    Array => Array,
    u64 => U64,
    i64 => I64,
    f64 => F64,
}

impl From<&str> for Value {
    fn from(value: &str) -> Self {
        Self::String(value.to_owned())
    }
}

macro_rules! impl_from_array {
    ($($ty:ty => $variant:ident,)*) => {$(
        impl From<Vec<$ty>> for Array {
            fn from(value: Vec<$ty>) -> Self {
                Self::$variant(value)
            }
        }

        impl From<Vec<$ty>> for Value {
            fn from(value: Vec<$ty>) -> Self {
                Self::Array(Array::$variant(value))
            }
        }
    )*};
}

impl_from_array! {
    u8 => U8,
    i8 => I8,
    u16 => U16,
    i16 => I16,
    u32 => U32,
    i32 => I32,
    f32 => F32,
    bool => Bool,
    String => String,
    u64 => U64,
    i64 => I64,
    f64 => F64,
}

/// The ordered key-value metadata table from a GGUF header.
///
/// Preserves file order while supporting O(1) lookup by key.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Metadata {
    entries: Vec<(String, Value)>,
    index: HashMap<String, usize>,
}

impl Metadata {
    /// Creates an empty metadata table.
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            index: HashMap::with_capacity(capacity),
        }
    }

    pub(crate) fn insert_unique(&mut self, key: String, value: Value) -> bool {
        if self.index.contains_key(&key) {
            return false;
        }
        let pos = self.entries.len();
        self.index.insert(key.clone(), pos);
        self.entries.push((key, value));
        true
    }

    /// Number of key-value pairs.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether there are no key-value pairs.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether `key` is present.
    pub fn contains_key(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    /// Looks up a value by key.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.index.get(key).map(|&pos| &self.entries[pos].1)
    }

    /// Every key-value pair, in file order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &Value)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Reads a string value.
    pub fn str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    /// Reads a boolean value.
    pub fn bool(&self, key: &str) -> Option<bool> {
        self.get(key)?.as_bool()
    }

    /// Reads a `u32` value.
    pub fn u32(&self, key: &str) -> Option<u32> {
        self.get(key)?.as_u32()
    }

    /// Reads a `u64` value.
    pub fn u64(&self, key: &str) -> Option<u64> {
        self.get(key)?.as_u64()
    }

    /// Reads any unsigned integer (`u8`, `u16`, `u32`, or `u64`) as `u64`.
    pub fn count(&self, key: &str) -> Option<u64> {
        self.get(key)?.as_count()
    }

    /// Reads an `i32` value.
    pub fn i32(&self, key: &str) -> Option<i32> {
        self.get(key)?.as_i32()
    }

    /// Reads an `i64` value.
    pub fn i64(&self, key: &str) -> Option<i64> {
        self.get(key)?.as_i64()
    }

    /// Reads an `f32` value.
    pub fn f32(&self, key: &str) -> Option<f32> {
        self.get(key)?.as_f32()
    }

    /// Reads an `f64` value.
    pub fn f64(&self, key: &str) -> Option<f64> {
        self.get(key)?.as_f64()
    }

    /// Reads an array value.
    pub fn array(&self, key: &str) -> Option<&Array> {
        self.get(key)?.as_array()
    }

    /// Reads a string array value.
    pub fn strings(&self, key: &str) -> Option<&[String]> {
        self.array(key)?.as_strings()
    }

    /// Reads an `f32` array value.
    pub fn f32s(&self, key: &str) -> Option<&[f32]> {
        self.array(key)?.as_f32s()
    }

    /// Reads an `i32` array value.
    pub fn i32s(&self, key: &str) -> Option<&[i32]> {
        self.array(key)?.as_i32s()
    }

    /// Reads a `u32` array value.
    pub fn u32s(&self, key: &str) -> Option<&[u32]> {
        self.array(key)?.as_u32s()
    }

    /// Returns `general.architecture`, if present and a string.
    pub fn arch(&self) -> Option<&str> {
        self.str("general.architecture")
    }

    /// Looks up `"{arch}.{suffix}"` using `general.architecture`.
    pub fn arch_get(&self, suffix: &str) -> Option<&Value> {
        let arch = self.arch()?;
        self.get(&format!("{arch}.{suffix}"))
    }

    /// Reads `"{arch}.{suffix}"` as a string.
    pub fn arch_str(&self, suffix: &str) -> Option<&str> {
        self.arch_get(suffix)?.as_str()
    }

    /// Reads `"{arch}.{suffix}"` as any unsigned integer count (`u64`).
    pub fn arch_count(&self, suffix: &str) -> Option<u64> {
        self.arch_get(suffix)?.as_count()
    }

    /// Reads `"{arch}.{suffix}"` as an `f32`.
    pub fn arch_f32(&self, suffix: &str) -> Option<f32> {
        self.arch_get(suffix)?.as_f32()
    }

    /// Reads `"{arch}.{suffix}"` as a `bool`.
    pub fn arch_bool(&self, suffix: &str) -> Option<bool> {
        self.arch_get(suffix)?.as_bool()
    }
}
