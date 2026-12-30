#![allow(dead_code)]

use gguf::{Dtype, ValueType};

/// Low-level binary builder for crafting valid and intentionally malformed GGUF fixtures.
#[derive(Default)]
pub struct RawBuilder {
    pub bytes: Vec<u8>,
}

impl RawBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_bytes(&mut self, data: &[u8]) -> &mut Self {
        self.bytes.extend_from_slice(data);
        self
    }

    pub fn push_u8(&mut self, v: u8) -> &mut Self {
        self.bytes.push(v);
        self
    }

    pub fn push_u16(&mut self, v: u16) -> &mut Self {
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub fn push_u32(&mut self, v: u32) -> &mut Self {
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub fn push_i32(&mut self, v: i32) -> &mut Self {
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub fn push_f32(&mut self, v: f32) -> &mut Self {
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub fn push_u64(&mut self, v: u64) -> &mut Self {
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub fn push_str(&mut self, s: &str) -> &mut Self {
        self.push_u64(s.len() as u64);
        self.push_bytes(s.as_bytes())
    }

    pub fn push_header(&mut self, version: u32, n_tensors: u64, n_kv: u64) -> &mut Self {
        self.push_bytes(b"GGUF")
            .push_u32(version)
            .push_u64(n_tensors)
            .push_u64(n_kv)
    }

    pub fn push_kv_u32(&mut self, key: &str, value: u32) -> &mut Self {
        self.push_str(key)
            .push_u32(ValueType::U32.id())
            .push_u32(value)
    }

    pub fn push_kv_bool_raw(&mut self, key: &str, byte: u8) -> &mut Self {
        self.push_str(key)
            .push_u32(ValueType::Bool.id())
            .push_u8(byte)
    }

    pub fn push_kv_str(&mut self, key: &str, value: &str) -> &mut Self {
        self.push_str(key)
            .push_u32(ValueType::String.id())
            .push_str(value)
    }

    pub fn push_tensor_info(
        &mut self,
        name: &str,
        dims: &[u64],
        dtype: Dtype,
        offset: u64,
    ) -> &mut Self {
        self.push_str(name).push_u32(dims.len() as u32);
        for &d in dims {
            self.push_u64(d);
        }
        self.push_u32(dtype.id()).push_u64(offset)
    }

    pub fn pad_to(&mut self, alignment: usize, byte: u8) -> &mut Self {
        let rem = self.bytes.len() % alignment;
        if rem != 0 {
            self.bytes
                .resize(self.bytes.len() + (alignment - rem), byte);
        }
        self
    }

    pub fn finish(self) -> Vec<u8> {
        self.bytes
    }
}
