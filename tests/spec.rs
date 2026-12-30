//! Format rule tests keyed to `SPEC.md` (H1–H4, M1–M8, T1–T6, D1–D5).

mod common;

use common::RawBuilder;
use gguf::{Conformance, Dtype, Error, Gguf, Header, LayoutError, ValueType};

#[test]
fn h1_magic() {
    let mut b = RawBuilder::new();
    b.push_bytes(b"NOPE").push_u32(3).push_u64(0).push_u64(0);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::InvalidMagic(_))
    ));

    assert!(matches!(
        Header::from_bytes(b"GGU"),
        Err(Error::UnexpectedEof)
    ));
}

#[test]
fn h2_version_and_endianness() {
    for bad in [0_u32, 1, 4, 99] {
        let mut b = RawBuilder::new();
        b.push_header(bad, 0, 0);
        assert!(
            matches!(Header::from_bytes(&b.finish()), Err(Error::UnsupportedVersion(v)) if v == bad)
        );
    }

    // Big-endian v3 reads as 0x0300_0000 in LE.
    let mut b = RawBuilder::new();
    b.push_header(0x0300_0000, 0, 0);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::UnsupportedEndianness {
            raw_version: 0x0300_0000
        })
    ));

    // Both v2 and v3 are accepted.
    for ok in [2_u32, 3] {
        let mut b = RawBuilder::new();
        b.push_header(ok, 0, 0);
        let h = Header::from_bytes(&b.finish()).unwrap();
        assert_eq!(h.version(), ok);
    }
}

#[test]
fn h3_h4_counts_bounded_before_alloc() {
    // Huge kv_count in a tiny 24-byte buffer must fail without allocating.
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1_000_000_000);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::LimitExceeded {
            what: "metadata_kv_count",
            ..
        })
    ));

    // Negative signed i64 count (> i64::MAX).
    let mut b = RawBuilder::new();
    b.push_header(3, u64::MAX, 0);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::LimitExceeded {
            what: "tensor_count",
            ..
        })
    ));

    // Huge string length in a tiny file (16 trailing bytes so kv_count=1 passes header bound).
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1).push_u64(500_000_000).push_u64(0);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::UnexpectedEof)
    ));
}

#[test]
fn m1_m2_metadata_keys() {
    // Empty key rejected.
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1).push_kv_u32("", 1);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::InvalidKey { .. })
    ));

    // NUL byte in key rejected.
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1).push_kv_u32("a\0b", 1);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::InvalidKey { .. })
    ));

    // Duplicate key rejected.
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 2)
        .push_kv_u32("general.a", 1)
        .push_kv_u32("general.a", 2);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::DuplicateKey { .. })
    ));

    // Uppercase / hyphenated key rejected in Spec.
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1).push_kv_u32("General.My-Key", 1);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::InvalidKey { .. })
    ));
}

#[test]
fn m3_m4_value_types_and_bool() {
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1).push_str("a.b").push_u32(99);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::InvalidValueType(99))
    ));

    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1).push_kv_bool_raw("a.flag", 2);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::InvalidBool(2))
    ));
}

#[test]
fn m5_invalid_utf8_string() {
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1)
        .push_str("a.text")
        .push_u32(ValueType::String.id())
        .push_u64(2)
        .push_bytes(&[0xff, 0xfe]);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::InvalidUtf8(_))
    ));
}

#[test]
fn m6_m7_nested_array_allowed_in_spec_and_depth_capped() {
    // 1-level nested array: [[1, 2], [3]]
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1)
        .push_str("a.nested")
        .push_u32(ValueType::Array.id())
        .push_u32(ValueType::Array.id())
        .push_u64(2)
        .push_u32(ValueType::U32.id())
        .push_u64(2)
        .push_u32(1)
        .push_u32(2)
        .push_u32(ValueType::U32.id())
        .push_u64(1)
        .push_u32(3);
    let bytes = b.finish();
    let h = Header::from_bytes_with(&bytes, Conformance::Spec).unwrap();
    assert_eq!(h.metadata().array("a.nested").unwrap().len(), 2);

    // Excessively deep nesting rejected.
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1)
        .push_str("a.deep")
        .push_u32(ValueType::Array.id());
    for _ in 0..20 {
        b.push_u32(ValueType::Array.id()).push_u64(1);
    }
    b.push_u32(ValueType::U8.id()).push_u64(0);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::NestedArray { .. })
    ));
}

#[test]
fn m8_alignment_rules() {
    // Wrong type for general.alignment.
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1)
        .push_kv_str("general.alignment", "32");
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::ValueTypeMismatch { .. })
    ));

    // Alignment 0 or non-multiple of 8 rejected in Spec.
    for bad in [0_u32, 4, 12] {
        let mut b = RawBuilder::new();
        b.push_header(3, 0, 1).push_kv_u32("general.alignment", bad);
        assert!(matches!(
            Header::from_bytes(&b.finish()),
            Err(Error::InvalidAlignment { .. })
        ));
    }

    // Multiple of 8 (e.g. 24) accepted in Spec.
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1).push_kv_u32("general.alignment", 24);
    assert_eq!(Header::from_bytes(&b.finish()).unwrap().alignment(), 24);
}

#[test]
fn t1_t2_t3_t4_t5_t6_tensor_validation() {
    // T1: duplicate tensor name.
    let mut b = RawBuilder::new();
    b.push_header(3, 2, 0)
        .push_tensor_info("w", &[4], Dtype::F32, 0)
        .push_tensor_info("w", &[4], Dtype::F32, 32);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::DuplicateTensor { .. })
    ));

    // T2: 65-byte tensor name rejected in Spec.
    let long_name = "a".repeat(65);
    let mut b = RawBuilder::new();
    b.push_header(3, 1, 0)
        .push_tensor_info(&long_name, &[4], Dtype::F32, 0);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::InvalidKey { .. })
    ));

    // T3: 5 dimensions rejected.
    let mut b = RawBuilder::new();
    b.push_header(3, 1, 0)
        .push_tensor_info("w", &[1, 1, 1, 1, 1], Dtype::F32, 0);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::Layout {
            source: LayoutError::TooManyDimensions { n_dims: 5 },
            ..
        })
    ));

    // T4: removed ggml_type IDs rejected.
    for removed in [4_u32, 5, 31, 32, 33, 36, 37, 38, 44, 142, 144] {
        assert!(
            Dtype::from_id(removed).is_none(),
            "ID {removed} must be rejected"
        );
        let mut b = RawBuilder::new();
        b.push_header(3, 1, 0)
            .push_str("w")
            .push_u32(1)
            .push_u64(32)
            .push_u32(removed)
            .push_u64(0);
        assert!(matches!(
            Header::from_bytes(&b.finish()),
            Err(Error::UnknownDtypeId { id, .. }) if id == removed
        ));
    }

    // T5: Q4_K requires innermost dim multiple of 256.
    let mut b = RawBuilder::new();
    b.push_header(3, 1, 0)
        .push_tensor_info("w", &[128, 2], Dtype::Q4_K, 0);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::Layout {
            source: LayoutError::BlockMultiple {
                dim: 128,
                block: 256
            },
            ..
        })
    ));

    // T6: overflow even with trailing 0 dimension.
    assert_eq!(
        Dtype::F32.byte_len(&[i64::MAX as u64, 4, 0]),
        Err(LayoutError::SizeOverflow)
    );
}

#[test]
fn d1_d2_d3_d5_data_layout() {
    // D1: vocab-only file (0 tensors) requires no trailing padding.
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1)
        .push_kv_str("general.architecture", "llama");
    let raw = b.finish();
    let gguf = Gguf::from_bytes(&raw).unwrap();
    assert_eq!(gguf.tensors().len(), 0);

    // D2: unaligned tensor offset.
    let mut b = RawBuilder::new();
    b.push_header(3, 1, 0)
        .push_tensor_info("w", &[4], Dtype::F32, 16);
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::Layout {
            source: LayoutError::UnalignedOffset {
                offset: 16,
                alignment: 32
            },
            ..
        })
    ));

    // D3: overlapping tensors.
    let mut b = RawBuilder::new();
    b.push_header(3, 2, 0)
        .push_tensor_info("a", &[16], Dtype::F32, 0) // 64 bytes
        .push_tensor_info("b", &[4], Dtype::F32, 32); // overlaps [0, 64)
    assert!(matches!(
        Header::from_bytes(&b.finish()),
        Err(Error::Layout {
            source: LayoutError::Offsets,
            ..
        })
    ));

    // D3: tensor extends past EOF.
    let mut b = RawBuilder::new();
    b.push_header(3, 1, 0)
        .push_tensor_info("w", &[4], Dtype::F32, 0)
        .pad_to(32, 0)
        .push_bytes(&[0_u8; 8]); // needs 16
    assert!(matches!(
        Gguf::from_bytes(&b.finish()),
        Err(Error::Layout {
            source: LayoutError::PastEnd { .. },
            ..
        })
    ));

    // D5: non-zero padding rejected in Spec.
    let mut b = RawBuilder::new();
    b.push_header(3, 1, 0)
        .push_tensor_info("w", &[4], Dtype::F32, 0)
        .pad_to(32, 0xaa)
        .push_bytes(&[0_u8; 16]);
    assert!(matches!(
        Gguf::from_bytes(&b.finish()),
        Err(Error::NonZeroPadding)
    ));
}

#[test]
fn all_37_active_dtypes_round_trip() {
    assert_eq!(Dtype::ALL.len(), 37);
    for &dtype in Dtype::ALL {
        assert_eq!(Dtype::from_id(dtype.id()), Some(dtype));
        assert_eq!(dtype.as_str().parse::<Dtype>().unwrap(), dtype);
        let one_block = dtype.byte_len(&[dtype.block_elements()]).unwrap();
        assert_eq!(one_block, dtype.block_bytes(), "{dtype}");
        let two_by_three = dtype.byte_len(&[dtype.block_elements() * 2, 3]).unwrap();
        assert_eq!(two_by_three, dtype.block_bytes() * 6, "{dtype}");
    }
    // Spot-check newer 2026 formats.
    assert_eq!(Dtype::MXFP4.id(), 39);
    assert_eq!(Dtype::MXFP4.byte_len(&[32]).unwrap(), 17);
    assert_eq!(Dtype::NVFP4.id(), 40);
    assert_eq!(Dtype::NVFP4.byte_len(&[64]).unwrap(), 36);
    assert_eq!(Dtype::F8_E4M3.id(), 43);
    assert_eq!(Dtype::F8_E4M3.byte_len(&[16, 8]).unwrap(), 128);
    assert_eq!(Dtype::PTQ1_0.id(), 143);
    assert_eq!(Dtype::PTQ1_0.byte_len(&[128]).unwrap(), 28);
}
