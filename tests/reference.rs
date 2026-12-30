//! Tests every documented difference between `Conformance::Spec` and
//! `Conformance::Reference`.

mod common;

use common::RawBuilder;
use gguf::{Conformance, Dtype, Error, Gguf, Header, LayoutError, ValueType};

#[test]
fn uppercase_and_hyphen_keys_allowed_in_reference() {
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1)
        .push_kv_str("Custom-Vendor.ModelName", "demo");
    let raw = b.finish();

    assert!(matches!(
        Header::from_bytes_with(&raw, Conformance::Spec),
        Err(Error::InvalidKey { .. })
    ));
    let header = Header::from_bytes_with(&raw, Conformance::Reference).unwrap();
    assert_eq!(
        header.metadata().str("Custom-Vendor.ModelName"),
        Some("demo")
    );
}

#[test]
fn non_binary_bool_allowed_in_reference() {
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1).push_kv_bool_raw("general.flag", 42);
    let raw = b.finish();

    assert!(matches!(
        Header::from_bytes_with(&raw, Conformance::Spec),
        Err(Error::InvalidBool(42))
    ));
    let header = Header::from_bytes_with(&raw, Conformance::Reference).unwrap();
    assert_eq!(header.metadata().bool("general.flag"), Some(true));
}

#[test]
fn non_zero_padding_allowed_in_reference() {
    let mut b = RawBuilder::new();
    b.push_header(3, 1, 0)
        .push_tensor_info("w", &[4], Dtype::F32, 0)
        .pad_to(32, 0x55)
        .push_bytes(&[0_u8; 16]);
    let raw = b.finish();

    assert!(matches!(
        Gguf::from_bytes_with(&raw, Conformance::Spec),
        Err(Error::NonZeroPadding)
    ));
    let file = Gguf::from_bytes_with(&raw, Conformance::Reference).unwrap();
    assert_eq!(file.tensor("w").unwrap().data().len(), 16);
}

#[test]
fn alignment_power_of_two_vs_multiple_of_eight() {
    // Alignment 4: power of two (Reference OK), not multiple of 8 (Spec Err).
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1).push_kv_u32("general.alignment", 4);
    let raw4 = b.finish();
    assert!(Header::from_bytes_with(&raw4, Conformance::Spec).is_err());
    assert_eq!(
        Header::from_bytes_with(&raw4, Conformance::Reference)
            .unwrap()
            .alignment(),
        4
    );

    // Alignment 24: multiple of 8 (Spec OK), not power of two (Reference Err).
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1).push_kv_u32("general.alignment", 24);
    let raw24 = b.finish();
    assert_eq!(
        Header::from_bytes_with(&raw24, Conformance::Spec)
            .unwrap()
            .alignment(),
        24
    );
    assert!(Header::from_bytes_with(&raw24, Conformance::Reference).is_err());
}

#[test]
fn tensor_name_len_64_spec_vs_reference() {
    let name64 = "x".repeat(64);
    let mut b = RawBuilder::new();
    b.push_header(3, 1, 0)
        .push_tensor_info(&name64, &[4], Dtype::F32, 0)
        .pad_to(32, 0)
        .push_bytes(&[0_u8; 16]);
    let raw = b.finish();

    assert!(Gguf::from_bytes_with(&raw, Conformance::Spec).is_ok());
    assert!(matches!(
        Gguf::from_bytes_with(&raw, Conformance::Reference),
        Err(Error::InvalidKey { .. })
    ));
}

#[test]
fn nested_array_rejected_in_reference() {
    let mut b = RawBuilder::new();
    b.push_header(3, 0, 1)
        .push_str("a.nested")
        .push_u32(ValueType::Array.id())
        .push_u32(ValueType::Array.id())
        .push_u64(1)
        .push_u32(ValueType::U32.id())
        .push_u64(1)
        .push_u32(7);
    let raw = b.finish();

    assert!(Header::from_bytes_with(&raw, Conformance::Spec).is_ok());
    assert!(matches!(
        Header::from_bytes_with(&raw, Conformance::Reference),
        Err(Error::NestedArray { .. })
    ));
}

#[test]
fn non_sequential_offsets_spec_ok_reference_err() {
    // Two non-overlapping aligned tensors listed in reverse offset order.
    let mut b = RawBuilder::new();
    b.push_header(3, 2, 0)
        .push_tensor_info("second", &[4], Dtype::F32, 32)
        .push_tensor_info("first", &[4], Dtype::F32, 0)
        .pad_to(32, 0)
        .push_bytes(&[1_u8; 16])
        .push_bytes(&[0_u8; 16])
        .push_bytes(&[2_u8; 16]);
    let raw = b.finish();

    let file = Gguf::from_bytes_with(&raw, Conformance::Spec).unwrap();
    assert_eq!(file.tensor("first").unwrap().data(), &[1_u8; 16]);
    assert_eq!(file.tensor("second").unwrap().data(), &[2_u8; 16]);

    assert!(matches!(
        Gguf::from_bytes_with(&raw, Conformance::Reference),
        Err(Error::Layout {
            source: LayoutError::Offsets,
            ..
        })
    ));
}
