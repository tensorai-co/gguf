//! Tests all metadata value/array types, skip_arrays, and Element conversions.

use std::borrow::Cow;

use gguf::{Array, Dtype, Error, Gguf, Header, ReadOptions, TensorView, Value, ValueType, Writer};

#[test]
fn all_metadata_value_and_array_types_round_trip() {
    let mut w = Writer::new();
    w.metadata("general.architecture", "qwen3")
        .metadata("t.u8", 7_u8)
        .metadata("t.i8", -7_i8)
        .metadata("t.u16", 300_u16)
        .metadata("t.i16", -300_i16)
        .metadata("t.u32", 100_000_u32)
        .metadata("t.i32", -100_000_i32)
        .metadata("t.f32", 1.5_f32)
        .metadata("t.bool", true)
        .metadata("t.str", "hello\0world") // NUL allowed in string values
        .metadata("t.u64", 9_000_000_000_u64)
        .metadata("t.i64", -9_000_000_000_i64)
        .metadata("t.f64", 3.25_f64)
        .metadata("qwen3.block_count", 28_u32)
        .metadata("qwen3.rope_theta", 1_000_000.0_f32)
        .metadata("qwen3.tie_embeddings", false)
        .metadata("arr.u8", vec![1_u8, 2, 3])
        .metadata("arr.i32", vec![-1_i32, 0, 1])
        .metadata("arr.f32", vec![0.25_f32, 0.5, 0.75])
        .metadata("arr.bool", vec![true, false, true])
        .metadata(
            "arr.str",
            vec!["a".to_owned(), "bc".to_owned(), "def".to_owned()],
        );

    let bytes = w.to_vec().unwrap();
    let header = Header::from_bytes(&bytes).unwrap();
    let m = header.metadata();

    assert_eq!(m.arch(), Some("qwen3"));
    assert_eq!(m.arch_count("block_count"), Some(28));
    assert_eq!(m.arch_f32("rope_theta"), Some(1_000_000.0));
    assert_eq!(m.arch_bool("tie_embeddings"), Some(false));
    assert_eq!(m.get("t.u8"), Some(&Value::U8(7)));
    assert_eq!(m.get("t.i8"), Some(&Value::I8(-7)));
    assert_eq!(m.u32("t.u32"), Some(100_000));
    assert_eq!(m.i32("t.i32"), Some(-100_000));
    assert_eq!(m.f32("t.f32"), Some(1.5));
    assert_eq!(m.bool("t.bool"), Some(true));
    assert_eq!(m.str("t.str"), Some("hello\0world"));
    assert_eq!(m.u64("t.u64"), Some(9_000_000_000));
    assert_eq!(m.i64("t.i64"), Some(-9_000_000_000));
    assert_eq!(m.f64("t.f64"), Some(3.25));
    assert_eq!(m.count("t.u32"), Some(100_000));
    assert_eq!(m.count("t.u64"), Some(9_000_000_000));
    assert_eq!(m.i32s("arr.i32"), Some(&[-1, 0, 1][..]));
    assert_eq!(m.f32s("arr.f32"), Some(&[0.25, 0.5, 0.75][..]));
    assert_eq!(
        m.strings("arr.str"),
        Some(&["a".to_owned(), "bc".to_owned(), "def".to_owned()][..])
    );

    // Skip arrays over length 2 -> arr.* become Value::Skipped while scalars remain.
    let opts = ReadOptions::new().skip_arrays_over(2);
    let skipped = Header::from_bytes_with(&bytes, opts).unwrap();
    assert_eq!(skipped.metadata().arch(), Some("qwen3"));
    assert_eq!(
        skipped.metadata().get("arr.str"),
        Some(&Value::Skipped {
            element_type: ValueType::String,
            len: 3,
        })
    );
    assert_eq!(
        skipped.metadata().get("arr.f32"),
        Some(&Value::Skipped {
            element_type: ValueType::F32,
            len: 3,
        })
    );
    assert_eq!(
        skipped.metadata().get("arr.u8"),
        Some(&Value::Skipped {
            element_type: ValueType::U8,
            len: 3,
        })
    );
    assert_eq!(Array::from(vec![1_u32, 2]).as_u32s(), Some(&[1_u32, 2][..]));
}

#[test]
fn values_borrows_aligned_copies_unaligned_and_rejects_quantized() {
    let vals = [1.25_f32, -2.5, 3.75, 4.0];
    let mut w = Writer::new();
    w.tensor("f", TensorView::from_slice([4], &vals).unwrap())
        .unwrap();
    w.tensor(
        "q",
        TensorView::new(Dtype::Q4_0, [32], &[0_u8; 18]).unwrap(),
    )
    .unwrap();
    let bytes = w.to_vec().unwrap();

    // Unaligned copy of the buffer (offset by 1 byte) forces Owned fallback.
    let mut shifted = vec![0_u8; bytes.len() + 1];
    shifted[1..].copy_from_slice(&bytes);
    let gguf = Gguf::from_bytes(&shifted[1..]).unwrap();
    let f_view = gguf.tensor("f").unwrap();
    let decoded = f_view.values::<f32>().unwrap();
    assert_eq!(decoded.as_ref(), &vals);
    assert!(matches!(decoded, Cow::Owned(_)));

    // Calling values::<f32>() on quantized tensor fails cleanly with DtypeMismatch.
    let q_view = gguf.tensor("q").unwrap();
    assert!(matches!(
        q_view.values::<f32>(),
        Err(Error::DtypeMismatch {
            requested: Dtype::F32,
            actual: Dtype::Q4_0,
        })
    ));
}

#[cfg(feature = "half")]
#[test]
fn half_f16_and_bf16_elements() {
    let f16s = [half::f16::from_f32(1.0), half::f16::from_f32(-2.5)];
    let bf16s = [half::bf16::from_f32(3.5), half::bf16::from_f32(-4.0)];

    let mut w = Writer::new();
    w.tensor("h", TensorView::from_slice([2], &f16s).unwrap())
        .unwrap();
    w.tensor("b", TensorView::from_slice([2], &bf16s).unwrap())
        .unwrap();
    let bytes = w.to_vec().unwrap();

    let g = Gguf::from_bytes(&bytes).unwrap();
    assert_eq!(
        g.tensor("h")
            .unwrap()
            .values::<half::f16>()
            .unwrap()
            .as_ref(),
        &f16s
    );
    assert_eq!(
        g.tensor("b")
            .unwrap()
            .values::<half::bf16>()
            .unwrap()
            .as_ref(),
        &bf16s
    );
}
