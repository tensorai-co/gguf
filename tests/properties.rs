//! Property-based tests for round-trips and malformed byte resilience.

use gguf::{Conformance, Dtype, Gguf, Header, ReadOptions, TensorView, Writer};
use proptest::prelude::*;

proptest! {
    #[test]
    fn round_trip_random_f32_tensors(
        align_shift in 3_u32..=8,
        dims in prop::collection::vec((1_u64..=16, 1_u64..=8), 0..=6),
        arch in "[a-z][a-z0-9]{0,12}",
    ) {
        let alignment = 1_u64 << align_shift;
        let expected: Vec<(String, Vec<u64>, Vec<f32>)> = dims
            .iter()
            .copied()
            .enumerate()
            .map(|(i, (d0, d1))| {
                let values: Vec<f32> = (0..(d0 * d1)).map(|k| (k as f32) * 0.5 - 1.0).collect();
                (format!("blk.{i}.weight"), vec![d0, d1], values)
            })
            .collect();
        let mut writer = Writer::new();
        writer.alignment(alignment).unwrap();
        writer.metadata("general.architecture", arch.as_str());
        for (name, shape, values) in &expected {
            writer
                .tensor(name.clone(), TensorView::from_slice(shape.clone(), values).unwrap())
                .unwrap();
        }

        let bytes = writer.to_vec().unwrap();
        for mode in [Conformance::Spec, Conformance::Reference] {
            let parsed = Gguf::from_bytes_with(&bytes, mode).unwrap();
            prop_assert_eq!(parsed.header().alignment(), alignment);
            prop_assert_eq!(parsed.header().metadata().arch(), Some(arch.as_str()));
            prop_assert_eq!(parsed.tensors().len(), expected.len());
            for (name, shape, values) in &expected {
                let view = parsed.tensor(name).unwrap();
                prop_assert_eq!(view.dtype(), Dtype::F32);
                prop_assert_eq!(view.dimensions(), shape.as_slice());
                let decoded = view.values::<f32>().unwrap();
                prop_assert_eq!(decoded.as_ref(), values.as_slice());
            }
        }
    }

    #[test]
    fn arbitrary_bytes_never_panic(bytes in prop::collection::vec(any::<u8>(), 0..=512)) {
        let _ = Header::from_bytes(&bytes);
        let _ = Header::from_bytes_with(&bytes, ReadOptions::new().skip_arrays());
        let _ = Gguf::from_bytes_with(&bytes, Conformance::Spec);
        let _ = Gguf::from_bytes_with(&bytes, Conformance::Reference);
    }
}
