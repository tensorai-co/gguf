//! Tests `Writer`, `TensorSource`, atomic `save`, alignment, and `save_split`.

use std::io::{self, Write};

use gguf::{Conformance, Dtype, Error, Gguf, TensorSource, TensorView, Writer};

struct CustomSource {
    dtype: Dtype,
    dims: Vec<u64>,
    payload: Vec<u8>,
}

impl TensorSource for CustomSource {
    fn dtype(&self) -> Dtype {
        self.dtype
    }
    fn dimensions(&self) -> &[u64] {
        &self.dims
    }
    fn write_to(&self, out: &mut dyn Write) -> io::Result<()> {
        out.write_all(&self.payload)
    }
}

#[test]
fn writer_satisfies_both_spec_and_reference() {
    let data = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let q4k = vec![0x33_u8; 144];

    let mut w = Writer::new();
    w.alignment(64)
        .unwrap()
        .metadata("general.architecture", "llama")
        .metadata("llama.block_count", 1_u32)
        .tensor("a", TensorView::from_slice([3, 2], &data).unwrap())
        .unwrap()
        .tensor("b", TensorView::new(Dtype::Q4_K, [256], &q4k).unwrap())
        .unwrap();

    let bytes = w.to_vec().unwrap();
    for mode in [Conformance::Spec, Conformance::Reference] {
        let g = Gguf::from_bytes_with(&bytes, mode).unwrap();
        assert_eq!(g.header().version(), 3);
        assert_eq!(g.header().alignment(), 64);
        assert_eq!(g.header().data_start() % 64, 0);
        assert_eq!(
            g.tensor("a").unwrap().values::<f32>().unwrap().as_ref(),
            &data
        );
        assert_eq!(g.tensor("b").unwrap().data(), q4k.as_slice());
    }
}

#[test]
fn writer_rejects_bad_source_lengths_and_preserves_existing_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("existing.gguf");
    std::fs::write(&path, b"original-content").unwrap();

    let mut w = Writer::new();
    w.tensor(
        "bad",
        CustomSource {
            dtype: Dtype::F32,
            dims: vec![4],
            payload: vec![0_u8; 8], // too short (expects 16)
        },
    )
    .unwrap();
    assert!(w.save(&path).is_err());
    // Atomic save must leave the existing file intact.
    assert_eq!(std::fs::read(&path).unwrap(), b"original-content");

    // Writing too many bytes also fails.
    let mut w2 = Writer::new();
    w2.tensor(
        "bad",
        CustomSource {
            dtype: Dtype::F32,
            dims: vec![2],
            payload: vec![0_u8; 16], // too long (expects 8)
        },
    )
    .unwrap();
    assert!(w2.to_vec().is_err());
}

#[test]
fn writer_validation_checks() {
    let data = [0.0_f32; 4];
    let mut w = Writer::new();
    assert!(matches!(
        w.alignment(0),
        Err(Error::InvalidAlignment { .. })
    ));
    assert!(matches!(
        w.alignment(4),
        Err(Error::InvalidAlignment { .. })
    ));
    assert!(matches!(
        w.alignment(24),
        Err(Error::InvalidAlignment { .. })
    ));

    let name64 = "x".repeat(64);
    assert!(matches!(
        w.tensor(name64, TensorView::from_slice([4], &data).unwrap()),
        Err(Error::InvalidKey { .. })
    ));

    w.tensor("dup", TensorView::from_slice([4], &data).unwrap())
        .unwrap();
    assert!(matches!(
        w.tensor("dup", TensorView::from_slice([4], &data).unwrap()),
        Err(Error::DuplicateTensor { .. })
    ));
}
