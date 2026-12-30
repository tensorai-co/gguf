//! Opt-in verification against real GGUF models on disk:
//!
//!   GGUF_MODEL=path/to/model.gguf cargo test --release --test real_models -- --ignored

use std::path::PathBuf;

use gguf::{Checkpoint, Conformance, GgufFile, ReadOptions};

#[test]
#[ignore = "requires GGUF_MODEL environment variable pointing to a local .gguf file or folder"]
fn verify_real_model() {
    let path = PathBuf::from(
        std::env::var("GGUF_MODEL").expect("set GGUF_MODEL to a .gguf file or folder"),
    );

    // Open in Reference mode (real HF models sometimes have non-snake-case custom keys).
    let ckpt = Checkpoint::open_with(&path, Conformance::Reference).unwrap();
    let meta = ckpt.metadata();
    let arch = meta
        .arch()
        .expect("real GGUF should declare general.architecture");
    assert!(!arch.is_empty());

    let tensor_count = ckpt.tensors().count();
    assert!(tensor_count > 0, "expected at least one tensor");

    // Verify skip_arrays opens the same tensor list cleanly.
    let opts = ReadOptions::new()
        .conformance(Conformance::Reference)
        .skip_arrays_over(1024);
    let skipped = Checkpoint::open_with(&path, opts).unwrap();
    assert_eq!(skipped.tensors().count(), tensor_count);

    // Verify reading every tensor from disk matches mmap byte-for-byte.
    let mut disk_buf = Vec::new();
    for file in ckpt.files() {
        let disk = GgufFile::open_with(file.path(), Conformance::Reference).unwrap();
        #[cfg(feature = "mmap")]
        // SAFETY: the model file is not modified while the test runs.
        let mapped =
            unsafe { gguf::MappedGguf::open_with(file.path(), Conformance::Reference).unwrap() };

        for (name, info) in disk.header().tensors() {
            let len = usize::try_from(info.byte_len()).unwrap();
            disk_buf.resize(len, 0);
            disk.read_into(name, &mut disk_buf).unwrap();
            let shape = info.row_major_shape().unwrap();
            assert_eq!(shape.len(), info.dimensions.len());

            #[cfg(feature = "mmap")]
            {
                let view = mapped.tensor(name).unwrap();
                assert_eq!(view.data(), disk_buf.as_slice(), "mismatch on `{name}`");
            }
        }
    }
}

#[test]
#[ignore = "requires GGUF_MODEL environment variable pointing to a local .gguf file or folder"]
fn verify_real_model_split_round_trip() {
    let path = PathBuf::from(
        std::env::var("GGUF_MODEL").expect("set GGUF_MODEL to a .gguf file or folder"),
    );
    let orig = Checkpoint::open_with(&path, Conformance::Reference).unwrap();

    // Load all tensors and re-write as ~40 MiB split shards.
    let owned: Vec<(String, gguf::Dtype, Vec<u64>, Vec<u8>)> = orig
        .tensors()
        .map(|(name, info)| {
            let data = orig.read(name).unwrap();
            (name.to_owned(), info.dtype, info.dimensions.clone(), data)
        })
        .collect();

    let mut writer = gguf::Writer::new();
    writer.alignment(orig.header().alignment()).unwrap();
    for (k, v) in orig.metadata().iter() {
        writer.metadata(k, v.clone());
    }
    for (name, dtype, dims, data) in &owned {
        writer
            .tensor(
                name,
                gguf::TensorView::new(*dtype, dims.clone(), data).unwrap(),
            )
            .unwrap();
    }

    let dir = tempfile::tempdir().unwrap();
    let shards = writer
        .save_split(dir.path(), "model", 40 * 1024 * 1024)
        .unwrap();
    assert!(shards.len() >= 2, "expected multiple shards");

    // Re-open split set in both Spec and Reference modes and verify every tensor byte-for-byte.
    for mode in [Conformance::Spec, Conformance::Reference] {
        let reopened = Checkpoint::open_with(&shards[0], mode).unwrap();
        assert_eq!(reopened.files().len(), shards.len());
        assert_eq!(reopened.metadata().arch(), orig.metadata().arch());
        assert_eq!(reopened.tensors().count(), owned.len());
        for (name, dtype, dims, expected) in &owned {
            let info = reopened.get(name).unwrap();
            assert_eq!(info.dtype, *dtype);
            assert_eq!(info.dimensions, *dims);
            assert_eq!(
                reopened.read(name).unwrap(),
                *expected,
                "mismatch on `{name}`"
            );
        }
    }
}
