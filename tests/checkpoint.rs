//! Tests `Checkpoint` for single files, split shard sets, directories, and errors.

use gguf::{Checkpoint, Error, SplitError, SplitFilename, TensorView, Writer};

#[test]
fn split_filename_parse_and_format() {
    let parsed = SplitFilename::parse("Qwen3-8B-Q4_K_M-00002-of-00005.gguf").unwrap();
    assert_eq!(parsed.prefix, "Qwen3-8B-Q4_K_M");
    assert_eq!(parsed.index, 2);
    assert_eq!(parsed.count, 5);
    assert_eq!(
        SplitFilename::format(&parsed.prefix, parsed.index, parsed.count),
        "Qwen3-8B-Q4_K_M-00002-of-00005.gguf"
    );

    assert!(SplitFilename::parse("model.gguf").is_none());
    assert!(SplitFilename::parse("model-00000-of-00002.gguf").is_none());
    assert!(SplitFilename::parse("model-00003-of-00002.gguf").is_none());
    assert!(SplitFilename::parse("-00001-of-00002.gguf").is_none());
}

#[test]
fn checkpoint_split_shards_and_directory_with_sidecar() {
    let dir = tempfile::tempdir().unwrap();
    let t0 = [1.0_f32; 64];
    let t1 = [2.0_f32; 64];
    let t2 = [3.0_f32; 64];

    let mut writer = Writer::new();
    writer
        .metadata("general.architecture", "qwen3")
        .metadata("qwen3.block_count", 3_u32)
        .tensor("blk.0.w", TensorView::from_slice([64], &t0).unwrap())
        .unwrap()
        .tensor("blk.1.w", TensorView::from_slice([64], &t1).unwrap())
        .unwrap()
        .tensor("blk.2.w", TensorView::from_slice([64], &t2).unwrap())
        .unwrap();

    // Small shard cap forces multiple shards.
    let shards = writer.save_split(dir.path(), "qwen3", 600).unwrap();
    assert!(shards.len() >= 2);

    // Put a sidecar file in the same directory; directory open must ignore it.
    let mut sidecar = Writer::new();
    sidecar.metadata("general.architecture", "clip");
    sidecar
        .save(dir.path().join("mmproj-qwen3-f16.gguf"))
        .unwrap();

    // Opening shard 2 directly discovers all shards and exposes shard 0 metadata.
    let from_second = Checkpoint::open(&shards[1]).unwrap();
    assert_eq!(from_second.files().len(), shards.len());
    assert_eq!(from_second.metadata().arch(), Some("qwen3"));
    assert_eq!(from_second.metadata().arch_count("block_count"), Some(3));
    assert_eq!(from_second.tensors().count(), 3);
    assert_eq!(from_second.read("blk.0.w").unwrap().len(), 256);
    assert_eq!(from_second.read("blk.2.w").unwrap().len(), 256);

    // Opening the directory works too.
    let from_dir = Checkpoint::open(dir.path()).unwrap();
    assert_eq!(from_dir.files().len(), shards.len());
    assert_eq!(from_dir.tensors().count(), 3);

    // Removing one shard fails with MissingShard.
    std::fs::remove_file(&shards[1]).unwrap();
    let err = Checkpoint::open(&shards[0]).unwrap_err();
    assert!(matches!(
        err.inner(),
        Error::Split(SplitError::MissingShard { .. })
    ));
}

#[test]
fn checkpoint_directory_errors() {
    let empty = tempfile::tempdir().unwrap();
    let err = Checkpoint::open(empty.path()).unwrap_err();
    assert!(matches!(err.inner(), Error::Split(SplitError::NoFiles)));

    let ambig = tempfile::tempdir().unwrap();
    Writer::new().save(ambig.path().join("a.gguf")).unwrap();
    Writer::new().save(ambig.path().join("b.gguf")).unwrap();
    let err = Checkpoint::open(ambig.path()).unwrap_err();
    assert!(matches!(
        err.inner(),
        Error::Split(SplitError::AmbiguousDirectory { count: 2 })
    ));
}

#[test]
fn checkpoint_rejects_duplicate_tensors_and_bad_split_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let data = [1.0_f32; 4];

    // Two shards both containing tensor `w`.
    for (idx, file) in ["dup-00001-of-00002.gguf", "dup-00002-of-00002.gguf"]
        .into_iter()
        .enumerate()
    {
        let mut w = Writer::new();
        w.metadata("split.no", idx as u16)
            .metadata("split.count", 2_u16)
            .metadata("split.tensors.count", 2_i32)
            .tensor("w", TensorView::from_slice([4], &data).unwrap())
            .unwrap();
        w.save(dir.path().join(file)).unwrap();
    }
    let err = Checkpoint::open(dir.path().join("dup-00001-of-00002.gguf")).unwrap_err();
    assert!(matches!(err.inner(), Error::DuplicateTensor { .. }));

    // Mismatched split.tensors.count.
    let dir2 = tempfile::tempdir().unwrap();
    for (idx, (file, name)) in [
        ("bad-00001-of-00002.gguf", "a"),
        ("bad-00002-of-00002.gguf", "b"),
    ]
    .into_iter()
    .enumerate()
    {
        let mut w = Writer::new();
        w.metadata("split.no", idx as u16)
            .metadata("split.count", 2_u16)
            .metadata("split.tensors.count", 99_i32)
            .tensor(name, TensorView::from_slice([4], &data).unwrap())
            .unwrap();
        w.save(dir2.path().join(file)).unwrap();
    }
    let err = Checkpoint::open(dir2.path().join("bad-00001-of-00002.gguf")).unwrap_err();
    assert!(matches!(
        err.inner(),
        Error::Split(SplitError::MetadataMismatch { .. })
    ));
}

#[test]
fn a_merged_file_declares_no_shards() {
    let data = [1.0_f32; 4];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("merged.gguf");
    let mut w = Writer::new();
    w.metadata("split.no", 0_u16)
        .metadata("split.count", 0_u16)
        .metadata("split.tensors.count", 1_i32)
        .tensor("w", TensorView::from_slice([4], &data).unwrap())
        .unwrap();
    w.save(&path).unwrap();
    assert!(Checkpoint::open(&path).is_ok());
}
