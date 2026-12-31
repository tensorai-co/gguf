//! Tests `GgufFile` (concurrent reads, buffer validation) and `MappedGguf`.

use std::{sync::Arc, thread};

use gguf::{Dtype, Error, GgufFile, TensorView, Writer};

fn sample_file(path: &std::path::Path) {
    let a = [1.0_f32, 2.0, 3.0, 4.0];
    let b = [10_i32, 20, 30, 40, 50, 60];
    let q = vec![0xab_u8; 34]; // 1 Q8_0 block

    let mut writer = Writer::new();
    writer
        .metadata("general.architecture", "qwen3")
        .tensor("a", TensorView::from_slice([2, 2], &a).unwrap())
        .unwrap()
        .tensor("b", TensorView::from_slice([3, 2], &b).unwrap())
        .unwrap()
        .tensor("q", TensorView::new(Dtype::Q8_0, [32], &q).unwrap())
        .unwrap();
    writer.save(path).unwrap();
}

#[test]
fn disk_file_concurrent_reads_and_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    sample_file(&path);

    let file = Arc::new(GgufFile::open(&path).unwrap());
    assert_eq!(file.path(), path);

    // Concurrent reads across threads using `&self`.
    let handles: Vec<_> = (0..8)
        .map(|i| {
            let file = Arc::clone(&file);
            thread::spawn(move || {
                let bytes = file.read(if i % 2 == 0 { "a" } else { "q" }).unwrap();
                if i % 2 == 0 {
                    assert_eq!(bytes.len(), 16);
                } else {
                    assert_eq!(bytes, vec![0xab_u8; 34]);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    // Wrong buffer size rejected.
    let mut small = [0_u8; 4];
    assert!(matches!(
        file.read_into("a", &mut small),
        Err(Error::BufferLength {
            expected: 16,
            actual: 4
        })
    ));

    // A part of a tensor, and one that goes beyond its end.
    let whole = file.read("a").unwrap();
    let mut part = [0_u8; 8];
    file.read_part_into("a", 4, &mut part).unwrap();
    assert_eq!(part, whole[4..12]);
    for start in [9, u64::MAX] {
        let result = file.read_part_into("a", start, &mut part);
        assert!(matches!(result, Err(Error::BufferLength { .. })));
    }

    // Missing tensor.
    assert!(matches!(
        file.read("nope"),
        Err(Error::TensorNotFound { .. })
    ));

    // Opening nonexistent file wraps error in InFile.
    let missing = dir.path().join("missing.gguf");
    let err = GgufFile::open(&missing).unwrap_err();
    assert!(matches!(err, Error::InFile { .. }));
    assert!(matches!(err.inner(), Error::Io(_)));
}

#[cfg(feature = "mmap")]
#[test]
fn mapped_gguf_reads_all_tensors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    sample_file(&path);

    // SAFETY: `path` is inside a private tempdir and is never modified while mapped.
    let mapped = unsafe { gguf::MappedGguf::open(&path).unwrap() };
    assert_eq!(mapped.header().metadata().arch(), Some("qwen3"));
    assert_eq!(mapped.tensors().len(), 3);

    let a = mapped.tensor("a").unwrap();
    assert_eq!(a.values::<f32>().unwrap().as_ref(), &[1.0, 2.0, 3.0, 4.0]);

    let b = mapped.tensor("b").unwrap();
    assert_eq!(
        b.values::<i32>().unwrap().as_ref(),
        &[10, 20, 30, 40, 50, 60]
    );
    assert_eq!(b.row_major_shape().unwrap(), vec![2, 3]);

    let q = mapped.tensor("q").unwrap();
    assert_eq!(q.data(), &[0xab_u8; 34]);
}
