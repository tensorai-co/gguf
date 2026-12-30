//! Benchmarks for GGUF header parsing and tensor loading.

use criterion::{Criterion, criterion_group, criterion_main};
use gguf::{Dtype, Gguf, GgufFile, Header, ReadOptions, TensorView, Writer};

fn sample_gguf() -> Vec<u8> {
    let vocab: Vec<String> = (0..32_000).map(|i| format!("tok_{i}")).collect();
    let scores: Vec<f32> = (0..32_000).map(|i| i as f32 * 0.001).collect();
    let weights = vec![0_u8; 64 * 144]; // 64 Q4_K blocks = 16,384 elements

    let mut writer = Writer::new();
    writer
        .metadata("general.architecture", "qwen3")
        .metadata("qwen3.block_count", 32_u32)
        .metadata("tokenizer.ggml.tokens", vocab)
        .metadata("tokenizer.ggml.scores", scores);
    for i in 0..32 {
        writer
            .tensor(
                format!("blk.{i}.attn_q.weight"),
                TensorView::new(Dtype::Q4_K, [256, 64], &weights).unwrap(),
            )
            .unwrap();
    }
    writer.to_vec().unwrap()
}

fn bench_load(c: &mut Criterion) {
    let bytes = sample_gguf();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sample.gguf");
    std::fs::write(&path, &bytes).unwrap();

    c.bench_function("header_from_bytes_full", |b| {
        b.iter(|| Header::from_bytes(&bytes).unwrap());
    });
    c.bench_function("header_from_bytes_skip_arrays", |b| {
        let opts = ReadOptions::new().skip_arrays();
        b.iter(|| Header::from_bytes_with(&bytes, opts).unwrap());
    });
    c.bench_function("gguf_from_bytes", |b| {
        b.iter(|| Gguf::from_bytes(&bytes).unwrap());
    });
    c.bench_function("file_open_skip_arrays", |b| {
        let opts = ReadOptions::new().skip_arrays();
        b.iter(|| GgufFile::open_with(&path, opts).unwrap());
    });
    let file = GgufFile::open(&path).unwrap();
    let mut buf = vec![0_u8; 64 * 144];
    c.bench_function("file_read_into", |b| {
        b.iter(|| file.read_into("blk.0.attn_q.weight", &mut buf).unwrap());
    });
}

criterion_group!(benches, bench_load);
criterion_main!(benches);
