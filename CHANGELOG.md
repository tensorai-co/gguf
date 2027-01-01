# Changelog

## Unreleased

- Files that were merged again open. They declare `split.count` as 0.

## 0.1.0

Initial release: GGUF v2/v3 reader, memory-mapped reader, streaming disk reader,
split-shard `Checkpoint` loader, atomic single and split v3 `Writer`, and
`Conformance::Spec` / `Conformance::Reference` validation covering all 37
active `ggml_type` formats.
