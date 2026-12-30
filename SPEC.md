# Format rules

The rules this crate enforces. Each has tests named after it in
[`tests/spec.rs`](tests/spec.rs).

```text
┌──────────┬──────────┬──────────────┬───────────────┬──────────────┬───────────────┬─────────┬──────────────┐
│ "GGUF"   │ version  │ tensor_count │ metadata_kv_  │ metadata_kv  │ tensor_infos  │ 0x00    │ tensor_data  │
│ 4 bytes  │ u32 LE   │ u64 LE       │ count: u64 LE │ [n_kv]       │ [n_tensors]   │ padding │ (aligned)    │
└──────────┴──────────┴──────────────┴───────────────┴──────────────┴───────────────┴─────────┴──────────────┘
```

Tensor offsets count from the start of `tensor_data` (`data_start`), not from
the start of the file. Dimensions are stored in GGML order (`dimensions[0]` is
the innermost / contiguous dimension).

## Sources

The official [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
and the reference C++ implementation ([`ggml/src/gguf.cpp`](https://github.com/ggml-org/ggml/blob/master/src/gguf.cpp))
do not fully agree. They are used in this order:

1. **Spec:** `docs/gguf.md` in `ggml-org/ggml`.
2. **Code:** `include/ggml.h`, `include/gguf.h`, `src/gguf.cpp`, and `gguf-py/gguf/constants.py`
   where the written spec is silent or lags behind `enum ggml_type` (for example `PTQ1_0 = 143`).

## Rules

| ID | Rule | Source |
|---|---|---|
| H1 | The file begins with the 4-byte magic `"GGUF"` (`0x47 0x47 0x55 0x46`) | Spec |
| H2 | The version is `2` or `3`, little-endian (`version & 0xFFFF == 0` indicates swapped endianness) | Spec, code |
| H3 | `tensor_count` and `metadata_kv_count` are non-negative signed 64-bit integers (`<= i64::MAX`) | code |
| H4 | Header counts and lengths are checked against remaining bytes before allocation | code |
| M1 | Metadata keys are non-empty, unique, valid UTF-8, and contain no NUL bytes | Spec, code |
| M2 | In `Spec` mode, metadata keys are ASCII `lower_snake_case` dot-separated segments, at most 65,535 bytes | Spec |
| M3 | Metadata value types are in `0..=12` | Spec |
| M4 | In `Spec` mode, booleans are `0` or `1` only | Spec |
| M5 | Strings are valid UTF-8 with length `<= 1 GiB` and within remaining bytes | Spec, code |
| M6 | Arrays have element count `<= 1 GiB`, bounded by remaining bytes, and max nesting depth 16 | Spec, code |
| M7 | In `Spec` mode, nested arrays (`ARRAY` of `ARRAY`) are allowed; in `Reference` mode they are rejected | Spec, code |
| M8 | If `general.alignment` is present it must be `UINT32`; default is `32`. `Spec` requires a non-zero multiple of 8; `Reference` requires a power of two | Spec, code |
| T1 | Tensor names are non-empty, unique, valid UTF-8, and contain no NUL bytes | Spec, code |
| T2 | Tensor names are at most 64 bytes in `Spec` mode, and strictly `< 64` bytes (max 63) in `Reference` mode | Spec, code |
| T3 | `n_dims` is at most 4 (`GGML_MAX_DIMS`), and every dimension is `<= i64::MAX` | code |
| T4 | `dtype` is a known, non-removed `ggml_type` ID (`0..=43` excluding removed IDs, or `143`) | code |
| T5 | For non-empty tensors, `dimensions[0]` is a multiple of `dtype.block_elements()` | code |
| T6 | Element count and byte-length arithmetic must not overflow `u64` | code |
| D1 | When `tensor_count > 0`, `data_start` is aligned up to `alignment`; vocab-only files (`tensor_count == 0`) need no padding | Spec, code |
| D2 | Every tensor `offset` is a multiple of `alignment` | Spec |
| D3 | Tensor byte ranges `[offset, offset + byte_len)` do not overlap and fit within the file | Spec, code |
| D4 | In `Reference` mode, tensors appear in strictly sequential packed order (`offset == running_padded_sum`) | code |
| D5 | In `Spec` mode, header-to-data padding bytes are `0x00` | Spec |
| S1 | Split shard filenames follow `<prefix>-NNNNN-of-MMMMM.gguf` (1-based, plain names in the same folder) | Spec |
| S2 | All shards `1..=M` exist with no gaps and no duplicate tensor names across shards | code |
| S3 | When `split.no`, `split.count`, or `split.tensors.count` are present, they agree with the shard set | code |

## Reference mode

`Conformance::Reference` accepts what `ggml/src/gguf.cpp` and `gguf-py` accept in the wild:

| Input contains | `Spec` rejects it under |
|---|---|
| Uppercase letters, hyphens or non-snake-case metadata keys | M2 |
| A metadata key longer than 65,535 bytes | M2 |
| A boolean byte other than `0` or `1` | M4 |
| Power-of-two `general.alignment` below 8 (such as `1`, `2`, `4`) | M8 |
| Non-zero header padding bytes | D5 |

Conversely, `Reference` is stricter than `Spec` where `gguf.cpp` is stricter:
- Rejects nested arrays (M7)
- Rejects 64-byte tensor names (T2, max 63 bytes)
- Rejects non-power-of-two alignments like `24` (M8)
- Rejects out-of-order or gapped tensor offsets (D4)

## Writing

`Writer` produces GGUF v3 little-endian files accepted by **both** `Spec` and `Reference`:

- Alignment defaults to `32` and must be a power of two `>= 8`.
- Tensor names must be non-empty, NUL-free, and `< 64` bytes.
- Tensors are written sequentially, padded with `0x00` bytes to `alignment` after the header and after every tensor (including the last).
- `save` writes to a temporary file in the same directory, preserves permissions, calls `sync_all`, and atomically renames into place.
