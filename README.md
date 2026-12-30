# gguf

A Rust library for reading and writing GGUF files (versions 2 and 3).

## What is GGUF?

GGUF is the binary file format used by GGML and llama.cpp to store machine
learning models. A single file (or a set of split shards) has two parts:

1. **A header:** format version, tensor count, typed key-value metadata
   (architecture, hyperparameters, embedded tokenizer, chat template), and the
   tensor index.
2. **The data:** aligned raw bytes for each tensor, either plain numbers or
   packed GGML quantization blocks (`Q4_K`, `Q6_K`, `Q8_0`, `MXFP4`, and more).

A program can read the header first, then load only the tensors it needs. The
file holds only data, so loading it does not run any code.

This library follows the
[official GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
and `ggml/include/ggml.h` (all 37 active `ggml_type` formats). [SPEC.md](SPEC.md)
lists every rule. The library handles files only — it has no GPU code and works
with any framework.

## Install

```toml
[dependencies]
tensorai-gguf = { git = "https://github.com/tensorai-co/gguf" }
```

In code, the library is called `gguf`. It needs Rust 1.88 or later.

## Read a model

`Checkpoint` opens a single `.gguf` file, any shard of a split model
(`*-00001-of-0000N.gguf`), or a folder. Opening reads only headers.

```rust,no_run
use gguf::Checkpoint;

fn main() -> gguf::Result<()> {
    let model = Checkpoint::open("models/Qwen3-8B-Q4_K_M.gguf")?;
    let meta = model.metadata();

    println!("arch:   {}", meta.arch().unwrap_or("unknown"));
    println!("layers: {:?}", meta.arch_count("block_count"));

    for (name, info) in model.tensors() {
        println!("{name}: {} {:?}", info.dtype, info.dimensions);
    }

    let bytes = model.read("blk.0.attn_q.weight")?;
    println!("{} bytes", bytes.len());
    Ok(())
}
```

GGUF stores tensor `dimensions` in GGML order (`dimensions[0]` innermost). Call
`info.row_major_shape()?` for reversed `[out, in]` dimensions.

## Save single or split files

```rust,no_run
use gguf::{Dtype, TensorView, Writer};

fn main() -> gguf::Result<()> {
    let norm = [1.0_f32, 1.0, 1.0, 1.0];
    let q4_block = [0_u8; 18]; // 1 Q4_0 block = 32 elements, 18 bytes

    let mut writer = Writer::new();
    writer
        .metadata("general.architecture", "qwen3")
        .metadata("qwen3.block_count", 1_u32)
        .tensor("output_norm.weight", TensorView::from_slice([4], &norm)?)?
        .tensor(
            "blk.0.attn_q.weight",
            TensorView::new(Dtype::Q4_0, [32, 1], &q4_block)?,
        )?;

    writer.save("demo.gguf")?;
    writer.save_split("out", "demo", 4 * 1024 * 1024 * 1024)?;
    Ok(())
}
```

If saving fails, a file that was already there is left unchanged. To write
tensors that are not in memory as one slice, implement `TensorSource`.

## Get values instead of bytes

`MappedGguf` memory-maps a file so the system loads pages on demand.
`values::<T>()` returns the numbers in an unquantized tensor, borrowing when
aligned and copying otherwise. Quantized tensors expose raw block bytes via
`data()`.

```rust,no_run
use gguf::MappedGguf;

fn main() -> gguf::Result<()> {
    // SAFETY: nothing changes or truncates this file while it is mapped.
    let file = unsafe { MappedGguf::open("models/Qwen3-8B-Q4_K_M.gguf")? };

    let norm = file.tensor("output_norm.weight")?;
    let values = norm.values::<f32>()?;
    println!("sum: {}", values.iter().sum::<f32>());
    Ok(())
}
```

## Reuse one buffer

`read_into` fills a buffer that you provide, such as memory that a GPU can copy
from. Threads can share one `Checkpoint` and load different tensors at once.

```rust,no_run
use gguf::Checkpoint;

fn main() -> gguf::Result<()> {
    let model = Checkpoint::open("models/Qwen3-8B-Q4_K_M.gguf")?;
    let largest = model.tensors().map(|(_, info)| info.byte_len()).max().unwrap_or(0);
    let mut buffer = vec![0_u8; largest as usize];

    for (name, info) in model.tensors() {
        let tensor = &mut buffer[..info.byte_len() as usize];
        model.read_into(name, tensor)?;
        // Use `tensor` here.
    }
    Ok(())
}
```

## Fast header inspection

Skip large metadata arrays (such as 256k-entry vocabulary tables) when you only
need architecture metadata and tensor layouts:

```rust,no_run
use gguf::{GgufFile, ReadOptions};

fn main() -> gguf::Result<()> {
    let opts = ReadOptions::new().skip_arrays_over(1024);
    let file = GgufFile::open_with("models/Llama-3.3-70B-Q4_K_M.gguf", opts)?;
    println!("{} tensors", file.header().tensors().len());
    Ok(())
}
```

## Files that do not follow the format exactly

By default, a file that breaks a rule of `docs/gguf.md` gives an error. Some
published files use uppercase or hyphenated metadata keys, non-0/1 booleans, or
non-zero padding. `Conformance::Reference` accepts what `ggml/src/gguf.cpp`
accepts:

```rust,no_run
use gguf::{Checkpoint, Conformance};

fn main() -> gguf::Result<()> {
    let model = Checkpoint::open_with("models/community.gguf", Conformance::Reference)?;
    println!("{} tensors", model.tensors().count());
    Ok(())
}
```

Damaged files still give an error. [SPEC.md](SPEC.md#reference-mode) lists the
differences.

## Which type to use

| You have | Use |
|---|---|
| A model folder, split shard, or single file | `Checkpoint` |
| One file on disk | `GgufFile` |
| One file to memory-map | `MappedGguf` |
| Bytes already in memory | `Gguf` |
| Only a header, such as from an HTTP range request | `Header` |
| Tensors to save (single or split) | `Writer` |

To list a model's tensors from the command line:

```bash
cargo run --example inspect -- path/to/model.gguf
```

## Features

| Feature | Default | Adds |
|---|---|---|
| `mmap` | yes | `MappedGguf` |
| `half` | no | `half::f16` and `half::bf16` as `Element` types |

## Tests

```bash
cargo test --all-features
cargo test --no-default-features
```

To verify against a local GGUF model (single file or split shards, including a
split round-trip):

```bash
GGUF_MODEL=path/to/model.gguf cargo test --release --test real_models -- --ignored
```

## Tested models

Verified byte-for-byte across disk reads, memory mapping, and split-shard
round-trips:

| Model | Files | Tensors | Data |
|---|---|---|---|
| [SmolLM2-135M-Instruct-Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) | 1 | 272 | F32, Q5_0, Q6_K, Q8_0 |

## License

[MIT](LICENSE). This is an independent project, not affiliated with GGML or
llama.cpp.
