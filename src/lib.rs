//! Reads and writes files in the [GGUF] format (versions 2 and 3).
//!
//! This crate turns GGUF files into typed metadata and named tensors with
//! validated `ggml_type` block layouts. It contains no GPU code and knows
//! nothing about specific model architectures.
//!
//! | You have | Use |
//! |---|---|
//! | A model folder, a split shard, or one `.gguf` file | [`Checkpoint`] |
//! | One file on disk, read on demand | [`GgufFile`] |
//! | One file to memory-map | `MappedGguf` (feature `mmap`) |
//! | Bytes already in memory | [`Gguf`] |
//! | Only the header, such as from an HTTP range request | [`Header`] |
//! | Tensors to save (single or split) | [`Writer`] |
//!
//! Readers enforce the written specification by default ([`Conformance::Spec`]).
//! Pass [`Conformance::Reference`] (or [`ReadOptions`]) to match the reference
//! `ggml/src/gguf.cpp` implementation on real-world files.
//!
//! # Features
//!
//! - `mmap` (default): enables `MappedGguf`.
//! - `half`: implements [`Element`] for `half::f16` and `half::bf16`.
//!
//! [GGUF]: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

#![cfg_attr(docsrs, feature(doc_cfg))]

mod checkpoint;
mod dtype;
mod error;
mod file;
mod header;
#[cfg(feature = "mmap")]
mod mapped;
mod split;
mod value;
mod view;
mod writer;

pub use checkpoint::Checkpoint;
pub use dtype::{Dtype, Element, UnknownDtype};
pub use error::{Error, LayoutError, Result, SplitError};
pub use file::GgufFile;
pub use header::{
    ALIGNMENT_KEY, Conformance, DEFAULT_ALIGNMENT, Header, MAGIC, MAX_ARRAY_LEN, MAX_DIMS,
    MAX_STRING_LEN, ReadOptions, TensorInfo,
};
#[cfg(feature = "mmap")]
#[cfg_attr(docsrs, doc(cfg(feature = "mmap")))]
pub use mapped::MappedGguf;
pub use split::{SPLIT_COUNT_KEY, SPLIT_NO_KEY, SPLIT_TENSORS_COUNT_KEY, SplitFilename};
pub use value::{Array, Metadata, Value, ValueType};
pub use view::{Gguf, TensorView};
pub use writer::{TensorSource, Writer};

/// Compiles the README's examples as tests.
#[cfg(all(doctest, feature = "mmap"))]
#[doc = include_str!("../README.md")]
struct Readme;
