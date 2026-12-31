use std::{collections::HashMap, path::Path};

use crate::{Error, GgufFile, Header, Metadata, ReadOptions, Result, TensorInfo, split};

/// A GGUF model in one file, or split across `<prefix>-00001-of-0000N.gguf` shards.
///
/// Opening reads only headers and keeps each shard open for concurrent `&self`
/// tensor reads.
///
/// ```no_run
/// use gguf::Checkpoint;
///
/// let model = Checkpoint::open("models/Qwen3-8B-Q4_K_M.gguf")?;
/// println!("arch: {:?}", model.metadata().arch());
/// for (name, info) in model.tensors() {
///     println!("{name}: {} {:?}", info.dtype, info.dimensions);
/// }
/// let bytes = model.read("blk.0.attn_q.weight")?;
/// # Ok::<(), gguf::Error>(())
/// ```
#[derive(Debug)]
pub struct Checkpoint {
    files: Vec<GgufFile>,
    /// Which shard in `files` holds each tensor.
    index: HashMap<String, usize>,
}

impl Checkpoint {
    /// Opens a single `.gguf` file, any shard of a split model, or a folder
    /// containing one model, using [`Conformance::Spec`](crate::Conformance::Spec).
    ///
    /// # Errors
    ///
    /// Fails if a file cannot be read, breaks any rule of
    /// [`Conformance::Spec`](crate::Conformance::Spec), has missing or
    /// mismatched shards, or contains duplicate tensor names.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(path, ReadOptions::new())
    }

    /// Like [`open`](Self::open), with custom [`ReadOptions`] or
    /// [`Conformance`](crate::Conformance).
    ///
    /// # Errors
    ///
    /// The same as for [`open`](Self::open), using `options`.
    pub fn open_with(path: impl AsRef<Path>, options: impl Into<ReadOptions>) -> Result<Self> {
        let options = options.into();
        let paths = split::resolve_paths(path.as_ref())?;
        let mut files = Vec::with_capacity(paths.len());
        for shard_path in paths {
            files.push(GgufFile::open_with(&shard_path, options)?);
        }
        split::validate_split_metadata(&files)?;
        Self::from_files(files)
    }

    fn from_files(files: Vec<GgufFile>) -> Result<Self> {
        let mut index = HashMap::new();
        for (position, file) in files.iter().enumerate() {
            for (name, _) in file.header().tensors() {
                if index.insert(name.to_owned(), position).is_some() {
                    let name = name.to_owned();
                    return Err(Error::DuplicateTensor { name }.in_file(file.path()));
                }
            }
        }
        Ok(Self { files, index })
    }

    /// The shard files that make up the model, in shard order.
    pub fn files(&self) -> &[GgufFile] {
        &self.files
    }

    /// The primary header (shard 0), which carries the model's metadata.
    pub fn header(&self) -> &Header {
        self.files[0].header()
    }

    /// The model's metadata (from shard 0).
    pub fn metadata(&self) -> &Metadata {
        self.header().metadata()
    }

    /// The entry for one tensor, across all shards.
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.files[*self.index.get(name)?].header().get(name)
    }

    /// Every tensor's name and entry, shard by shard, in file order.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, &TensorInfo)> {
        self.files.iter().flat_map(|file| file.header().tensors())
    }

    /// Reads one tensor's raw bytes into a new buffer.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor or if reading fails.
    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        self.file(name)?.read(name)
    }

    /// Reads one tensor's raw bytes into `buffer`.
    ///
    /// Takes `&self`, so threads can load different tensors concurrently.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor, if `buffer.len()` is not exactly the
    /// tensor's byte length, or if reading fails.
    pub fn read_into(&self, name: &str, buffer: &mut [u8]) -> Result<()> {
        self.file(name)?.read_into(name, buffer)
    }

    /// Reads a part of one tensor's raw bytes into `buffer`, from the byte
    /// `start` of the tensor on.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor, if the part goes beyond its end, or
    /// if reading fails.
    pub fn read_part_into(&self, name: &str, start: u64, buffer: &mut [u8]) -> Result<()> {
        self.file(name)?.read_part_into(name, start, buffer)
    }

    fn file(&self, name: &str) -> Result<&GgufFile> {
        match self.index.get(name) {
            Some(&position) => Ok(&self.files[position]),
            None => Err(Error::TensorNotFound {
                name: name.to_owned(),
            }),
        }
    }
}
