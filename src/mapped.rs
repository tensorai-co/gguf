use std::{fs::File, path::Path};

use memmap2::Mmap;

use crate::{Error, Header, ReadOptions, Result, TensorView, view};

/// A memory-mapped GGUF file.
///
/// The operating system pages data in on demand, and [`TensorView`] borrows
/// directly from the mapping without copying.
///
/// ```no_run
/// use gguf::MappedGguf;
///
/// // SAFETY: nothing changes or truncates this file while it is mapped.
/// let file = unsafe { MappedGguf::open("model.gguf")? };
/// let norm = file.tensor("output_norm.weight")?;
/// println!("{}", norm.values::<f32>()?.iter().sum::<f32>());
/// # Ok::<(), gguf::Error>(())
/// ```
#[derive(Debug)]
pub struct MappedGguf {
    header: Header,
    map: Mmap,
}

impl MappedGguf {
    /// Maps a file and checks its header using [`Conformance::Spec`](crate::Conformance::Spec).
    ///
    /// # Safety
    ///
    /// Nothing may modify or truncate the file while this value exists, in this
    /// process or any other. If you cannot guarantee that, use
    /// [`GgufFile`](crate::GgufFile).
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be mapped or breaks any rule of
    /// [`Conformance::Spec`](crate::Conformance::Spec).
    pub unsafe fn open(path: impl AsRef<Path>) -> Result<Self> {
        // SAFETY: the caller makes the same promise.
        unsafe { Self::open_with(path, ReadOptions::new()) }
    }

    /// Like [`open`](Self::open), with custom [`ReadOptions`] or
    /// [`Conformance`](crate::Conformance).
    ///
    /// # Safety
    ///
    /// The same as for [`open`](Self::open).
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be mapped or breaks the rules of `options`.
    pub unsafe fn open_with(
        path: impl AsRef<Path>,
        options: impl Into<ReadOptions>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let options = options.into();
        let open = || -> Result<Self> {
            let file = File::open(path)?;
            // SAFETY: the caller promises that the file is not modified or truncated.
            let map = unsafe { Mmap::map(&file)? };
            let (header, _) = view::split(&map, options)?;
            Ok(Self { header, map })
        };
        open().map_err(|error: Error| error.in_file(path))
    }

    /// The parsed header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// One tensor, by name.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor.
    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        view::tensor(&self.header, self.data(), name)
    }

    /// Every tensor, in file order.
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = (&str, TensorView<'_>)> {
        view::tensors(&self.header, self.data())
    }

    fn data(&self) -> &[u8] {
        // Lossless and in bounds: `view::split` validated `data_start` against `map.len()`.
        &self.map[self.header.data_start() as usize..]
    }
}
