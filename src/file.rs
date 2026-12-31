use std::{
    fs::File,
    io::{self, BufReader},
    path::{Path, PathBuf},
};

use crate::{Error, Header, LayoutError, ReadOptions, Result};

/// One GGUF file on disk, whose tensors are read on demand.
///
/// Opening reads only the header. Reading takes `&self`, so threads can load
/// different tensors concurrently. For models that may be split across shards,
/// use [`Checkpoint`](crate::Checkpoint).
#[derive(Debug)]
pub struct GgufFile {
    path: PathBuf,
    file: File,
    header: Header,
}

impl GgufFile {
    /// Opens a file and validates its header using [`Conformance::Spec`](crate::Conformance::Spec).
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be read or breaks any rule of
    /// [`Conformance::Spec`](crate::Conformance::Spec).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(path, ReadOptions::new())
    }

    /// Like [`open`](Self::open), with custom [`ReadOptions`] or
    /// [`Conformance`](crate::Conformance).
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be read or breaks the rules of `options`.
    pub fn open_with(path: impl AsRef<Path>, options: impl Into<ReadOptions>) -> Result<Self> {
        let path = path.as_ref();
        let (file, header) =
            open_header(path, options.into()).map_err(|error| error.in_file(path))?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
            header,
        })
    }

    /// The path the file was opened with.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The parsed header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Reads one tensor's raw bytes into a new buffer.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor, if the size exceeds `usize`, or if
    /// reading fails.
    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let len = usize::try_from(self.header.require(name)?.byte_len())
            .map_err(|_| Error::layout(name.to_owned(), LayoutError::SizeOverflow))?;
        let mut data = vec![0_u8; len];
        self.read_into(name, &mut data)?;
        Ok(data)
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
        let expected = self.header.require(name)?.byte_len();
        let actual = buffer.len() as u64;
        if expected != actual {
            return Err(Error::BufferLength { expected, actual });
        }
        self.read_part_into(name, 0, buffer)
    }

    /// Reads a part of one tensor's raw bytes into `buffer`, from the byte
    /// `start` of the tensor on.
    ///
    /// This saves memory with large tensors, such as the experts of a layer,
    /// which are all in one.
    ///
    /// # Errors
    ///
    /// Fails if there is no such tensor, if the part goes beyond its end, or
    /// if reading fails.
    pub fn read_part_into(&self, name: &str, start: u64, buffer: &mut [u8]) -> Result<()> {
        let info = self.header.require(name)?;
        let end = start.checked_add(buffer.len() as u64);
        if end.is_none_or(|end| end > info.byte_len()) {
            return Err(Error::BufferLength {
                expected: info.byte_len().saturating_sub(start),
                actual: buffer.len() as u64,
            });
        }
        let offset = self
            .header
            .data_start()
            .checked_add(info.offset)
            .and_then(|offset| offset.checked_add(start))
            .ok_or_else(|| Error::layout(name.to_owned(), LayoutError::SizeOverflow))?;
        read_exact_at(&self.file, buffer, offset)
            .map_err(|error| Error::from(error).in_file(&self.path))
    }
}

fn open_header(path: &Path, options: ReadOptions) -> Result<(File, Header)> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let header = Header::from_reader_with(&mut reader, file_len, options)?;
    header.check_file_len(file_len)?;
    Ok((reader.into_inner(), header))
}

#[cfg(unix)]
fn read_exact_at(file: &File, buffer: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buffer, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buffer: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;

    while !buffer.is_empty() {
        match file.seek_read(buffer, offset) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(read) => {
                buffer = &mut buffer[read..];
                offset += read as u64;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}
