use std::{
    fs,
    path::{Component, Path, PathBuf},
};

use crate::{Error, GgufFile, Result, SplitError};

/// Metadata key recording the 0-based shard index (`u16`).
pub const SPLIT_NO_KEY: &str = "split.no";
/// Metadata key recording the total shard count (`u16`).
pub const SPLIT_COUNT_KEY: &str = "split.count";
/// Metadata key recording the total tensor count across all shards (`i32` / `u32`).
pub const SPLIT_TENSORS_COUNT_KEY: &str = "split.tensors.count";

/// Parsed components of a standard split GGUF filename
/// (`<prefix>-00001-of-00004.gguf`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitFilename {
    /// The shared filename prefix before `-NNNNN-of-MMMMM.gguf`.
    pub prefix: String,
    /// 1-based shard index (`1..=count`).
    pub index: u32,
    /// Total number of shards (`>= 1`).
    pub count: u32,
}

impl SplitFilename {
    /// Parses `<prefix>-NNNNN-of-MMMMM.gguf` (5-digit 1-based index and count).
    pub fn parse(filename: &str) -> Option<Self> {
        let stem = filename.strip_suffix(".gguf")?;
        // "-00001-of-00002" is 15 bytes, plus at least 1 byte of prefix.
        if stem.len() < 16 {
            return None;
        }
        let split_at = stem.len() - 15;
        let (prefix, suffix) = stem.split_at(split_at);
        let bytes = suffix.as_bytes();
        if bytes[0] != b'-' || &bytes[6..10] != b"-of-" {
            return None;
        }
        let index = parse_five_digits(&bytes[1..6])?;
        let count = parse_five_digits(&bytes[10..15])?;
        if count == 0 || index == 0 || index > count {
            return None;
        }
        Some(Self {
            prefix: prefix.to_owned(),
            index,
            count,
        })
    }

    /// Formats `<prefix>-NNNNN-of-MMMMM.gguf` for a 1-based `index`.
    pub fn format(prefix: &str, index: u32, count: u32) -> String {
        format!("{prefix}-{index:05}-of-{count:05}.gguf")
    }
}

fn parse_five_digits(bytes: &[u8]) -> Option<u32> {
    if bytes.len() != 5 || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let mut value = 0_u32;
    for &b in bytes {
        value = value * 10 + u32::from(b - b'0');
    }
    Some(value)
}

/// Whether `name` is a plain single-component file name with no path separators.
pub(crate) fn is_plain_file_name(name: &str) -> bool {
    let mut components = Path::new(name).components();
    matches!(components.next(), Some(Component::Normal(only)) if only == name)
        && components.next().is_none()
        && !name.contains(['/', '\\', ':'])
}

/// Whether `filename` is a GGUF sidecar module (`mmproj-*.gguf` or `mtp-*.gguf`).
fn is_sidecar(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    lower.starts_with("mmproj-") || lower.starts_with("mtp-")
}

/// Resolves a file or directory path to its ordered list of `.gguf` shard paths.
pub(crate) fn resolve_paths(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_dir() {
        resolve_dir(path)
    } else {
        resolve_file(path)
    }
}

fn resolve_file(path: &Path) -> Result<Vec<PathBuf>> {
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return Ok(vec![path.to_path_buf()]);
    };
    let Some(split) = SplitFilename::parse(file_name) else {
        return Ok(vec![path.to_path_buf()]);
    };
    if split.count == 1 {
        return Ok(vec![path.to_path_buf()]);
    }
    let dir = path.parent().unwrap_or(Path::new(""));
    let mut paths = Vec::with_capacity(split.count as usize);
    for idx in 1..=split.count {
        let sibling = SplitFilename::format(&split.prefix, idx, split.count);
        let full = dir.join(&sibling);
        if !full.exists() {
            return Err(Error::Split(SplitError::MissingShard { file: sibling }).in_file(path));
        }
        paths.push(full);
    }
    Ok(paths)
}

fn resolve_dir(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir).map_err(|error| Error::from(error).in_file(dir))? {
        let entry = entry.map_err(|error| Error::from(error).in_file(dir))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name.ends_with(".gguf") && !is_sidecar(name) && entry.path().is_file() {
            files.push(name.to_owned());
        }
    }
    if files.is_empty() {
        return Err(Error::Split(SplitError::NoFiles).in_file(dir));
    }
    files.sort();
    if files.len() == 1 {
        return resolve_file(&dir.join(&files[0]));
    }
    // Check whether all `.gguf` files belong to one split set.
    let Some(first) = SplitFilename::parse(&files[0]) else {
        return Err(
            Error::Split(SplitError::AmbiguousDirectory { count: files.len() }).in_file(dir),
        );
    };
    let all_same_set = files.iter().all(|name| {
        SplitFilename::parse(name)
            .is_some_and(|s| s.prefix == first.prefix && s.count == first.count)
    });
    if !all_same_set {
        return Err(
            Error::Split(SplitError::AmbiguousDirectory { count: files.len() }).in_file(dir),
        );
    }
    resolve_file(&dir.join(&files[0]))
}

/// Verifies optional `split.no`, `split.count`, and `split.tensors.count` metadata.
pub(crate) fn validate_split_metadata(files: &[GgufFile]) -> Result<()> {
    let expected_count = files.len() as u64;
    let total_tensors: u64 = files
        .iter()
        .map(|file| file.header().tensors().len() as u64)
        .sum();

    for (idx, file) in files.iter().enumerate() {
        let meta = file.header().metadata();
        // A file that was merged again keeps the key, with 0.
        let is_merged = |count| count == 0 && expected_count == 1;
        if let Some(count) = meta.count(SPLIT_COUNT_KEY)
            && count != expected_count
            && !is_merged(count)
        {
            return Err(Error::Split(SplitError::MetadataMismatch {
                detail: format!(
                    "shard {} declares split.count={count}, expected {expected_count}",
                    idx + 1
                ),
            })
            .in_file(file.path()));
        }
        if let Some(no) = meta.count(SPLIT_NO_KEY)
            && no != idx as u64
        {
            return Err(Error::Split(SplitError::MetadataMismatch {
                detail: format!("shard {} declares split.no={no}, expected {idx}", idx + 1),
            })
            .in_file(file.path()));
        }
        let declared_tensors = meta
            .count(SPLIT_TENSORS_COUNT_KEY)
            .or_else(|| {
                meta.i32(SPLIT_TENSORS_COUNT_KEY)
                    .and_then(|v| u64::try_from(v).ok())
            })
            .or_else(|| {
                meta.i64(SPLIT_TENSORS_COUNT_KEY)
                    .and_then(|v| u64::try_from(v).ok())
            });
        if let Some(declared) = declared_tensors
            && declared != total_tensors
        {
            return Err(Error::Split(SplitError::MetadataMismatch {
                detail: format!(
                    "shard {} declares split.tensors.count={declared}, but shards hold {total_tensors} tensors",
                    idx + 1
                ),
            })
            .in_file(file.path()));
        }
    }
    Ok(())
}
