//! Content-defined chunking and per-path codec policy (ARCHITECTURE.md §5).

use crate::frame::{Stage, LARGE_FRAME_SIZE};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    /// Documents, code, config. 16 / 64 / 256 KiB.
    Doc,
    /// Video, checkpoints, dataset shards. 1 / 4 / 16 MiB.
    Large,
}

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Profile::Doc => "doc",
            Profile::Large => "large",
        }
    }

    /// (min, avg, max) chunk sizes for FastCDC.
    pub fn sizes(self) -> (u32, u32, u32) {
        match self {
            Profile::Doc => (16 * 1024, 64 * 1024, 256 * 1024),
            Profile::Large => (1024 * 1024, 4 * 1024 * 1024, 16 * 1024 * 1024),
        }
    }

    pub fn frame_size(self) -> Option<u32> {
        match self {
            Profile::Doc => None,
            Profile::Large => Some(LARGE_FRAME_SIZE),
        }
    }
}

/// Files at least this big use the large profile even without a matching extension.
pub const LARGE_FILE_THRESHOLD: u64 = 64 * 1024 * 1024;

const LARGE_EXT: &[&str] = &[
    "mp4", "mov", "mkv", "webm", "avi", "mcap", "bag", "db3", "safetensors", "ckpt", "pt", "pth",
    "bin", "gguf", "npy", "npz", "parquet", "lance", "arrow", "tar", "h5", "hdf5", "zarr", "tfrecord",
];

/// Already-compressed formats: skip the compression trial entirely.
const COMPRESSED_EXT: &[&str] = &[
    "mp4", "mov", "mkv", "webm", "avi", "jpg", "jpeg", "png", "webp", "heic", "gif", "mp3", "aac",
    "m4a", "ogg", "flac", "zip", "gz", "tgz", "bz2", "xz", "zst", "7z", "rar", "npz", "pdf",
];

/// Raw numeric tensors: byte grouping helps (§5.4).
const TENSOR_EXT: &[&str] = &["safetensors", "npy", "ckpt", "pt", "pth", "bin", "gguf", "h5", "hdf5"];

fn ext(path: &Path) -> Option<String> {
    path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase())
}

pub fn profile_for(path: &Path, size: u64) -> Profile {
    match ext(path) {
        Some(e) if LARGE_EXT.contains(&e.as_str()) => Profile::Large,
        _ if size >= LARGE_FILE_THRESHOLD => Profile::Large,
        _ => Profile::Doc,
    }
}

/// Codec pipeline for a path. The encoder still drops compression if it doesn't pay.
///
/// Tensors get `byte_group(2)`, which assumes 16-bit values (bf16/fp16, the common
/// case for modern checkpoints). Choosing the width from the safetensors header is
/// an open item (ARCHITECTURE.md §17).
pub fn pipeline_for(path: &Path) -> Vec<Stage> {
    match ext(path) {
        Some(e) if COMPRESSED_EXT.contains(&e.as_str()) => vec![],
        Some(e) if TENSOR_EXT.contains(&e.as_str()) => vec![Stage::ByteGroup(2), Stage::Zstd(3)],
        _ => vec![Stage::Zstd(3)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles() {
        assert_eq!(profile_for(Path::new("a/notes.md"), 10), Profile::Doc);
        assert_eq!(profile_for(Path::new("ep_001.MCAP"), 10), Profile::Large);
        assert_eq!(profile_for(Path::new("blob.dat"), LARGE_FILE_THRESHOLD), Profile::Large);
    }

    #[test]
    fn pipelines() {
        assert!(pipeline_for(Path::new("v.mp4")).is_empty());
        assert_eq!(pipeline_for(Path::new("m.safetensors"))[0], Stage::ByteGroup(2));
        assert_eq!(pipeline_for(Path::new("x.json")), vec![Stage::Zstd(3)]);
    }
}
