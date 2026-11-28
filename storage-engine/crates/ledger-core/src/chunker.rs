//! Chunking profiles and per-path codec policy (ARCHITECTURE.md §5).

use crate::frame::{Stage, LARGE_FRAME_SIZE};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    /// Documents, code, config. Content-defined, 16 / 64 / 256 KiB.
    Doc,
    /// Video, archives, dataset shards. Content-defined, 1 / 4 / 16 MiB.
    Large,
    /// Model weights and raw arrays: fixed [`TENSOR_CHUNK`] chunks aligned to
    /// the tensor data (see [`tensor_origin`]), so a fine-tune's chunks line
    /// up byte for byte with its base model's and can be stored as XOR deltas
    /// (§5.4). Content-defined boundaries would not line up: a fine-tune
    /// changes nearly every byte, so its cut points land elsewhere.
    Tensor,
}

/// Chunk size of the tensor profile.
pub const TENSOR_CHUNK: u32 = 4 * 1024 * 1024;

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Profile::Doc => "doc",
            Profile::Large => "large",
            Profile::Tensor => "tensor",
        }
    }

    /// (min, avg, max) chunk sizes. For the fixed-size tensor profile all
    /// three are [`TENSOR_CHUNK`].
    pub fn sizes(self) -> (u32, u32, u32) {
        match self {
            Profile::Doc => (16 * 1024, 64 * 1024, 256 * 1024),
            Profile::Large => (1024 * 1024, 4 * 1024 * 1024, 16 * 1024 * 1024),
            Profile::Tensor => (TENSOR_CHUNK, TENSOR_CHUNK, TENSOR_CHUNK),
        }
    }

    pub fn frame_size(self) -> Option<u32> {
        match self {
            Profile::Doc => None,
            Profile::Large | Profile::Tensor => Some(LARGE_FRAME_SIZE),
        }
    }
}

/// Files at least this big use the large profile even without a matching extension.
pub const LARGE_FILE_THRESHOLD: u64 = 64 * 1024 * 1024;

const LARGE_EXT: &[&str] = &[
    "mp4", "mov", "mkv", "webm", "avi", "mcap", "bag", "db3", "npz", "parquet", "lance", "arrow", "tar",
    "h5", "hdf5", "zarr", "tfrecord",
];

/// Uncompressed weight and array files, chunked with the tensor profile.
const TENSOR_PROFILE_EXT: &[&str] = &["safetensors", "bin", "pt", "pth", "ckpt", "gguf", "npy"];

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
        Some(e) if TENSOR_PROFILE_EXT.contains(&e.as_str()) => Profile::Tensor,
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

/// Largest safetensors header we accept (the format's own limit is 100 MB).
const MAX_SAFETENSORS_HEADER: u64 = 100_000_000;

/// Bytes of a file's start that [`tensor_origin`] looks at.
pub const ORIGIN_PEEK_LEN: usize = 9;

/// Where tensor-profile chunk boundaries are anchored: chunks start at
/// `origin + k·TENSOR_CHUNK` (k may be negative), clipped to the file.
///
/// For a safetensors file the origin is the start of the tensor data, i.e.
/// after the 8-byte little-endian header length and the JSON header. A
/// fine-tune whose header differs in length from its base's (different
/// `__metadata__`, say) then still has every data chunk at the same offset
/// relative to the data as the base, which is what XOR deltas need. Anchoring
/// on absolute file offsets would shift every chunk by the length difference
/// and lose the whole delta. For other formats the origin is 0: their headers
/// (GGUF, pickle) need real parsing, and same-architecture pairs usually have
/// identical header lengths anyway.
///
/// `first` holds the file's first [`ORIGIN_PEEK_LEN`] bytes (fewer if shorter).
/// Anything that doesn't look like a safetensors header gives origin 0.
pub fn tensor_origin(path: &Path, first: &[u8], size: u64) -> u64 {
    if ext(path).as_deref() != Some("safetensors") || first.len() < ORIGIN_PEEK_LEN || first[8] != b'{' {
        return 0;
    }
    let header = u64::from_le_bytes(first[..8].try_into().expect("8 bytes"));
    if header > MAX_SAFETENSORS_HEADER || 8 + header > size {
        return 0;
    }
    8 + header
}

/// `(offset, len)` of each tensor-profile chunk of a `size`-byte file.
pub fn tensor_chunks(origin: u64, size: u64) -> impl Iterator<Item = (u64, u64)> {
    let step = TENSOR_CHUNK as u64;
    let first = match origin % step {
        0 => step,
        head => head,
    };
    let mut off = 0;
    std::iter::from_fn(move || {
        if off >= size {
            return None;
        }
        let end = if off == 0 { first } else { off + step }.min(size);
        let c = (off, end - off);
        off = end;
        Some(c)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles() {
        assert_eq!(profile_for(Path::new("a/notes.md"), 10), Profile::Doc);
        assert_eq!(profile_for(Path::new("ep_001.MCAP"), 10), Profile::Large);
        assert_eq!(profile_for(Path::new("blob.dat"), LARGE_FILE_THRESHOLD), Profile::Large);
        assert_eq!(profile_for(Path::new("model.safetensors"), 10), Profile::Tensor);
        assert_eq!(profile_for(Path::new("w.GGUF"), LARGE_FILE_THRESHOLD), Profile::Tensor);
        assert_eq!(profile_for(Path::new("x.h5"), 10), Profile::Large);
    }

    #[test]
    fn pipelines() {
        assert!(pipeline_for(Path::new("v.mp4")).is_empty());
        assert_eq!(pipeline_for(Path::new("m.safetensors"))[0], Stage::ByteGroup(2));
        assert_eq!(pipeline_for(Path::new("x.json")), vec![Stage::Zstd(3)]);
    }

    #[test]
    fn safetensors_origin() {
        let st = Path::new("m.safetensors");
        let mut first = 100u64.to_le_bytes().to_vec();
        first.push(b'{');
        assert_eq!(tensor_origin(st, &first, 1000), 108);
        // Not JSON, too short, header past the end, or another format: origin 0.
        assert_eq!(tensor_origin(st, &[100, 0, 0, 0, 0, 0, 0, 0, b'x'], 1000), 0);
        assert_eq!(tensor_origin(st, &first[..5], 1000), 0);
        assert_eq!(tensor_origin(st, &first, 50), 0);
        assert_eq!(tensor_origin(Path::new("m.bin"), &first, 1000), 0);
    }

    #[test]
    fn tensor_chunk_boundaries() {
        let c = TENSOR_CHUNK as u64;
        let all = |origin, size| tensor_chunks(origin, size).collect::<Vec<_>>();
        assert_eq!(all(0, 0), vec![]);
        assert_eq!(all(0, 10), vec![(0, 10)]);
        assert_eq!(all(0, 2 * c + 1), vec![(0, c), (c, c), (2 * c, 1)]);
        // The header is its own chunk; data chunks start at the origin.
        assert_eq!(all(108, 2 * c), vec![(0, 108), (108, c), (108 + c, c - 108)]);
        assert_eq!(all(c, c + 5), vec![(0, c), (c, 5)]);
        // A header longer than a chunk: boundaries are still origin + k·chunk.
        assert_eq!(all(c + 8, 2 * c), vec![(0, 8), (8, c), (c + 8, c - 8)]);
    }
}
