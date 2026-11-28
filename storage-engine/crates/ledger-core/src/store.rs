//! Backends and the verified object store (ARCHITECTURE.md §6).

use crate::frame::{self, Stage};
use crate::id::{Kind, ObjectId};
use anyhow::{bail, Context, Result};
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Minimal storage interface. Backends store opaque immutable blobs by key.
///
/// v1 is synchronous; the trait becomes async when remote backends arrive (M4).
/// That is an API change, not a format change.
pub trait Backend: Send + Sync {
    /// Store `bytes` under `key` if absent. Returns true if it was newly written.
    fn put(&self, key: &str, bytes: &[u8]) -> Result<bool>;
    fn get(&self, key: &str) -> Result<Vec<u8>>;
    fn get_range(&self, key: &str, start: u64, len: u64) -> Result<Vec<u8>>;
    fn exists(&self, key: &str) -> Result<bool>;
    /// All keys and their stored sizes.
    fn list(&self) -> Result<Vec<(String, u64)>>;
    fn delete(&self, key: &str) -> Result<()>;
}

pub struct LocalBackend {
    root: PathBuf,
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

impl LocalBackend {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Self { root })
    }

    fn path(&self, key: &str) -> PathBuf {
        self.root.join(key)
    }
}

impl Backend for LocalBackend {
    fn put(&self, key: &str, bytes: &[u8]) -> Result<bool> {
        let path = self.path(key);
        if path.exists() {
            return Ok(false);
        }
        let dir = path.parent().expect("object keys have a directory");
        fs::create_dir_all(dir)?;
        let tmp = dir.join(format!(
            ".tmp-{}-{}",
            std::process::id(),
            TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(bytes)?;
            // Durability note: objects are not fsynced individually in v1. A batched
            // sync before the ref update is planned (see README "Known gaps").
        }
        fs::rename(&tmp, &path)?;
        Ok(true)
    }

    fn get(&self, key: &str) -> Result<Vec<u8>> {
        fs::read(self.path(key)).with_context(|| format!("reading object {key}"))
    }

    fn get_range(&self, key: &str, start: u64, len: u64) -> Result<Vec<u8>> {
        let mut f = fs::File::open(self.path(key)).with_context(|| format!("opening object {key}"))?;
        f.seek(SeekFrom::Start(start))?;
        let mut buf = vec![0; len as usize];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn exists(&self, key: &str) -> Result<bool> {
        Ok(self.path(key).exists())
    }

    fn list(&self) -> Result<Vec<(String, u64)>> {
        let mut out = Vec::new();
        for e in walkdir::WalkDir::new(&self.root) {
            let e = e?;
            if e.file_type().is_file() && !e.file_name().to_string_lossy().starts_with(".tmp-") {
                let rel = e.path().strip_prefix(&self.root)?.to_string_lossy().into_owned();
                out.push((rel, e.metadata()?.len()));
            }
        }
        Ok(out)
    }

    fn delete(&self, key: &str) -> Result<()> {
        match fs::remove_file(self.path(key)) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.into()),
        }
    }
}

/// Key layout: hash characters first, so load spreads across partitions (§6).
pub fn object_key(id: &ObjectId) -> String {
    let hex = id.hex();
    format!("{}/{}.{}", &hex[..2], &hex[2..], id.kind().prefix())
}

pub fn parse_object_key(key: &str) -> Option<ObjectId> {
    let (dir, rest) = key.split_once('/')?;
    let (body, prefix) = rest.rsplit_once('.')?;
    let kind = Kind::from_prefix(prefix.chars().next()?)?;
    let bytes = data_encoding::HEXLOWER.decode(format!("{dir}{body}").as_bytes()).ok()?;
    Some(ObjectId::new(kind, bytes.try_into().ok()?))
}

/// Result of writing a chunk.
pub struct PutChunk {
    pub id: ObjectId,
    pub new: bool,
    pub stored_len: u64,
}

/// Content-addressed object store with verification on every read.
pub struct ObjectStore {
    backend: Box<dyn Backend>,
}

impl ObjectStore {
    pub fn new(backend: Box<dyn Backend>) -> Self {
        Self { backend }
    }

    pub fn local(path: &Path) -> Result<Self> {
        Ok(Self::new(Box::new(LocalBackend::new(path)?)))
    }

    pub fn backend(&self) -> &dyn Backend {
        self.backend.as_ref()
    }

    pub fn has(&self, id: &ObjectId) -> Result<bool> {
        self.backend.exists(&object_key(id))
    }

    pub fn put_chunk(&self, plain: &[u8], stages: &[Stage], frame_size: Option<u32>) -> Result<PutChunk> {
        let id = ObjectId::for_chunk(plain);
        let key = object_key(&id);
        if self.backend.exists(&key)? {
            return Ok(PutChunk { id, new: false, stored_len: 0 });
        }
        let enc = frame::encode_chunk(plain, stages, frame_size)?;
        let new = self.backend.put(&key, &enc)?;
        Ok(PutChunk { id, new, stored_len: if new { enc.len() as u64 } else { 0 } })
    }

    /// Read and fully verify a chunk.
    pub fn get_chunk(&self, id: &ObjectId) -> Result<Vec<u8>> {
        let raw = self.backend.get(&object_key(id))?;
        let plain = frame::decode_chunk(&raw).with_context(|| format!("decoding {id}"))?;
        if ObjectId::for_chunk(&plain) != *id {
            bail!("integrity error: chunk {id} does not match its hash");
        }
        Ok(plain)
    }

    /// Read a byte range of a chunk, decoding only the frames needed.
    /// Not yet verified (Bao outboards, §3.1, are planned).
    pub fn get_chunk_range(&self, id: &ObjectId, start: u64, len: u64) -> Result<Vec<u8>> {
        let raw = self.backend.get(&object_key(id))?;
        frame::decode_range(&raw, start, len)
    }

    /// Store a structured object (manifest, tree, commit) zstd-compressed.
    pub fn put_object(&self, kind: Kind, encoded: &[u8]) -> Result<ObjectId> {
        let id = ObjectId::for_object(kind, encoded);
        let key = object_key(&id);
        if !self.backend.exists(&key)? {
            let enc = frame::encode_chunk(encoded, &[Stage::Zstd(3)], None)?;
            self.backend.put(&key, &enc)?;
        }
        Ok(id)
    }

    /// Read and verify a structured object.
    pub fn get_object(&self, id: &ObjectId) -> Result<Vec<u8>> {
        let raw = self.backend.get(&object_key(id))?;
        let bytes = frame::decode_chunk(&raw).with_context(|| format!("decoding {id}"))?;
        if ObjectId::for_object(id.kind(), &bytes) != *id {
            bail!("integrity error: object {id} does not match its hash");
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn put_get_verify_and_dedup() {
        let dir = tempfile::tempdir().unwrap();
        let s = ObjectStore::local(dir.path()).unwrap();
        let a = s.put_chunk(b"hello world", &[Stage::Zstd(3)], None).unwrap();
        assert!(a.new);
        let b = s.put_chunk(b"hello world", &[Stage::Zstd(3)], None).unwrap();
        assert!(!b.new);
        assert_eq!(s.get_chunk(&a.id).unwrap(), b"hello world");
    }

    #[test]
    fn detects_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let s = ObjectStore::local(dir.path()).unwrap();
        let data = vec![42u8; 5000];
        let id = s.put_chunk(&data, &[], None).unwrap().id;
        let path = dir.path().join(object_key(&id));
        let mut raw = fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 1;
        fs::write(&path, raw).unwrap();
        let err = s.get_chunk(&id).unwrap_err().to_string();
        assert!(err.contains("integrity"), "{err}");
    }

    #[test]
    fn key_roundtrip() {
        let id = ObjectId::for_object(Kind::Tree, b"abc");
        assert_eq!(parse_object_key(&object_key(&id)), Some(id));
    }
}
