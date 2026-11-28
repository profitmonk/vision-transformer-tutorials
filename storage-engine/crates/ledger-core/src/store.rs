//! Backends, packfiles and the verified object store (ARCHITECTURE.md §5.1, §6).
//!
//! Small objects (stored frame under [`LOOSE_THRESHOLD`]) are appended to an
//! in-memory pack and written as one immutable pack file of about
//! [`PACK_TARGET`] bytes. Large chunks are stored as loose objects. Packing is
//! implemented over the [`Backend`] trait, so it works the same on object
//! storage as on local disk.

use crate::frame::{self, Stage};
use crate::id::{Kind, ObjectId};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::SystemTime;

/// Stored objects at least this big are written loose; smaller ones are packed.
pub const LOOSE_THRESHOLD: usize = 1024 * 1024;
/// Target size of a pack file.
pub const PACK_TARGET: usize = 32 * 1024 * 1024;

pub const PACK_MAGIC: &[u8; 4] = b"LGP1";
pub const PACK_END_MAGIC: &[u8; 4] = b"LGPE";
const PACK_HEADER_LEN: usize = 8;
const PACK_FOOTER_LEN: usize = 48;
const INDEX_ENTRY_LEN: usize = 45;

/// One stored blob as listed by a backend.
#[derive(Clone, Debug)]
pub struct Listed {
    pub key: String,
    pub size: u64,
    pub modified: Option<SystemTime>,
}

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
    /// All keys under `prefix` ("" for everything).
    fn list(&self, prefix: &str) -> Result<Vec<Listed>>;
    fn delete(&self, key: &str) -> Result<()>;
    /// Make every object written so far durable (survive power loss).
    fn sync(&self) -> Result<()>;
}

pub struct LocalBackend {
    root: PathBuf,
    unsynced: Mutex<Vec<PathBuf>>,
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

impl LocalBackend {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Self { root, unsynced: Mutex::new(Vec::new()) })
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
        let tmp = dir.join(format!(".tmp-{}-{}", std::process::id(), TMP_COUNTER.fetch_add(1, Ordering::Relaxed)));
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(bytes)?;
            // Sync before the rename: otherwise a power loss can leave a
            // truncated file under the final name, and `put` would then trust
            // it forever because the key already exists.
            f.sync_all()?;
        }
        fs::rename(&tmp, &path)?;
        self.unsynced.lock().unwrap().push(path);
        Ok(true)
    }

    fn get(&self, key: &str) -> Result<Vec<u8>> {
        fs::read(self.path(key)).with_context(|| format!("reading object {key}"))
    }

    fn get_range(&self, key: &str, start: u64, len: u64) -> Result<Vec<u8>> {
        let mut f = fs::File::open(self.path(key)).with_context(|| format!("opening {key}"))?;
        f.seek(SeekFrom::Start(start))?;
        let mut buf = vec![0; len as usize];
        f.read_exact(&mut buf).with_context(|| format!("reading {len} bytes at {start} of {key}"))?;
        Ok(buf)
    }

    fn exists(&self, key: &str) -> Result<bool> {
        Ok(self.path(key).exists())
    }

    fn list(&self, prefix: &str) -> Result<Vec<Listed>> {
        let base = self.path(prefix);
        if !base.exists() {
            return Ok(vec![]);
        }
        let mut out = Vec::new();
        for e in walkdir::WalkDir::new(&base) {
            let e = e?;
            if e.file_type().is_file() && !e.file_name().to_string_lossy().starts_with(".tmp-") {
                let md = e.metadata()?;
                let key = e.path().strip_prefix(&self.root)?.to_string_lossy().into_owned();
                out.push(Listed { key, size: md.len(), modified: md.modified().ok() });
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

    fn sync(&self) -> Result<()> {
        let paths = std::mem::take(&mut *self.unsynced.lock().unwrap());
        let mut dirs: HashSet<PathBuf> = HashSet::new();
        for p in &paths {
            // A file deleted since (by GC) needs no sync.
            if let Ok(f) = fs::File::open(p) {
                f.sync_all().with_context(|| format!("syncing {}", p.display()))?;
            }
            if let Some(d) = p.parent() {
                dirs.insert(d.to_path_buf());
            }
        }
        for d in dirs {
            if let Ok(f) = fs::File::open(&d) {
                f.sync_all().with_context(|| format!("syncing directory {}", d.display()))?;
            }
        }
        Ok(())
    }
}

/// Loose-object key: hash characters first, so load spreads across partitions (§6).
pub fn object_key(id: &ObjectId) -> String {
    let hex = id.hex();
    format!("{}/{}.{}", &hex[..2], &hex[2..], id.kind().prefix())
}

pub fn parse_object_key(key: &str) -> Option<ObjectId> {
    let (dir, rest) = key.split_once('/')?;
    let (body, prefix) = rest.rsplit_once('.')?;
    if dir.len() != 2 || prefix.len() != 1 {
        return None;
    }
    let kind = Kind::from_prefix(prefix.chars().next()?)?;
    let bytes = data_encoding::HEXLOWER.decode(format!("{dir}{body}").as_bytes()).ok()?;
    Some(ObjectId::new(kind, bytes.try_into().ok()?))
}

fn kind_from_byte(b: u8) -> Option<Kind> {
    Some(match b {
        1 => Kind::Chunk,
        2 => Kind::Manifest,
        3 => Kind::Tree,
        4 => Kind::Commit,
        _ => return None,
    })
}

/// Where a packed object lives.
#[derive(Clone, Debug)]
pub struct PackLoc {
    pub pack: String,
    pub offset: u64,
    pub len: u32,
}

/// One pack file and the objects it contains (from its own index).
#[derive(Clone, Debug)]
pub struct PackInfo {
    pub key: String,
    pub size: u64,
    pub modified: Option<SystemTime>,
    pub entries: Vec<(ObjectId, u64, u32)>,
}

struct PackBuilder {
    buf: Vec<u8>,
    entries: Vec<(ObjectId, u64, u32)>,
    ids: HashMap<ObjectId, (u64, u32)>,
}

impl PackBuilder {
    fn new() -> Self {
        let mut buf = Vec::with_capacity(PACK_TARGET + LOOSE_THRESHOLD);
        buf.extend_from_slice(PACK_MAGIC);
        buf.extend_from_slice(&[1, 0, 0, 0]);
        Self { buf, entries: Vec::new(), ids: HashMap::new() }
    }

    /// Finish the pack: append the sorted index and footer.
    fn finish(mut self) -> (Vec<u8>, Vec<(ObjectId, u64, u32)>) {
        let mut entries = self.entries;
        entries.sort_by(|a, b| (a.0.kind() as u8, a.0.hash()).cmp(&(b.0.kind() as u8, b.0.hash())));
        let index_offset = self.buf.len() as u64;
        let mut index = Vec::with_capacity(4 + entries.len() * INDEX_ENTRY_LEN);
        index.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for (id, off, len) in &entries {
            index.push(id.kind() as u8);
            index.extend_from_slice(id.hash());
            index.extend_from_slice(&off.to_le_bytes());
            index.extend_from_slice(&len.to_le_bytes());
        }
        let index_hash = blake3::hash(&index);
        self.buf.extend_from_slice(&index);
        self.buf.extend_from_slice(&index_offset.to_le_bytes());
        self.buf.extend_from_slice(&(index.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(index_hash.as_bytes());
        self.buf.extend_from_slice(PACK_END_MAGIC);
        (self.buf, entries)
    }
}

/// Parse a pack's index from its footer and index bytes.
pub fn parse_pack_index(footer: &[u8], index: &[u8]) -> Result<Vec<(ObjectId, u64, u32)>> {
    if footer.len() != PACK_FOOTER_LEN || &footer[44..48] != PACK_END_MAGIC {
        bail!("bad pack footer");
    }
    if blake3::hash(index).as_bytes() != &footer[12..44] {
        bail!("pack index checksum mismatch");
    }
    let count = u32::from_le_bytes(index.get(..4).ok_or_else(|| anyhow!("short index"))?.try_into()?) as usize;
    if index.len() != 4 + count * INDEX_ENTRY_LEN {
        bail!("pack index length mismatch");
    }
    let mut out = Vec::with_capacity(count);
    for e in index[4..].chunks(INDEX_ENTRY_LEN) {
        let kind = kind_from_byte(e[0]).ok_or_else(|| anyhow!("bad kind in pack index"))?;
        let id = ObjectId::new(kind, e[1..33].try_into()?);
        out.push((id, u64::from_le_bytes(e[33..41].try_into()?), u32::from_le_bytes(e[41..45].try_into()?)));
    }
    Ok(out)
}

/// Result of writing a chunk.
pub struct PutChunk {
    pub id: ObjectId,
    pub new: bool,
    pub stored_len: u64,
}

/// Content-addressed object store with packing and verification on every read.
pub struct ObjectStore {
    backend: Box<dyn Backend>,
    index: RwLock<HashMap<ObjectId, PackLoc>>,
    packs: RwLock<HashMap<String, PackInfo>>,
    pending: Mutex<PackBuilder>,
    load_errors: Vec<String>,
}

impl ObjectStore {
    pub fn new(backend: Box<dyn Backend>) -> Result<Self> {
        let mut s = Self {
            backend,
            index: RwLock::new(HashMap::new()),
            packs: RwLock::new(HashMap::new()),
            pending: Mutex::new(PackBuilder::new()),
            load_errors: Vec::new(),
        };
        s.load_packs()?;
        Ok(s)
    }

    pub fn local(path: &Path) -> Result<Self> {
        Self::new(Box::new(LocalBackend::new(path)?))
    }

    fn load_packs(&mut self) -> Result<()> {
        for l in self.backend.list("packs")? {
            if !l.key.ends_with(".pack") {
                continue;
            }
            match self.read_pack_index(&l) {
                Ok(info) => self.register_pack(info),
                // A damaged pack must not make the whole repository unreadable.
                Err(e) => self.load_errors.push(format!("{}: {e:#}", l.key)),
            }
        }
        Ok(())
    }

    fn read_pack_index(&self, l: &Listed) -> Result<PackInfo> {
        if l.size < (PACK_HEADER_LEN + PACK_FOOTER_LEN) as u64 {
            bail!("pack too small");
        }
        let footer = self.backend.get_range(&l.key, l.size - PACK_FOOTER_LEN as u64, PACK_FOOTER_LEN as u64)?;
        let index_offset = u64::from_le_bytes(footer[0..8].try_into()?);
        let index_len = u32::from_le_bytes(footer[8..12].try_into()?) as u64;
        let consistent = index_offset
            .checked_add(index_len + PACK_FOOTER_LEN as u64)
            .is_some_and(|end| end == l.size && index_offset >= PACK_HEADER_LEN as u64);
        if !consistent {
            bail!("pack index offset is inconsistent with file size");
        }
        let index = self.backend.get_range(&l.key, index_offset, index_len)?;
        let entries = parse_pack_index(&footer, &index)?;
        // The index checksum only proves the index is intact, not that its
        // entries are sane: an entry outside the data region would later make
        // a read allocate up to 4 GiB or fail confusingly.
        if let Some((id, off, len)) = entries
            .iter()
            .find(|(_, off, len)| *off < PACK_HEADER_LEN as u64 || off + *len as u64 > index_offset)
        {
            bail!("pack index entry {id} ({len} bytes at {off}) lies outside the pack's data");
        }
        Ok(PackInfo { key: l.key.clone(), size: l.size, modified: l.modified, entries })
    }

    fn register_pack(&self, info: PackInfo) {
        let mut index = self.index.write().unwrap();
        for (id, off, len) in &info.entries {
            index.insert(*id, PackLoc { pack: info.key.clone(), offset: *off, len: *len });
        }
        self.packs.write().unwrap().insert(info.key.clone(), info);
    }

    /// Packs that could not be read when the store was opened.
    pub fn load_errors(&self) -> &[String] {
        &self.load_errors
    }

    pub fn backend(&self) -> &dyn Backend {
        self.backend.as_ref()
    }

    pub fn has(&self, id: &ObjectId) -> Result<bool> {
        if self.pending.lock().unwrap().ids.contains_key(id) || self.index.read().unwrap().contains_key(id) {
            return Ok(true);
        }
        self.backend.exists(&object_key(id))
    }

    /// Store an encoded frame. Returns true if newly stored.
    fn put_encoded(&self, id: ObjectId, enc: &[u8], force_repack: bool) -> Result<bool> {
        if enc.len() >= LOOSE_THRESHOLD {
            return self.backend.put(&object_key(&id), enc);
        }
        let mut p = self.pending.lock().unwrap();
        if p.ids.contains_key(&id) || (!force_repack && self.index.read().unwrap().contains_key(&id)) {
            return Ok(false);
        }
        let off = p.buf.len() as u64;
        p.buf.extend_from_slice(enc);
        p.entries.push((id, off, enc.len() as u32));
        p.ids.insert(id, (off, enc.len() as u32));
        if p.buf.len() >= PACK_TARGET {
            self.flush_locked(&mut p)?;
        }
        Ok(true)
    }

    fn flush_locked(&self, p: &mut PackBuilder) -> Result<()> {
        if p.entries.is_empty() {
            return Ok(());
        }
        let builder = std::mem::replace(p, PackBuilder::new());
        let (bytes, entries) = builder.finish();
        let key = format!("packs/{}.pack", blake3::hash(&bytes).to_hex());
        self.backend.put(&key, &bytes)?;
        self.register_pack(PackInfo { key, size: bytes.len() as u64, modified: Some(SystemTime::now()), entries });
        Ok(())
    }

    /// Write out the pending pack (not yet durable; see [`Self::sync`]).
    pub fn flush(&self) -> Result<()> {
        let mut p = self.pending.lock().unwrap();
        self.flush_locked(&mut p)
    }

    /// Flush and make every object written so far durable. Called before any
    /// ref update, so a ref never points at data that could vanish in a crash.
    pub fn sync(&self) -> Result<()> {
        self.flush()?;
        self.backend.sync()
    }

    /// Raw stored frame of an object, wherever it lives.
    pub fn get_raw(&self, id: &ObjectId) -> Result<Vec<u8>> {
        {
            let p = self.pending.lock().unwrap();
            if let Some(&(off, len)) = p.ids.get(id) {
                return Ok(p.buf[off as usize..off as usize + len as usize].to_vec());
            }
        }
        let loc = self.index.read().unwrap().get(id).cloned();
        match loc {
            Some(l) => self.backend.get_range(&l.pack, l.offset, l.len as u64),
            None => self.backend.get(&object_key(id)).with_context(|| format!("object {id} not found")),
        }
    }

    pub fn put_chunk(&self, plain: &[u8], stages: &[Stage], frame_size: Option<u32>) -> Result<PutChunk> {
        let id = ObjectId::for_chunk(plain);
        if self.has(&id)? {
            return Ok(PutChunk { id, new: false, stored_len: 0 });
        }
        let enc = frame::encode_chunk(plain, stages, frame_size)?;
        let new = self.put_encoded(id, &enc, false)?;
        Ok(PutChunk { id, new, stored_len: if new { enc.len() as u64 } else { 0 } })
    }

    /// Read and fully verify a chunk.
    pub fn get_chunk(&self, id: &ObjectId) -> Result<Vec<u8>> {
        let raw = self.get_raw(id)?;
        let plain = frame::decode_chunk(&raw).with_context(|| format!("decoding {id}"))?;
        if ObjectId::for_chunk(&plain) != *id {
            bail!("integrity error: chunk {id} does not match its hash");
        }
        Ok(plain)
    }

    /// Read a byte range of a chunk, decoding only the frames needed.
    /// Not yet verified (Bao outboards, §3.1, are planned).
    pub fn get_chunk_range(&self, id: &ObjectId, start: u64, len: u64) -> Result<Vec<u8>> {
        frame::decode_range(&self.get_raw(id)?, start, len)
    }

    /// Store a structured object (manifest, tree, commit) zstd-compressed.
    pub fn put_object(&self, kind: Kind, encoded: &[u8]) -> Result<ObjectId> {
        let id = ObjectId::for_object(kind, encoded);
        if !self.has(&id)? {
            let enc = frame::encode_chunk(encoded, &[Stage::Zstd(3)], None)?;
            self.put_encoded(id, &enc, false)?;
        }
        Ok(id)
    }

    /// Read and verify a structured object.
    pub fn get_object(&self, id: &ObjectId) -> Result<Vec<u8>> {
        let raw = self.get_raw(id)?;
        let bytes = frame::decode_chunk(&raw).with_context(|| format!("decoding {id}"))?;
        if ObjectId::for_object(id.kind(), &bytes) != *id {
            bail!("integrity error: object {id} does not match its hash");
        }
        Ok(bytes)
    }

    // ----- inventory and GC support -----

    pub fn packs(&self) -> Vec<PackInfo> {
        self.packs.read().unwrap().values().cloned().collect()
    }

    /// Loose objects (not in packs).
    pub fn loose(&self) -> Result<Vec<(ObjectId, Listed)>> {
        Ok(self
            .backend
            .list("")?
            .into_iter()
            .filter_map(|l| parse_object_key(&l.key).map(|id| (id, l)))
            .collect())
    }

    /// Every stored object ID (packed and loose).
    pub fn all_ids(&self) -> Result<HashSet<ObjectId>> {
        let mut ids: HashSet<ObjectId> = self.index.read().unwrap().keys().copied().collect();
        ids.extend(self.pending.lock().unwrap().ids.keys().copied());
        ids.extend(self.loose()?.into_iter().map(|(id, _)| id));
        Ok(ids)
    }

    /// Copy objects into the pending pack even though they are already packed
    /// elsewhere. Used by GC compaction; call [`Self::sync`] before deleting the
    /// old pack.
    pub fn repack(&self, ids: &[ObjectId]) -> Result<()> {
        for id in ids {
            let raw = self.get_raw(id)?;
            self.put_encoded(*id, &raw, true)?;
        }
        Ok(())
    }

    /// Delete a pack. Index entries that point into it are dropped (entries
    /// already moved elsewhere by [`Self::repack`] are kept).
    pub fn delete_pack(&self, key: &str) -> Result<()> {
        self.index.write().unwrap().retain(|_, loc| loc.pack != key);
        self.packs.write().unwrap().remove(key);
        self.backend.delete(key)
    }

    pub fn delete_loose(&self, id: &ObjectId) -> Result<()> {
        self.backend.delete(&object_key(id))
    }
}

impl Drop for ObjectStore {
    fn drop(&mut self) {
        // Best effort: don't lose objects buffered by a read-only command.
        let _ = self.flush();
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
    fn small_objects_are_packed_and_survive_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let ids: Vec<ObjectId> = {
            let s = ObjectStore::local(dir.path()).unwrap();
            let ids = (0..2000)
                .map(|i| s.put_chunk(format!("object number {i}").as_bytes(), &[], None).unwrap().id)
                .collect();
            s.sync().unwrap();
            ids
        };
        let s = ObjectStore::local(dir.path()).unwrap();
        assert!(s.load_errors().is_empty());
        assert_eq!(s.packs().len(), 1);
        assert!(s.loose().unwrap().is_empty());
        for (i, id) in ids.iter().enumerate() {
            assert_eq!(s.get_chunk(id).unwrap(), format!("object number {i}").as_bytes());
        }
    }

    #[test]
    fn large_chunks_are_loose() {
        let dir = tempfile::tempdir().unwrap();
        let s = ObjectStore::local(dir.path()).unwrap();
        let mut data = vec![0u8; 2 * LOOSE_THRESHOLD];
        blake3::Hasher::new().update(b"x").finalize_xof().fill(&mut data);
        let id = s.put_chunk(&data, &[], None).unwrap().id;
        assert_eq!(s.loose().unwrap().len(), 1);
        assert_eq!(s.get_chunk(&id).unwrap(), data);
    }

    #[test]
    fn detects_corruption_in_loose_and_packed_objects() {
        let dir = tempfile::tempdir().unwrap();
        let mut big = vec![0u8; 2 * LOOSE_THRESHOLD];
        blake3::Hasher::new().update(b"y").finalize_xof().fill(&mut big);
        let (loose_id, packed_id) = {
            let s = ObjectStore::local(dir.path()).unwrap();
            let l = s.put_chunk(&big, &[], None).unwrap().id;
            let p = s.put_chunk(&[7u8; 5000], &[], None).unwrap().id;
            s.sync().unwrap();
            (l, p)
        };
        // Flip a byte in the loose object.
        let lp = dir.path().join(object_key(&loose_id));
        let mut raw = fs::read(&lp).unwrap();
        let n = raw.len();
        raw[n - 1] ^= 1;
        fs::write(&lp, raw).unwrap();
        // Flip a byte inside the packed object's data (index stays valid).
        let pack = fs::read_dir(dir.path().join("packs")).unwrap().next().unwrap().unwrap().path();
        let mut praw = fs::read(&pack).unwrap();
        praw[PACK_HEADER_LEN + 100] ^= 1;
        fs::write(&pack, praw).unwrap();

        let s = ObjectStore::local(dir.path()).unwrap();
        assert!(s.get_chunk(&loose_id).unwrap_err().to_string().contains("integrity"));
        assert!(s.get_chunk(&packed_id).is_err());
    }

    #[test]
    fn damaged_pack_index_is_reported_not_fatal() {
        let dir = tempfile::tempdir().unwrap();
        {
            let s = ObjectStore::local(dir.path()).unwrap();
            s.put_chunk(b"abc", &[], None).unwrap();
            s.sync().unwrap();
        }
        let pack = fs::read_dir(dir.path().join("packs")).unwrap().next().unwrap().unwrap().path();
        let mut praw = fs::read(&pack).unwrap();
        let n = praw.len();
        praw[n - PACK_FOOTER_LEN - 3] ^= 1; // inside the index
        fs::write(&pack, praw).unwrap();
        let s = ObjectStore::local(dir.path()).unwrap();
        assert_eq!(s.load_errors().len(), 1);
    }

    #[test]
    fn repack_then_delete_keeps_objects() {
        let dir = tempfile::tempdir().unwrap();
        let s = ObjectStore::local(dir.path()).unwrap();
        let a = s.put_chunk(b"keep me", &[], None).unwrap().id;
        let _b = s.put_chunk(b"garbage", &[], None).unwrap().id;
        s.sync().unwrap();
        let old = s.packs()[0].key.clone();
        s.repack(&[a]).unwrap();
        s.sync().unwrap();
        s.delete_pack(&old).unwrap();
        assert_eq!(s.packs().len(), 1);
        assert_eq!(s.get_chunk(&a).unwrap(), b"keep me");
        drop(s);
        let s = ObjectStore::local(dir.path()).unwrap();
        assert_eq!(s.get_chunk(&a).unwrap(), b"keep me");
        assert_eq!(s.all_ids().unwrap().len(), 1);
    }

    #[test]
    fn key_roundtrip() {
        let id = ObjectId::for_object(Kind::Tree, b"abc");
        assert_eq!(parse_object_key(&object_key(&id)), Some(id));
        assert_eq!(parse_object_key("packs/abc.pack"), None);
    }
}
