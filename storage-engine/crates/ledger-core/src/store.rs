//! Backends, packfiles and the verified object store (ARCHITECTURE.md §5.1, §6).
//!
//! Small objects (stored frame under [`LOOSE_THRESHOLD`]) are appended to an
//! in-memory pack and written as one immutable pack file of about
//! [`PACK_TARGET`] bytes. Large chunks are stored as loose objects. Packing is
//! implemented over the [`Backend`] trait, so it works the same on object
//! storage as on local disk.
//!
//! **Encrypted repositories** (`crypto.rs`): with [`ObjectStore::with_keys`],
//! every ID is keyed, every object is sealed when written and opened when
//! read, and outboard nodes are encrypted. The store is the only place that
//! touches keys; everything above it sees plaintext and IDs as before.

use crate::crypto::{RepoKeys, Sealer};
use crate::frame::{self, ChunkHeader, Stage};
use crate::id::{Kind, ObjectId};
use crate::outboard::{self, NODE_LEN};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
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
    /// Directories holding objects this process found already stored and
    /// relies on (dedup, pack index). Another process may have renamed them
    /// into place without syncing (it was killed first), so the next sync
    /// fsyncs these directories too (formal/tla/Snapshot.tla, DUR-1).
    reused_dirs: Mutex<HashSet<PathBuf>>,
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

impl LocalBackend {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Self { root, unsynced: Mutex::new(Vec::new()), reused_dirs: Mutex::new(HashSet::new()) })
    }

    fn path(&self, key: &str) -> PathBuf {
        self.root.join(key)
    }

    fn note_reused(&self, path: &Path) {
        if let Some(d) = path.parent() {
            self.reused_dirs.lock().unwrap().insert(d.to_path_buf());
        }
    }

    /// The files and directories the next [`Backend::sync`] must fsync
    /// (files first, then directories). Taking the plan resets it.
    fn take_sync_plan(&self) -> (Vec<PathBuf>, Vec<PathBuf>) {
        let paths = std::mem::take(&mut *self.unsynced.lock().unwrap());
        let mut dirs: HashSet<PathBuf> = std::mem::take(&mut *self.reused_dirs.lock().unwrap());
        dirs.extend(paths.iter().filter_map(|p| p.parent().map(Path::to_path_buf)));
        // Directories are created on demand, so each one's own entry in its
        // parent must be durable too, up to the store root.
        let below_root: Vec<PathBuf> = dirs.iter().filter(|d| **d != self.root).cloned().collect();
        for d in below_root {
            dirs.extend(d.ancestors().skip(1).take_while(|a| a.starts_with(&self.root)).map(Path::to_path_buf));
        }
        let mut dirs: Vec<PathBuf> = dirs.into_iter().collect();
        dirs.sort();
        (paths, dirs)
    }
}

impl Backend for LocalBackend {
    fn put(&self, key: &str, bytes: &[u8]) -> Result<bool> {
        let path = self.path(key);
        if path.exists() {
            self.note_reused(&path);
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
        let path = self.path(key);
        let found = path.exists();
        if found {
            self.note_reused(&path);
        }
        Ok(found)
    }

    fn list(&self, prefix: &str) -> Result<Vec<Listed>> {
        let base = self.path(prefix);
        if !base.exists() {
            return Ok(vec![]);
        }
        // Listing is how packs are found at open; their index is then trusted.
        self.reused_dirs.lock().unwrap().insert(base.clone());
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
        let (paths, dirs) = self.take_sync_plan();
        for p in &paths {
            // A file deleted since (by GC) needs no sync.
            if let Ok(f) = fs::File::open(p) {
                f.sync_all().with_context(|| format!("syncing {}", p.display()))?;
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
    parse_pack_entries(index)
}

/// The entries of a pack index whose checksum has been checked. Never panics
/// (proved for small indexes in `kani_proofs.rs`).
pub(crate) fn parse_pack_entries(index: &[u8]) -> Result<Vec<(ObjectId, u64, u32)>> {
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
    /// Present in an encrypted repository.
    keys: Option<Arc<RepoKeys>>,
}

impl ObjectStore {
    pub fn new(backend: Box<dyn Backend>) -> Result<Self> {
        let mut s = Self {
            backend,
            index: RwLock::new(HashMap::new()),
            packs: RwLock::new(HashMap::new()),
            pending: Mutex::new(PackBuilder::new()),
            load_errors: Vec::new(),
            keys: None,
        };
        s.load_packs()?;
        Ok(s)
    }

    pub fn local(path: &Path) -> Result<Self> {
        Self::new(Box::new(LocalBackend::new(path)?))
    }

    /// Make this the store of an encrypted repository: keyed IDs, sealed
    /// frames, encrypted outboards. Every object must then be encrypted.
    pub fn with_keys(mut self, keys: Arc<RepoKeys>) -> Self {
        self.keys = Some(keys);
        self
    }

    /// The repository keys, if it is encrypted.
    pub fn keys(&self) -> Option<&Arc<RepoKeys>> {
        self.keys.as_ref()
    }

    fn id_key(&self) -> Option<&[u8; 32]> {
        self.keys.as_deref().map(RepoKeys::id_key)
    }

    fn sealer(&self, id: &ObjectId) -> Option<Sealer<'_>> {
        self.keys.as_deref().map(|k| k.sealer(id))
    }

    /// ID of a chunk with this plaintext, in this repository.
    pub fn chunk_id(&self, plain: &[u8]) -> ObjectId {
        ObjectId::for_chunk_keyed(self.id_key(), plain)
    }

    /// ID of a structured object with this encoding, in this repository.
    pub fn object_id(&self, kind: Kind, encoded: &[u8]) -> ObjectId {
        ObjectId::for_object_keyed(self.id_key(), kind, encoded)
    }

    /// Store outboard `ob` of chunk `id`, encrypted in an encrypted repository.
    fn put_outboard(&self, id: &ObjectId, mut ob: Vec<u8>) -> Result<bool> {
        if let Some(k) = &self.keys {
            k.crypt_outboard(id, 0, &mut ob);
        }
        self.backend.put(&outboard_key(id), &ob)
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
        let (id, outboard) = self.chunk_id_and_outboard(plain, frame_size);
        if self.has(&id)? {
            return Ok(PutChunk { id, new: false, stored_len: 0 });
        }
        let enc = frame::encode_chunk_sealed(plain, stages, frame_size, self.sealer(&id).as_ref())?;
        if let Some(ob) = outboard {
            // Before the chunk, so a stored multi-frame chunk always has one.
            self.put_outboard(&id, ob)?;
        }
        let new = self.put_encoded(id, &enc, false)?;
        Ok(PutChunk { id, new, stored_len: if new { enc.len() as u64 } else { 0 } })
    }

    /// Read and fully verify a chunk (and, for a delta chunk, every base in its chain).
    pub fn get_chunk(&self, id: &ObjectId) -> Result<Vec<u8>> {
        self.get_chunk_within(id, MAX_DELTA_DEPTH)
    }

    /// Read a byte range of a chunk, fetching and decoding only the frames
    /// needed. **Not verified**; use [`Self::get_chunk_range_verified`].
    pub fn get_chunk_range(&self, id: &ObjectId, start: u64, len: u64) -> Result<Vec<u8>> {
        let at = self.locate(id);
        let h = self.read_header(&at, id)?;
        if h.delta_base().is_some() {
            // Delta frames need the base's bytes: decode through the chain.
            return self.delta_chunk_range(id, start, len);
        }
        let end = range_end(&h, start, len)?;
        let (base, buf) = self.decode_frames(&at, id, &h, start, end)?;
        Ok(trim(buf, base, start, end))
    }

    /// Store a structured object (manifest, tree, commit) zstd-compressed.
    pub fn put_object(&self, kind: Kind, encoded: &[u8]) -> Result<ObjectId> {
        let id = self.object_id(kind, encoded);
        if !self.has(&id)? {
            let enc = frame::encode_chunk_sealed(encoded, &[Stage::Zstd(3)], None, self.sealer(&id).as_ref())?;
            self.put_encoded(id, &enc, false)?;
        }
        Ok(id)
    }

    /// Read and verify a structured object.
    pub fn get_object(&self, id: &ObjectId) -> Result<Vec<u8>> {
        let raw = self.get_raw(id)?;
        let bytes = frame::decode_chunk_sealed(&raw, self.sealer(id).as_ref()).with_context(|| format!("decoding {id}"))?;
        if self.object_id(id.kind(), &bytes) != *id {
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

    /// Whether pack `key` holds an object of `live` that the index locates
    /// nowhere else. GC checks this before deleting a pack it compacted.
    pub fn pack_holds_only_copy(&self, key: &str, live: &HashSet<ObjectId>) -> bool {
        let Some(info) = self.packs.read().unwrap().get(key).cloned() else { return false };
        let index = self.index.read().unwrap();
        info.entries.iter().any(|(id, _, _)| live.contains(id) && index.get(id).is_none_or(|loc| loc.pack == key))
    }

    pub fn delete_loose(&self, id: &ObjectId) -> Result<()> {
        self.backend.delete(&object_key(id))
    }

    // ----- sync support (sync.rs) -----

    /// The pack holding `id`, from the pack indexes read at open (not the
    /// pending pack). None means "loose or absent".
    pub fn pack_location(&self, id: &ObjectId) -> Option<PackLoc> {
        self.index.read().unwrap().get(id).cloned()
    }

    /// Verify a stored frame against `id` without storing it (INT-1, SYNC-3).
    /// A delta chunk's base must be readable from this store. Returns the
    /// decoded bytes: a chunk's plaintext, or a structured object's encoding.
    pub fn verify_raw(&self, id: &ObjectId, raw: &[u8]) -> Result<Vec<u8>> {
        // Same decoding as local reads: sealed frames and keyed IDs in an
        // encrypted repository (ENC-1/ENC-4), plain ones otherwise.
        let seal = self.sealer(id);
        let seal = seal.as_ref();
        if id.kind() != Kind::Chunk {
            let bytes = frame::decode_chunk_sealed(raw, seal).with_context(|| format!("decoding {id}"))?;
            if self.object_id(id.kind(), &bytes) != *id {
                bail!("integrity error: object {id} does not match its hash");
            }
            return Ok(bytes);
        }
        let plain = match frame::parse_header_sealed(raw, seal).with_context(|| format!("decoding {id}"))?.delta_base() {
            None => frame::decode_chunk_sealed(raw, seal),
            Some(base) => {
                let base_plain = self.get_chunk_within(&base, MAX_DELTA_DEPTH - 1).with_context(|| format!("reading delta base of {id}"))?;
                frame::decode_delta_chunk_sealed(raw, &base_plain, seal)
            }
        }
        .with_context(|| format!("decoding {id}"))?;
        if self.chunk_id(&plain) != *id {
            bail!("integrity error: chunk {id} does not match its hash");
        }
        Ok(plain)
    }

    /// Store a frame received from another store (fetch), after verifying it
    /// with [`Self::verify_raw`]. An outboard, if given, is in its stored form
    /// (keystream-encrypted in an encrypted repository); it must match the
    /// outboard rebuilt from the plaintext, and is stored first, as
    /// `put_chunk` does. Not durable until [`Self::sync`].
    pub fn put_raw_verified(&self, id: &ObjectId, raw: &[u8], outboard: Option<&[u8]>) -> Result<bool> {
        let plain = self.verify_raw(id, raw)?;
        if let Some(ob) = outboard {
            if id.kind() != Kind::Chunk {
                bail!("outboard given for non-chunk {id}");
            }
            let mut received = ob.to_vec();
            if let Some(k) = &self.keys {
                k.crypt_outboard(id, 0, &mut received);
            }
            if outboard::build_keyed(self.id_key(), &plain).1 != received {
                bail!("integrity error: outboard of {id} is inconsistent with the chunk");
            }
            self.backend.put(&outboard_key(id), ob)?;
        }
        self.put_encoded(*id, raw, false)
    }
}

/// Builds a pack (§4) from already-encoded frames, for writers that upload
/// packs themselves (push). Same format and index order as the store's own packs.
pub struct PackWriter(PackBuilder);

impl Default for PackWriter {
    fn default() -> Self {
        Self(PackBuilder::new())
    }
}

impl PackWriter {
    /// Add a stored frame. Duplicates are ignored.
    pub fn add(&mut self, id: ObjectId, raw: &[u8]) {
        let p = &mut self.0;
        if p.ids.contains_key(&id) {
            return;
        }
        let off = p.buf.len() as u64;
        p.buf.extend_from_slice(raw);
        p.entries.push((id, off, raw.len() as u32));
        p.ids.insert(id, (off, raw.len() as u32));
    }

    pub fn len(&self) -> usize {
        self.0.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.entries.is_empty()
    }

    pub fn ids(&self) -> Vec<ObjectId> {
        self.0.entries.iter().map(|e| e.0).collect()
    }

    /// The pack's key (`packs/<hash>.pack`) and bytes.
    pub fn finish(self) -> (String, Vec<u8>) {
        let (bytes, _) = self.0.finish();
        (format!("packs/{}.pack", blake3::hash(&bytes).to_hex()), bytes)
    }
}

// ----- delta chunks (ARCHITECTURE.md §5.4, specs/formats.md §3) -----
//
// A delta chunk's frames are XORed with a base chunk's plaintext before
// compression. Reading one means reading (and verifying) its base first, so
// decoding lives here rather than in `frame`. Chains are capped at
// MAX_DELTA_DEPTH hops: writers never exceed it and readers refuse deeper
// chains, which bounds read amplification (and rules out cycles).

/// Most delta hops from a chunk to a chunk stored without delta.
pub const MAX_DELTA_DEPTH: usize = 4;

/// A delta must be at least this much smaller (percent) than the same chunk
/// encoded without delta, or the chunk is stored without one: a delta costs a
/// base read on every access and keeps the base alive.
pub const MIN_DELTA_SAVING_PERCENT: usize = 10;

/// Chunks shorter than this are never stored as deltas. This is what keeps
/// GC cheap *and* correct: GC must find the base of every live delta chunk,
/// and a delta chunk can be shared by any manifest that contains the same
/// bytes, whatever its profile (a renamed copy of a small `.pt` file, say).
/// So GC and verify peek at the header of every live chunk of at least this
/// size: at most one small ranged read per MiB of live data, and none for the
/// small files that make up most of a document folder.
pub const MIN_DELTA_CHUNK: u64 = 1024 * 1024;

impl ObjectStore {
    /// Read and verify a chunk, following at most `hops` delta bases.
    fn get_chunk_within(&self, id: &ObjectId, hops: usize) -> Result<Vec<u8>> {
        let raw = self.get_raw(id)?;
        let seal = self.sealer(id);
        let seal = seal.as_ref();
        let plain = match frame::parse_header_sealed(&raw, seal).with_context(|| format!("decoding {id}"))?.delta_base() {
            None => frame::decode_chunk_sealed(&raw, seal),
            Some(_) if hops == 0 => bail!("delta chain longer than {MAX_DELTA_DEPTH}"),
            Some(base) => {
                let base_plain = self.get_chunk_within(&base, hops - 1)?;
                frame::decode_delta_chunk_sealed(&raw, &base_plain, seal)
            }
        }
        .with_context(|| format!("decoding {id}"))?;
        if self.chunk_id(&plain) != *id {
            bail!("integrity error: chunk {id} does not match its hash");
        }
        Ok(plain)
    }

    /// Range read of a delta chunk. v1 decodes (and verifies) the whole chunk:
    /// per-frame decoding would need the matching range of every base in the
    /// chain, which is left for when range reads are verified (Bao).
    fn delta_chunk_range(&self, id: &ObjectId, start: u64, len: u64) -> Result<Vec<u8>> {
        let plain = self.get_chunk(id)?;
        let end = start.checked_add(len).filter(|&e| e <= plain.len() as u64).ok_or_else(|| anyhow!("range out of bounds"))?;
        Ok(plain[start as usize..end as usize].to_vec())
    }

    /// The first [`frame::HEADER_PEEK_LEN`] bytes of a stored object (fewer if
    /// it is shorter), with one small ranged read.
    fn raw_prefix(&self, id: &ObjectId) -> Result<Vec<u8>> {
        let n = frame::HEADER_PEEK_LEN;
        {
            let p = self.pending.lock().unwrap();
            if let Some(&(off, len)) = p.ids.get(id) {
                let off = off as usize;
                return Ok(p.buf[off..off + (len as usize).min(n)].to_vec());
            }
        }
        let loc = self.index.read().unwrap().get(id).cloned();
        match loc {
            Some(l) => self.backend.get_range(&l.pack, l.offset, (l.len as u64).min(n as u64)),
            // Loose objects are at least LOOSE_THRESHOLD bytes, so n bytes always exist.
            None => self.backend.get_range(&object_key(id), 0, n as u64).with_context(|| format!("object {id} not found")),
        }
    }

    /// A chunk's plaintext length and, for a delta chunk, its base, read from
    /// the header alone: no decoding and no hash check. GC, verify and the
    /// writer's depth check use this.
    pub fn peek_chunk(&self, id: &ObjectId) -> Result<(u64, Option<ObjectId>)> {
        let seal = self.sealer(id);
        let (raw_len, stages) = match frame::peek_header_sealed(&self.raw_prefix(id)?, seal.as_ref()) {
            Ok(h) => h,
            // A pipeline longer than the peek: parse the full header instead.
            Err(_) => {
                let h = frame::parse_header_sealed(&self.get_raw(id)?, seal.as_ref()).with_context(|| format!("decoding {id}"))?;
                (h.raw_len, h.stages)
            }
        };
        Ok((raw_len, frame::delta_base_of(&stages)))
    }

    /// Number of delta hops from `id` to a chunk stored without delta.
    /// Stops counting past [`MAX_DELTA_DEPTH`].
    pub fn delta_depth(&self, id: &ObjectId) -> Result<usize> {
        let (mut cur, mut depth) = (*id, 0);
        while depth <= MAX_DELTA_DEPTH {
            match self.peek_chunk(&cur)?.1 {
                Some(b) => (cur, depth) = (b, depth + 1),
                None => break,
            }
        }
        Ok(depth)
    }

    /// Store a chunk, as a delta against chunk `base` if that is allowed and
    /// pays off: the chunk must be at least [`MIN_DELTA_CHUNK`], the base's
    /// chain must leave room under [`MAX_DELTA_DEPTH`], and the delta must
    /// save [`MIN_DELTA_SAVING_PERCENT`] over the plain encoding. Both
    /// encodings are tried, in parallel, on the whole chunk: a first-frame
    /// trial would be cheaper but misjudges chunks that straddle a changed
    /// and an unchanged tensor. Returns whether a delta was stored.
    pub fn put_chunk_delta(
        &self,
        plain: &[u8],
        stages: &[Stage],
        frame_size: Option<u32>,
        base: &ObjectId,
    ) -> Result<(PutChunk, bool)> {
        let (id, outboard) = self.chunk_id_and_outboard(plain, frame_size);
        if (plain.len() as u64) < MIN_DELTA_CHUNK || self.has(&id)? || self.delta_depth(base)? >= MAX_DELTA_DEPTH {
            return Ok((self.put_chunk(plain, stages, frame_size)?, false));
        }
        let base_plain = match self.get_chunk(base) {
            Ok(b) => b,
            // A damaged base must not block snapshots: store this chunk whole.
            Err(_) => return Ok((self.put_chunk(plain, stages, frame_size)?, false)),
        };
        // Base lookup and the XOR use plaintext and keyed IDs; sealing is the
        // encoders' last step, so delta and encryption compose.
        let seal = self.sealer(&id);
        let seal = seal.as_ref();
        let (full, delta) = rayon::join(
            || frame::encode_chunk_sealed(plain, stages, frame_size, seal),
            || frame::encode_delta_chunk_sealed(plain, base, &base_plain, stages, frame_size, seal),
        );
        let (full, delta) = (full?, delta?);
        // If the delta pipeline didn't compress, the encoder dropped it and
        // `delta` is raw, which can never pass this test.
        let use_delta = delta.len() * 100 <= full.len() * (100 - MIN_DELTA_SAVING_PERCENT);
        let enc = if use_delta { delta } else { full };
        if let Some(ob) = outboard {
            // The outboard depends only on the plaintext, so delta chunks get one
            // too (it verifies whole-chunk reads; ranges decode the chain anyway).
            self.put_outboard(&id, ob)?;
        }
        let new = self.put_encoded(id, &enc, false)?;
        Ok((PutChunk { id, new, stored_len: if new { enc.len() as u64 } else { 0 } }, use_delta && new))
    }
}

// ===== Verified range reads: Bao outboards (ARCHITECTURE.md §3.1) =====
//
// A multi-frame chunk (large profile, more than one 256 KiB frame) gets an
// outboard (see `outboard.rs`), stored as its own immutable blob at
// `<loose key of the chunk>.obao`, e.g. `ab/<62 hex>.c.obao`, wherever the
// chunk itself lives (loose, or packed if it compressed below 1 MiB). That key
// never parses as an object key (`parse_object_key` requires a one-letter kind
// suffix), so object listings and GC can't mistake one for the other.
//
// The frame header's `has_outboard` flag (bit1) is deliberately *not* set: the
// presence of the outboard blob is the only signal. Frames are immutable and
// chunks written before outboards existed can never get the flag, so readers
// would have to probe for the blob anyway; a flag that can disagree with the
// store adds a failure mode without removing a code path. A missing outboard
// only costs speed: reads fall back to verifying the whole chunk.

/// Bytes fetched first when reading part of a chunk. Covers the header and
/// frame table of any chunk up to ~80 MiB at 256 KiB frames; larger headers
/// are re-read at their exact size.
const HEADER_PROBE: usize = 4096;
/// Outboard nodes at most this many nodes apart (4 KiB) are fetched in one read.
const NODE_GAP: usize = 64;

pub fn outboard_key(id: &ObjectId) -> String {
    format!("{}.obao", object_key(id))
}

pub fn parse_outboard_key(key: &str) -> Option<ObjectId> {
    parse_object_key(key.strip_suffix(".obao")?).filter(|id| id.kind() == Kind::Chunk)
}

/// Only chunks with more than one frame get an outboard: for a single frame a
/// range read decodes the whole chunk anyway, so a full hash costs the same.
fn wants_outboard(len: usize, frame_size: Option<u32>) -> bool {
    frame_size.is_some_and(|fs| len > fs as usize)
}

impl ObjectStore {
    /// A chunk's ID, plus its (plaintext) outboard if it gets one. Building
    /// the outboard computes the BLAKE3 root anyway (keyed in an encrypted
    /// repository; tested against `blake3::hash` / `keyed_hash`), so those
    /// chunks are hashed once, not twice.
    fn chunk_id_and_outboard(&self, plain: &[u8], frame_size: Option<u32>) -> (ObjectId, Option<Vec<u8>>) {
        if wants_outboard(plain.len(), frame_size) {
            let (root, ob) = outboard::build_keyed(self.id_key(), plain);
            (ObjectId::new(Kind::Chunk, root), Some(ob))
        } else {
            (self.chunk_id(plain), None)
        }
    }
}

/// Cut decoded frames (starting at plaintext offset `base`) down to
/// `[start, end)` in place, without another allocation.
fn trim(mut buf: Vec<u8>, base: u64, start: u64, end: u64) -> Vec<u8> {
    buf.truncate((end - base) as usize);
    buf.drain(..(start - base) as usize);
    buf
}

fn range_end(h: &ChunkHeader, start: u64, len: u64) -> Result<u64> {
    start.checked_add(len).filter(|&e| e <= h.raw_len).ok_or_else(|| anyhow!("range out of bounds"))
}

/// Where an object's stored bytes are.
enum Location {
    /// In the pack being built (the stored frame, copied out).
    Pending(Vec<u8>),
    Packed(PackLoc),
    Loose,
}

/// What `verify` found about a chunk's outboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutboardCheck {
    /// Present and identical to the outboard rebuilt from the plaintext.
    Consistent,
    /// Multi-frame chunk without an outboard (e.g. written before outboards
    /// existed). Range reads still verify, but read the whole chunk.
    Missing,
    /// Single-frame chunk: none needed.
    NotNeeded,
}

impl ObjectStore {
    fn locate(&self, id: &ObjectId) -> Location {
        {
            let p = self.pending.lock().unwrap();
            if let Some(&(off, len)) = p.ids.get(id) {
                return Location::Pending(p.buf[off as usize..off as usize + len as usize].to_vec());
            }
        }
        match self.index.read().unwrap().get(id) {
            Some(l) => Location::Packed(l.clone()),
            None => Location::Loose,
        }
    }

    /// `len` bytes at `start` of an object's stored frame.
    fn read_stored(&self, at: &Location, id: &ObjectId, start: u64, len: u64) -> Result<Vec<u8>> {
        let end = start.checked_add(len).ok_or_else(|| anyhow!("bad range"))?;
        match at {
            Location::Pending(b) => {
                b.get(start as usize..end as usize).map(<[u8]>::to_vec).ok_or_else(|| anyhow!("truncated chunk {id}"))
            }
            Location::Packed(l) if end <= l.len as u64 => self.backend.get_range(&l.pack, l.offset + start, len),
            Location::Packed(_) => bail!("truncated chunk {id}"),
            Location::Loose => self.backend.get_range(&object_key(id), start, len),
        }
    }

    /// Fetch and parse only the header and frame table of a stored chunk.
    fn read_header(&self, at: &Location, id: &ObjectId) -> Result<ChunkHeader> {
        let size = match at {
            Location::Pending(b) => b.len(),
            Location::Packed(l) => l.len as usize,
            // Loose objects are at least LOOSE_THRESHOLD bytes (see `put_encoded`).
            Location::Loose => LOOSE_THRESHOLD,
        };
        let mut head = self.read_stored(at, id, 0, HEADER_PROBE.min(size) as u64)?;
        let need = frame::header_len(&head).with_context(|| format!("decoding {id}"))?;
        if need > head.len() {
            head = self.read_stored(at, id, 0, need as u64)?;
        }
        let h = frame::parse_header_sealed(&head, self.sealer(id).as_ref()).with_context(|| format!("decoding {id}"))?;
        if h.frame_size == 0 && h.raw_len > 0 {
            bail!("decoding {id}: frame size 0");
        }
        Ok(h)
    }

    /// Fetch and decode the frames covering plaintext `[start, end)`. Returns
    /// the plaintext offset of the first decoded byte, and the decoded bytes.
    fn decode_frames(&self, at: &Location, id: &ObjectId, h: &ChunkHeader, start: u64, end: u64) -> Result<(u64, Vec<u8>)> {
        if start >= end {
            return Ok((start, vec![]));
        }
        let fs = h.frame_size as u64;
        let (first, last) = ((start / fs) as usize, ((end - 1) / fs) as usize);
        let frames = &h.frames[first..=last];
        let lo = frames.iter().map(|f| f.0).min().unwrap();
        let hi = frames.iter().map(|f| f.0 + f.1 as u64).max().unwrap();
        let stored = self.read_stored(at, id, h.data_offset as u64 + lo, hi - lo)?;
        let mut out = Vec::with_capacity(((last - first + 1) as u64 * fs) as usize);
        let seal = self.sealer(id);
        for (i, &(off, len)) in (first..).zip(frames) {
            let bytes = &stored[(off - lo) as usize..(off - lo) as usize + len as usize];
            out.extend(h.decode_frame_bytes_sealed(i, bytes, seal.as_ref()).with_context(|| format!("decoding {id} frame {i}"))?);
        }
        Ok((first as u64 * fs, out))
    }

    /// The outboard nodes needed to verify the group-aligned range
    /// `[start, end)`, or None if the chunk has no outboard.
    fn read_outboard_nodes(&self, id: &ObjectId, raw_len: u64, start: u64, end: u64) -> Result<Option<BTreeMap<usize, [u8; NODE_LEN]>>> {
        let key = outboard_key(id);
        let need = outboard::needed_nodes(raw_len, start, end);
        let mut nodes = BTreeMap::new();
        let mut i = 0;
        while i < need.len() {
            let mut j = i;
            while j + 1 < need.len() && need[j + 1] - need[j] <= NODE_GAP {
                j += 1;
            }
            // The first read starts at 0 to include the header.
            let from = if i == 0 { 0 } else { outboard::node_offset(need[i]) };
            let to = outboard::node_offset(need[j]) + NODE_LEN as u64;
            let mut bytes = match self.backend.get_range(&key, from, to - from) {
                Ok(b) => b,
                Err(_) if i == 0 && !self.backend.exists(&key)? => return Ok(None),
                Err(e) => return Err(e.context(format!("reading outboard of {id}"))),
            };
            if let Some(k) = &self.keys {
                k.crypt_outboard(id, from, &mut bytes);
            }
            if i == 0 && outboard::parse_header(&bytes).with_context(|| format!("outboard of {id}"))? != raw_len {
                bail!("integrity error: outboard of {id} is for a different length");
            }
            for &n in &need[i..=j] {
                let at = (outboard::node_offset(n) - from) as usize;
                nodes.insert(n, bytes[at..at + NODE_LEN].try_into()?);
            }
            i = j + 1;
        }
        Ok(Some(nodes))
    }

    /// Read a byte range of a chunk and verify it against the chunk ID.
    ///
    /// With an outboard, fetches only the frames covering the range (rounded
    /// out to 16 KiB groups) plus the outboard nodes on the path to the root.
    /// Without one, reads and verifies the whole chunk.
    pub fn get_chunk_range_verified(&self, id: &ObjectId, start: u64, len: u64) -> Result<Vec<u8>> {
        let at = self.locate(id);
        let h = self.read_header(&at, id)?;
        let end = range_end(&h, start, len)?;
        if len == 0 {
            return Ok(vec![]);
        }
        if h.delta_base().is_some() {
            // `get_chunk` decodes through the chain and verifies every hash.
            return Ok(self.get_chunk(id)?[start as usize..end as usize].to_vec());
        }
        let (gs, ge) = outboard::group_range(h.raw_len, start, end);
        let Some(nodes) = self.read_outboard_nodes(id, h.raw_len, gs, ge)? else {
            return Ok(self.get_chunk(id)?[start as usize..end as usize].to_vec());
        };
        let (base, buf) = self.decode_frames(&at, id, &h, gs, ge)?;
        outboard::verify_range_keyed(self.id_key(), id.hash(), h.raw_len, &nodes, gs, &buf[(gs - base) as usize..(ge - base) as usize])
            .with_context(|| format!("verifying {id}"))?;
        Ok(trim(buf, base, start, end))
    }

    /// Fully verify a chunk, and its outboard if it has one (rebuilt from the
    /// plaintext and compared byte for byte, so the root matches the ID and
    /// every node is right). Returns the plaintext length.
    pub fn verify_chunk(&self, id: &ObjectId) -> Result<(u64, OutboardCheck)> {
        let raw = self.get_raw(id)?;
        let seal = self.sealer(id);
        let header = frame::parse_header_sealed(&raw, seal.as_ref()).with_context(|| format!("decoding {id}"))?;
        let frames = header.frames.len();
        let plain = if header.delta_base().is_some() {
            // Decodes and hash-checks the whole chain.
            self.get_chunk(id)?
        } else {
            frame::decode_chunk_sealed(&raw, seal.as_ref()).with_context(|| format!("decoding {id}"))?
        };
        let key = outboard_key(id);
        let check = if self.backend.exists(&key)? {
            // One hashing pass checks both: the rebuilt root is the chunk hash.
            let (root, ob) = outboard::build_keyed(self.id_key(), &plain);
            if root != *id.hash() {
                bail!("integrity error: chunk {id} does not match its hash");
            }
            let mut stored = self.backend.get(&key)?;
            if let Some(k) = &self.keys {
                k.crypt_outboard(id, 0, &mut stored);
            }
            if stored != ob {
                bail!("integrity error: outboard of {id} is inconsistent with the chunk");
            }
            OutboardCheck::Consistent
        } else {
            if self.chunk_id(&plain) != *id {
                bail!("integrity error: chunk {id} does not match its hash");
            }
            if frames > 1 { OutboardCheck::Missing } else { OutboardCheck::NotNeeded }
        };
        Ok((plain.len() as u64, check))
    }

    /// Stored outboards, keyed by the chunk they belong to.
    pub fn outboards(&self) -> Result<Vec<(ObjectId, Listed)>> {
        Ok(self.backend.list("")?.into_iter().filter_map(|l| parse_outboard_key(&l.key).map(|id| (id, l))).collect())
    }

    pub fn delete_outboard(&self, chunk: &ObjectId) -> Result<()> {
        self.backend.delete(&outboard_key(chunk))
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
    fn readers_refuse_chains_deeper_than_the_cap() {
        let dir = tempfile::tempdir().unwrap();
        let s = ObjectStore::local(dir.path()).unwrap();
        let stages = [Stage::ByteGroup(2), Stage::Zstd(3)];
        // Writers never build this: chunk k is a delta against chunk k-1, for
        // k up to MAX_DELTA_DEPTH + 1.
        let mut plain = vec![0u8; 2 * LOOSE_THRESHOLD];
        blake3::Hasher::new().update(b"chain").finalize_xof().fill(&mut plain);
        let mut ids = vec![s.put_chunk(&plain, &stages, Some(frame::LARGE_FRAME_SIZE)).unwrap().id];
        let mut plains = vec![plain.clone()];
        for k in 1..=MAX_DELTA_DEPTH + 1 {
            plain[k * 1000] ^= 0xff;
            let id = ObjectId::for_chunk(&plain);
            let base = ids.last().unwrap();
            let enc = frame::encode_delta_chunk(&plain, base, plains.last().unwrap(), &stages, Some(frame::LARGE_FRAME_SIZE))
                .unwrap();
            assert!(s.put_encoded(id, &enc, false).unwrap());
            ids.push(id);
            plains.push(plain.clone());
        }
        assert_eq!(s.delta_depth(&ids[MAX_DELTA_DEPTH]).unwrap(), MAX_DELTA_DEPTH);
        assert_eq!(s.get_chunk(&ids[MAX_DELTA_DEPTH]).unwrap(), plains[MAX_DELTA_DEPTH]);
        assert_eq!(s.get_chunk_range(&ids[2], 1990, 20).unwrap(), &plains[2][1990..2010]);
        let deep = format!("{:#}", s.get_chunk(&ids[MAX_DELTA_DEPTH + 1]).unwrap_err());
        assert!(deep.contains("delta chain longer"), "{deep}");
        // The writer won't extend a full chain.
        plain[1] ^= 1;
        let (_, delta) = s.put_chunk_delta(&plain, &stages, Some(frame::LARGE_FRAME_SIZE), &ids[MAX_DELTA_DEPTH]).unwrap();
        assert!(!delta);

        // A damaged base fails every chunk built on it.
        s.sync().unwrap();
        let p = dir.path().join(object_key(&ids[0]));
        let mut raw = fs::read(&p).unwrap();
        let n = raw.len();
        raw[n - 1] ^= 1;
        fs::write(&p, raw).unwrap();
        assert!(s.get_chunk(&ids[1]).is_err());
    }

    /// Found by the snapshot model (formal/tla/Snapshot.tla, flags OrigReuse
    /// and OrigNoRootSync). An object that an earlier process renamed into
    /// place but never synced (it was killed first) is visible, so `has()`
    /// and `put` dedup against it; unless this process's sync fsyncs its
    /// directory, a ref can move onto a commit whose objects a later power
    /// loss removes. Likewise, a directory created on demand needs its own
    /// entry in the store root synced.
    #[test]
    fn sync_covers_reused_objects_and_new_directories() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        {
            // Earlier process: writes, then dies before syncing.
            let a = LocalBackend::new(&root).unwrap();
            assert!(a.put("ab/obj.c", b"x").unwrap());
            assert!(a.put("packs/p.pack", b"y").unwrap());
        }
        let b = LocalBackend::new(&root).unwrap();
        assert!(b.exists("ab/obj.c").unwrap());
        assert_eq!(b.list("packs").unwrap().len(), 1);
        assert!(!b.put("ab/obj.c", b"x").unwrap());
        let (_, dirs) = b.take_sync_plan();
        for d in [root.join("ab"), root.join("packs"), root.clone()] {
            assert!(dirs.contains(&d), "sync would not fsync {} (plan: {dirs:?})", d.display());
        }
        // A fresh write into a new directory also syncs the store root.
        assert!(b.put("cd/new.c", b"z").unwrap());
        let (files, dirs) = b.take_sync_plan();
        assert_eq!(files, vec![root.join("cd/new.c")]);
        assert_eq!(dirs, vec![root.clone(), root.join("cd")]);
    }

    #[test]
    fn key_roundtrip() {
        let id = ObjectId::for_object(Kind::Tree, b"abc");
        assert_eq!(parse_object_key(&object_key(&id)), Some(id));
        assert_eq!(parse_object_key("packs/abc.pack"), None);
    }
}
