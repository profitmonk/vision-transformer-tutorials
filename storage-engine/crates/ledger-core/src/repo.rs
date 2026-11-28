//! Repository: snapshot a folder into the object store and read it back.

use crate::crypto::RepoKeys;
use crate::keys::{self, KdfParams, RecoveryKey, Unlock};
use crate::chunker::{pipeline_for, profile_for, tensor_chunks, tensor_origin, Profile, ORIGIN_PEEK_LEN};
use crate::delta::{self, DeltaBase};
use crate::id::{Kind, ObjectId};
use crate::meta::{now, Meta, ScanEntry};
use crate::objects::{
    Author, ChunkRef, Commit, EntryKind, Manifest, Tree, TreeEntry, MANIFEST_FANOUT,
};
use crate::location::{self, Binding, Registry};
use crate::platform::{self, PlaceholderRecord, PlatformPolicy};
use crate::store::{ObjectStore, PutChunk};
use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufReader, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const LEDGER_DIR: &str = ".ledger";

thread_local! {
    /// Set only for the duration of [`Repo::open_read_only`].
    static OPEN_READ_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Per-folder exclusion rules, in `.gitignore` syntax (root file only).
pub const IGNORE_FILE: &str = ".ledgerignore";

/// Paths excluded by `.ledgerignore`: never snapshotted, and never written or
/// deleted by restore or undo. Ignored means "not managed by ledger", so a
/// restore can't overwrite a build directory or a file that became ignored
/// after the snapshot was taken.
pub struct IgnoreRules(Option<ignore::gitignore::Gitignore>);

impl IgnoreRules {
    pub fn load(root: &Path) -> Result<Self> {
        let file = root.join(IGNORE_FILE);
        if !file.is_file() {
            return Ok(Self(None));
        }
        let mut b = ignore::gitignore::GitignoreBuilder::new(root);
        if let Some(e) = b.add(&file) {
            bail!("{IGNORE_FILE}: {e}");
        }
        Ok(Self(Some(b.build().with_context(|| format!("parsing {IGNORE_FILE}"))?)))
    }

    /// `rel` is relative to the repository root. The rules file itself is
    /// never ignored, so restoring old rules always works.
    pub fn is_ignored(&self, rel: &Path, is_dir: bool) -> bool {
        match &self.0 {
            Some(g) if !rel.as_os_str().is_empty() && rel != Path::new(IGNORE_FILE) => {
                g.matched_path_or_any_parents(rel, is_dir).is_ignore()
            }
            _ => false,
        }
    }
}

/// Marks an error from writing to the object store (disk full, I/O error),
/// as opposed to an error reading a source file. A source file that can't be
/// read is skipped and keeps its previous version; a store that can't be
/// written must abort the snapshot, or new and changed files would silently
/// be recorded as unchanged.
#[derive(Debug)]
pub struct StoreWriteError;

impl std::fmt::Display for StoreWriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("writing to the ledger object store failed")
    }
}

fn store_err(e: anyhow::Error) -> anyhow::Error {
    e.context(StoreWriteError)
}
pub const MAIN_REF: &str = "main";
/// `.ledger/FORMAT` of an encrypted repository (specs/formats.md §10).
pub const FORMAT_ENCRYPTED: &str = "1+enc";

/// Setting holding the shallow commits (space-separated), see [`Repo::shallow`].
pub const SHALLOW_SETTING: &str = "shallow";
/// Where [`Repo::init_with`] puts the store (PLAT-1).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum StorePlacement {
    /// In the folder, unless a cloud sync engine manages it (then external).
    #[default]
    Auto,
    /// `<folder>/.ledger`, even in a synced folder (explicit override).
    Inside,
    /// Outside the folder: this directory, or `<data dir>/stores/<repo-id>`.
    External(Option<PathBuf>),
}

#[derive(Clone, Debug, Default)]
pub struct InitOptions {
    pub placement: StorePlacement,
    /// Per-machine data directory (registry); `None` = [`platform::data_dir`].
    pub data_dir: Option<PathBuf>,
    /// Use this sync classification instead of detecting it (tests).
    pub sync: Option<Option<platform::SyncInfo>>,
    /// Create an encrypted repository (REQUIREMENTS.md §12).
    pub encryption: Option<EncryptOptions>,
    /// Join an existing encrypted repository: its wrapped key file (from a
    /// remote, `remote_keys`). Unlocked with [`Unlock::Auto`] (passphrase or
    /// recovery key), which also checks the secret before anything is used.
    pub join_keys: Option<Vec<u8>>,
}

/// How to encrypt a new repository.
#[derive(Clone)]
pub struct EncryptOptions {
    pub passphrase: String,
    pub kdf: KdfParams,
}

impl std::fmt::Debug for EncryptOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncryptOptions").field("passphrase", &"<redacted>").field("kdf", &self.kdf).finish()
    }
}

/// A secret to show the user once (e.g. the recovery key); never printed by `Debug`.
#[derive(Clone)]
pub struct Secret(pub zeroize::Zeroizing<String>);

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<secret>")
    }
}

/// Undo the first steps of creating a store (the directory was checked to be
/// new or empty): remove only what `init` itself wrote.
fn discard_new_store(dir: &Path) {
    for f in [keys::KEYS_FILE, "FORMAT", location::STORE_MACHINE_FILE] {
        let _ = fs::remove_file(dir.join(f));
    }
    let _ = fs::remove_dir(dir.join("objects"));
}

/// Write a file readable only by its owner, durably (a key file).
fn write_private(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write as _;
    let mut f = fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}

/// Write a new store's `FORMAT` and, if encrypting, its key file: a new
/// key, or a joined repository's existing one. Returns how to unlock it and,
/// for a new key, the recovery key to show once.
fn write_format(
    dir: &Path,
    encryption: Option<&EncryptOptions>,
    join_keys: Option<&[u8]>,
) -> Result<(Unlock, Option<RecoveryKey>)> {
    if let Some(bytes) = join_keys {
        if encryption.is_some() {
            bail!("joining an encrypted repository uses its existing key; don't also ask for a new one");
        }
        let path = dir.join(keys::KEYS_FILE);
        write_private(&path, bytes)?;
        // Check the secret now, so a wrong passphrase fails before any use.
        keys::unlock(&path, &Unlock::Auto).context("unlocking the joined repository's key")?;
        fs::write(dir.join("FORMAT"), format!("{FORMAT_ENCRYPTED}\n"))?;
        return Ok((Unlock::Auto, None));
    }
    match encryption {
        None => {
            fs::write(dir.join("FORMAT"), "1\n")?;
            Ok((Unlock::Auto, None))
        }
        Some(e) => {
            let (file, _master, recovery) = keys::create(&e.passphrase, e.kdf)?;
            file.write(&dir.join(keys::KEYS_FILE))?;
            fs::write(dir.join("FORMAT"), format!("{FORMAT_ENCRYPTED}\n"))?;
            Ok((Unlock::passphrase(&e.passphrase), Some(recovery)))
        }
    }
}

#[derive(Clone, Debug)]
pub struct InitReport {
    /// The sync engine managing the folder, if any.
    pub sync: Option<platform::SyncInfo>,
    /// The store was put outside the folder.
    pub external: bool,
    pub warnings: Vec<String>,
    /// For an encrypted repository: the recovery key, to show once.
    pub recovery_key: Option<Secret>,
}

/// Files modified this recently are not trusted to the scan cache ("racy git"
/// problem): a write within the same timestamp tick could otherwise be missed.
const RACY_WINDOW_NS: i64 = 2_000_000_000;

pub struct Repo {
    root: PathBuf,
    /// The store directory: `<root>/.ledger`, or an external store (PLAT-1).
    store_dir: PathBuf,
    /// The registry entry, for an external store.
    binding: Option<Binding>,
    /// Cloud-placeholder and filesystem-name behaviour (§11).
    pub platform: PlatformPolicy,
    pub store: ObjectStore,
    pub meta: Meta,
    /// Exclusive lock on `.ledger/lock`, held for the life of this handle, so
    /// only one ledger process mutates the repository at a time.
    _lock: fs::File,
}

#[derive(Default, Debug, Clone)]
pub struct SnapshotStats {
    /// Paths skipped by `.ledgerignore` (a skipped directory counts once).
    pub ignored_by_rules: u64,
    /// Cloud placeholders seen (not read).
    pub placeholders: u64,
    pub files: u64,
    pub dirs: u64,
    pub symlinks: u64,
    pub bytes_total: u64,
    pub files_hashed: u64,
    pub bytes_hashed: u64,
    pub chunks_new: u64,
    pub chunks_reused: u64,
    /// New chunks stored as deltas against a base chunk (§5.4).
    pub chunks_delta: u64,
    pub stored_bytes_new: u64,
    pub elapsed: Duration,
}

#[derive(Clone, Debug)]
pub struct SnapshotOptions {
    pub message: String,
    pub author: Author,
    pub session: Option<u64>,
    /// Create a commit even if the tree is unchanged.
    pub allow_empty: bool,
    /// If false, only build the tree (used by `status` and safety probes).
    pub commit: bool,
    pub meta: Vec<(String, String)>,
}

impl SnapshotOptions {
    pub fn new(message: impl Into<String>, author: Author) -> Self {
        Self { message: message.into(), author, session: None, allow_empty: false, commit: true, meta: vec![] }
    }

    pub fn probe() -> Self {
        Self { commit: false, ..Self::new("probe", Author::system()) }
    }
}

#[derive(Debug)]
pub struct Snapshot {
    pub tree: ObjectId,
    /// None if nothing changed (and allow_empty was false) or commit was false.
    pub commit: Option<ObjectId>,
    pub stats: SnapshotStats,
    /// Paths that could not be read, with the reason. Their previous version
    /// (if any) is carried forward; they are never recorded as deleted.
    pub skipped: Vec<(PathBuf, String)>,
    /// FIFOs, sockets and devices: deliberately not recorded. Unlike
    /// `skipped`, these are not failures and don't make a restore unsafe.
    pub ignored: Vec<PathBuf>,
    /// Cloud placeholders (evicted iCloud/File Provider files, PLAT-2): never
    /// opened, never recorded as deleted. Paths are relative to the root.
    pub placeholders: Vec<(PathBuf, PlaceholderRecord)>,
}

fn now_ns() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as i64).unwrap_or(0)
}

/// Timestamps outside the i64-nanosecond range (before 1677, after 2262) are
/// clamped: v1 trees cannot represent them, and wrapping would be worse.
fn mtime_ns(md: &fs::Metadata) -> i64 {
    md.mtime().saturating_mul(1_000_000_000).saturating_add(md.mtime_nsec())
}

fn ctime_ns(md: &fs::Metadata) -> i64 {
    md.ctime().saturating_mul(1_000_000_000).saturating_add(md.ctime_nsec())
}

/// Open a path the walk saw as a regular file. It may have been replaced
/// since: never follow a symlink (it could point at /dev/zero or outside the
/// folder) and never block opening a FIFO.
fn open_regular(p: &Path) -> Result<fs::File> {
    let f = fs::OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(p)?;
    if !f.metadata()?.is_file() {
        bail!("no longer a regular file");
    }
    Ok(f)
}

fn mode_bits(md: &fs::Metadata) -> u32 {
    md.permissions().mode() & 0o7777
}

fn name_bytes(rel: &Path) -> Vec<u8> {
    rel.file_name().map(|n| n.as_bytes().to_vec()).unwrap_or_default()
}

fn parent_of(rel: &Path) -> PathBuf {
    rel.parent().map(Path::to_path_buf).unwrap_or_default()
}

fn same_stat(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    a.ino() == b.ino() && a.len() == b.len() && mtime_ns(a) == mtime_ns(b) && ctime_ns(a) == ctime_ns(b)
}

struct FileDone {
    entry: TreeEntry,
    cache: Option<ScanEntry>,
    hashed: bool,
    bytes_hashed: u64,
    chunks_new: u64,
    chunks_reused: u64,
    chunks_delta: u64,
    stored_new: u64,
}

/// Flatten a manifest (including child manifests) into its chunk refs.
/// Takes only the (thread-safe) store, so restores can write in parallel.
pub(crate) fn manifest_chunks(store: &ObjectStore, id: &ObjectId) -> Result<Vec<ChunkRef>> {
    let m = Manifest::decode(&store.get_object(id)?)?;
    let mut out = m.chunks;
    for c in m.children {
        out.extend(manifest_chunks(store, &ObjectId::new(Kind::Manifest, c.hash))?);
    }
    Ok(out)
}

/// Stream a file's content into `w`, verifying every chunk.
pub(crate) fn write_file_content(store: &ObjectStore, manifest: &ObjectId, w: &mut impl Write) -> Result<u64> {
    let mut n = 0;
    for c in manifest_chunks(store, manifest)? {
        let data = store.get_chunk(&ObjectId::new(Kind::Chunk, c.hash))?;
        if data.len() as u64 != c.len {
            bail!("chunk length mismatch in {manifest}");
        }
        w.write_all(&data)?;
        n += c.len;
    }
    Ok(n)
}

/// Store a list of chunk refs as a manifest, splitting huge files into a tree (§5.3).
pub(crate) fn write_manifest(store: &ObjectStore, size: u64, profile: &str, refs: Vec<ChunkRef>) -> Result<ObjectId> {
    let put = |m: Manifest| store.put_object(Kind::Manifest, &m.encode());
    if refs.len() <= MANIFEST_FANOUT {
        return put(Manifest { size, profile: profile.into(), chunks: refs, children: vec![] });
    }
    let mut level: Vec<ChunkRef> = refs
        .chunks(MANIFEST_FANOUT)
        .map(|g| {
            let len = g.iter().map(|r| r.len).sum();
            let id = put(Manifest { size: len, profile: profile.into(), chunks: g.to_vec(), children: vec![] })?;
            Ok(ChunkRef { hash: *id.hash(), len })
        })
        .collect::<Result<_>>()?;
    while level.len() > MANIFEST_FANOUT {
        level = level
            .chunks(MANIFEST_FANOUT)
            .map(|g| {
                let len = g.iter().map(|r| r.len).sum();
                let id = put(Manifest { size: len, profile: profile.into(), chunks: vec![], children: g.to_vec() })?;
                Ok(ChunkRef { hash: *id.hash(), len })
            })
            .collect::<Result<_>>()?;
    }
    put(Manifest { size, profile: profile.into(), chunks: vec![], children: level })
}

#[derive(Default)]
struct Chunked {
    refs: Vec<ChunkRef>,
    total: u64,
    new: u64,
    reused: u64,
    stored: u64,
    delta: u64,
}

impl Chunked {
    fn add(&mut self, put: PutChunk, len: u64, delta: bool) {
        if put.new {
            self.new += 1;
            self.stored += put.stored_len;
        } else {
            self.reused += 1;
        }
        self.delta += delta as u64;
        self.refs.push(ChunkRef { hash: *put.id.hash(), len });
        self.total += len;
    }
}

/// Chunk and store a file. Tensor-profile files are cut at fixed offsets
/// from their data origin and stored as deltas against `base` where it pays.
fn chunk_file(
    store: &ObjectStore,
    rel: &Path,
    mut file: fs::File,
    size: u64,
    base: Option<&DeltaBase>,
) -> Result<(ObjectId, Chunked)> {
    let profile = profile_for(rel, size);
    let stages = pipeline_for(rel);
    let mut out = Chunked::default();
    if profile == Profile::Tensor {
        let mut head = [0u8; ORIGIN_PEEK_LEN];
        let n = file.read_at(&mut head, 0)?;
        let origin = tensor_origin(rel, &head[..n], size);
        let mut buf = Vec::new();
        // `size` is from before reading; if the file shrinks meanwhile,
        // read_exact fails and the file is skipped (previous version kept).
        for (off, len) in tensor_chunks(origin, size) {
            buf.resize(len as usize, 0);
            file.read_exact(&mut buf)?;
            let base_chunk = base.and_then(|b| b.chunk_at(off as i64 - origin as i64));
            let (put, delta) = match base_chunk {
                Some(b) => store.put_chunk_delta(&buf, &stages, profile.frame_size(), b).map_err(store_err)?,
                None => (store.put_chunk(&buf, &stages, profile.frame_size()).map_err(store_err)?, false),
            };
            out.add(put, len, delta);
        }
    } else {
        let (min, avg, max) = profile.sizes();
        // Read only the bytes present at open: a file growing faster than we
        // read must not keep the snapshot reading forever. Growth is caught by
        // the caller's before/after stat comparison.
        let reader = BufReader::with_capacity(1 << 20, file.take(size));
        for c in fastcdc::v2020::StreamCDC::new(reader, min, avg, max) {
            let c = c.map_err(|e| anyhow!("reading: {e}"))?;
            out.add(store.put_chunk(&c.data, &stages, profile.frame_size()).map_err(store_err)?, c.length as u64, false);
        }
    }
    let id = write_manifest(store, out.total, profile.name(), std::mem::take(&mut out.refs)).map_err(store_err)?;
    Ok((id, out))
}

fn file_entry(rel: &Path, md: &fs::Metadata, manifest: ObjectId) -> TreeEntry {
    TreeEntry {
        name: name_bytes(rel),
        kind: EntryKind::File,
        mode: mode_bits(md),
        size: md.len(),
        target: manifest.hash().to_vec(),
        mtime_ns: Some(mtime_ns(md)),
    }
}

fn scan_entry(md: &fs::Metadata, manifest: [u8; 32]) -> ScanEntry {
    ScanEntry { ino: md.ino(), size: md.len(), mtime_ns: mtime_ns(md), ctime_ns: ctime_ns(md), mode: mode_bits(md), manifest }
}

/// The manifest the scan cache holds for `rel`, if its stat still matches.
fn cached_manifest(cache: &HashMap<Vec<u8>, ScanEntry>, rel: &Path, md: &fs::Metadata) -> Option<ObjectId> {
    let c = cache.get(rel.as_os_str().as_bytes())?;
    (*c == scan_entry(md, c.manifest)).then(|| ObjectId::new(Kind::Manifest, c.manifest))
}

fn process_file(
    store: &ObjectStore,
    root: &Path,
    rel: &Path,
    md: &fs::Metadata,
    cache: &HashMap<Vec<u8>, ScanEntry>,
    scan_start_ns: i64,
    base: Option<&DeltaBase>,
) -> Result<FileDone> {
    if let Some(mid) = cached_manifest(cache, rel, md) {
        if store.has(&mid)? {
            return Ok(FileDone {
                entry: file_entry(rel, md, mid),
                cache: None,
                hashed: false,
                bytes_hashed: 0,
                chunks_new: 0,
                chunks_reused: 0,
                chunks_delta: 0,
                stored_new: 0,
            });
        }
    }
    let abs = root.join(rel);
    for _attempt in 0..2 {
        let f = open_regular(&abs)?;
        let before = f.metadata()?;
        let (mid, c) = chunk_file(store, rel, f, before.len(), base)?;
        let after = fs::symlink_metadata(&abs)?;
        if same_stat(&before, &after) {
            let cacheable = mtime_ns(&after) < scan_start_ns - RACY_WINDOW_NS;
            return Ok(FileDone {
                entry: file_entry(rel, &after, mid),
                cache: cacheable.then(|| scan_entry(&after, *mid.hash())),
                hashed: true,
                bytes_hashed: after.len(),
                chunks_new: c.new,
                chunks_reused: c.reused,
                chunks_delta: c.delta,
                stored_new: c.stored,
            });
        }
    }
    bail!("file kept changing while it was being read")
}

impl Repo {
    /// Start protecting `root` with a store in `<root>/.ledger` (no sync
    /// detection: callers that want PLAT-1 placement use [`Repo::init_with`]).
    pub fn init(root: &Path) -> Result<Repo> {
        let root = root.canonicalize().with_context(|| format!("{} does not exist", root.display()))?;
        Ok(Self::init_inside(root, None, None, None)?.0)
    }

    fn init_inside(
        root: PathBuf,
        machine: Option<String>,
        data_dir: Option<&Path>,
        encryption: Option<&EncryptOptions>,
    ) -> Result<(Repo, Option<RecoveryKey>)> {
        Self::init_inside_join(root, machine, data_dir, encryption, None)
    }

    fn init_inside_join(
        root: PathBuf,
        machine: Option<String>,
        data_dir: Option<&Path>,
        encryption: Option<&EncryptOptions>,
        join_keys: Option<&[u8]>,
    ) -> Result<(Repo, Option<RecoveryKey>)> {
        let dir = root.join(LEDGER_DIR);
        if fs::symlink_metadata(&dir).is_ok() {
            bail!("{} is already a ledger repository", root.display());
        }
        fs::create_dir_all(dir.join("objects"))?;
        let (unlock, recovery) = match write_format(&dir, encryption, join_keys) {
            Ok(v) => v,
            Err(e) => {
                // E.g. a wrong passphrase when joining: leave nothing behind,
                // so the user can simply try again.
                discard_new_store(&dir);
                let _ = fs::remove_dir(&dir);
                return Err(e);
            }
        };
        if let Some(m) = machine {
            fs::write(dir.join(location::STORE_MACHINE_FILE), format!("{m}\n"))?;
        }
        platform::mark_store_unindexed(&dir)?;
        let mut repo = Self::open_store(root, dir, None, data_dir, &unlock)?;
        let format = if recovery.is_some() || join_keys.is_some() { FORMAT_ENCRYPTED } else { "1" };
        repo.meta.append_event("init", &format!("format={format} root={}", repo.root.display()))?;
        Ok((repo, recovery))
    }

    /// Start protecting `root`, placing the store per PLAT-1: inside the
    /// folder normally, outside it (in the per-machine data directory) when
    /// the folder is managed by a cloud sync engine.
    pub fn init_with(root: &Path, opts: &InitOptions) -> Result<(Repo, InitReport)> {
        let root = root.canonicalize().with_context(|| format!("{} does not exist", root.display()))?;
        let data = opts.data_dir.clone().or_else(platform::data_dir);
        let reg = data.as_deref().map(Registry::new);
        let already = |reg: Option<&Registry>| -> Result<()> {
            if fs::symlink_metadata(root.join(LEDGER_DIR)).is_ok() {
                bail!("{} is already a ledger repository", root.display());
            }
            if let Some(b) = reg.and_then(|r| r.entries().into_iter().find(|b| b.folder == root)) {
                bail!("{} is already a ledger repository (store {})", root.display(), b.store.display());
            }
            Ok(())
        };
        already(reg.as_ref())?;
        let sync = match &opts.sync {
            Some(s) => s.clone(),
            None => platform::sync_engine_for(&root),
        };
        let placement = match (&opts.placement, &sync) {
            (StorePlacement::Auto, Some(_)) => StorePlacement::External(None),
            (StorePlacement::Auto, None) => StorePlacement::Inside,
            (p, _) => p.clone(),
        };
        let mut report = InitReport { sync: sync.clone(), external: false, warnings: vec![], recovery_key: None };
        match placement {
            StorePlacement::Auto => unreachable!(),
            StorePlacement::Inside => {
                // In a synced folder the store would be uploaded, and could
                // reach another computer: mark it as this machine's only.
                let machine = match (&sync, data.as_deref()) {
                    (Some(s), Some(d)) => {
                        report.warnings.push(format!(
                            "{}. The store (.ledger) will be uploaded with your files, and opening it from two \
                             computers can corrupt it, so Ledger will refuse to open it on any other computer.",
                            s.describe()
                        ));
                        Some(platform::machine_id(d)?)
                    }
                    (Some(_), None) => bail!("cannot determine this machine's id (no HOME) for a store in a synced folder"),
                    (None, _) => None,
                };
                let (repo, recovery) =
                    Self::init_inside_join(root, machine, data.as_deref(), opts.encryption.as_ref(), opts.join_keys.as_deref())?;
                report.recovery_key = recovery.map(|r| Secret(r.display()));
                Ok((repo, report))
            }
            StorePlacement::External(dir) => {
                let reg = reg.ok_or_else(|| anyhow!("no per-machine data directory (HOME is not set); use --store <dir>"))?;
                let _guard = reg.lock()?;
                already(Some(&reg))?;
                let repo_id = platform::random_hex16()?;
                let store = dir.unwrap_or_else(|| reg.default_store(&repo_id));
                let store = if store.is_absolute() { store } else { std::env::current_dir()?.join(store) };
                // Lexical check first, so a refused location is never created
                // inside the folder; the canonical check below catches symlinks.
                let mut lexical = PathBuf::new();
                for c in store.components() {
                    match c {
                        std::path::Component::ParentDir => {
                            lexical.pop();
                        }
                        std::path::Component::CurDir => {}
                        c => lexical.push(c),
                    }
                }
                if lexical.starts_with(&root) {
                    bail!(
                        "the store {} must be outside the folder {} (use --store-inside to keep it in the folder)",
                        store.display(),
                        root.display()
                    );
                }
                fs::create_dir_all(&store).with_context(|| format!("creating {}", store.display()))?;
                let store = store.canonicalize()?;
                if store.starts_with(&root) || root.starts_with(&store) {
                    bail!(
                        "the store {} must be outside the folder {} (use --store-inside to keep it in the folder)",
                        store.display(),
                        root.display()
                    );
                }
                if let Some(s) = platform::sync_engine_for(&store) {
                    bail!("cannot put the store in {}: {}. Choose a location that is not synced.", store.display(), s.describe());
                }
                if fs::read_dir(&store)?.next().is_some() {
                    bail!("{} is not empty; choose a new or empty directory for the store", store.display());
                }
                let machine = platform::machine_id(&reg.data_dir)?;
                fs::create_dir_all(store.join("objects"))?;
                let (unlock, recovery) = match write_format(&store, opts.encryption.as_ref(), opts.join_keys.as_deref()) {
                    Ok(v) => v,
                    Err(e) => {
                        discard_new_store(&store);
                        return Err(e);
                    }
                };
                report.recovery_key = recovery.map(|r| Secret(r.display()));
                fs::write(store.join(location::STORE_MACHINE_FILE), format!("{machine}\n"))?;
                platform::mark_store_unindexed(&store)?;
                let (folder_dev, folder_ino) = location::folder_id(&root)?;
                let b = Binding { repo_id, folder: root.clone(), folder_dev, folder_ino, store, machine };
                // The registry entry is written last: until then the store is
                // an orphan directory, never a half-made repository.
                reg.put(&b)?;
                let mut repo = Self::open_store(root, b.store.clone(), Some(b.clone()), Some(&reg.data_dir), &unlock)?;
                repo.meta.append_event(
                    "init",
                    &format!("format=1 root={} store={} repo-id={}", repo.root.display(), b.store.display(), b.repo_id),
                )?;
                report.external = true;
                Ok((repo, report))
            }
        }
    }

    /// Bind `root` to an existing external store (e.g. after the folder was
    /// copied or moved to another volume, where move detection can't follow).
    pub fn attach(root: &Path, store: &Path, data_dir: Option<&Path>) -> Result<Repo> {
        let root = root.canonicalize().with_context(|| format!("{} does not exist", root.display()))?;
        let store = store.canonicalize().with_context(|| format!("{} does not exist", store.display()))?;
        let data = data_dir.map(Path::to_path_buf).or_else(platform::data_dir).ok_or_else(|| anyhow!("HOME is not set"))?;
        let reg = Registry::new(&data);
        let text = fs::read_to_string(store.join(location::STORE_BINDING_FILE))
            .with_context(|| format!("{} is not an external ledger store", store.display()))?;
        let mut b = Binding::decode(&text)?;
        location::check_machine(&store, Some(&data))?;
        if fs::symlink_metadata(root.join(LEDGER_DIR)).is_ok() {
            bail!("{} already has an in-folder store", root.display());
        }
        let _guard = reg.lock()?;
        if let Some(o) = reg.entries().into_iter().find(|o| o.folder == root && o.repo_id != b.repo_id) {
            bail!("{} is already bound to store {}", root.display(), o.store.display());
        }
        let old = b.folder.clone();
        (b.folder_dev, b.folder_ino) = location::folder_id(&root)?;
        b.folder = root.clone();
        b.store = store.clone();
        reg.put(&b)?;
        let mut repo = Self::open_store(root, store, Some(b), Some(&data), &Unlock::Auto)?;
        repo.meta.append_event("attach", &format!("root={} previous-root={}", repo.root.display(), old.display()))?;
        Ok(repo)
    }

    /// Create an **encrypted** repository with the store in the folder
    /// (REQUIREMENTS.md §12): a random master key, wrapped by `passphrase`
    /// (Argon2id with `kdf`) and by a recovery key, which is returned and must
    /// be shown to the user once. `FORMAT` is `1+enc`, so builds without
    /// encryption refuse it. [`Repo::init_with`] does the same with PLAT-1
    /// store placement.
    pub fn init_encrypted(root: &Path, passphrase: &str, kdf: KdfParams) -> Result<(Repo, RecoveryKey)> {
        let root = root.canonicalize().with_context(|| format!("{} does not exist", root.display()))?;
        let enc = EncryptOptions { passphrase: passphrase.to_string(), kdf };
        let (repo, recovery) = Self::init_inside(root, None, None, Some(&enc))?;
        Ok((repo, recovery.expect("encrypted init returns a recovery key")))
    }

    /// Whether objects are encrypted (and IDs keyed).
    pub fn is_encrypted(&self) -> bool {
        self.store.keys().is_some()
    }

    /// Re-wrap the master key under a new passphrase. The recovery key keeps
    /// working; the old passphrase stops working.
    pub fn change_passphrase(&self, unlock: &Unlock, new: &str, kdf: KdfParams) -> Result<()> {
        let path = self.ledger_dir().join(keys::KEYS_FILE);
        if !self.is_encrypted() {
            bail!("this repository is not encrypted");
        }
        let master = keys::unlock(&path, unlock)?;
        keys::change_passphrase(&path, &master, new, kdf)
    }

    fn open_at(root: PathBuf, data_dir: Option<&Path>, unlock: &Unlock) -> Result<Repo> {
        let dir = root.join(LEDGER_DIR);
        Self::open_store(root, dir, None, data_dir, unlock)
    }

    fn open_external(root: PathBuf, b: Binding, data_dir: Option<&Path>, unlock: &Unlock) -> Result<Repo> {
        if !b.store.is_dir() {
            bail!("the store for {} ({}) is missing", root.display(), b.store.display());
        }
        let copy = fs::read_to_string(b.store.join(location::STORE_BINDING_FILE))
            .ok()
            .and_then(|s| Binding::decode(&s).ok());
        if copy.as_ref().map(|c| c.repo_id.as_str()) != Some(b.repo_id.as_str()) {
            bail!("{} does not hold repository {} (registered for {})", b.store.display(), b.repo_id, root.display());
        }
        Self::open_store(root, b.store.clone(), Some(b), data_dir, unlock)
    }

    fn open_store(
        root: PathBuf,
        dir: PathBuf,
        binding: Option<Binding>,
        data_dir: Option<&Path>,
        unlock: &Unlock,
    ) -> Result<Repo> {
        let fmt = fs::read_to_string(dir.join("FORMAT")).unwrap_or_default();
        let encrypted = match fmt.trim() {
            // A key file next to a plain FORMAT is never ignored: writing
            // plaintext objects into an encrypted repository would leak them.
            "1" if dir.join(keys::KEYS_FILE).exists() => {
                bail!("{} has a key file but FORMAT says unencrypted; refusing to open", dir.display())
            }
            "1" => false,
            FORMAT_ENCRYPTED => true,
            other => bail!("unsupported repository format {other:?} in {}", dir.display()),
        };
        location::check_machine(&dir, data_dir)?;
        // Unlock before taking the lock: a passphrase prompt must not block
        // other ledger processes.
        let repo_keys = if encrypted {
            let master = keys::unlock(&dir.join(keys::KEYS_FILE), unlock)?;
            Some(std::sync::Arc::new(RepoKeys::derive(&master)))
        } else {
            None
        };
        let lock = fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join("lock"))?;
        match if OPEN_READ_ONLY.with(|u| u.get()) { Ok(()) } else { lock.try_lock() } {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => {
                eprintln!("ledger: waiting for another ledger process to finish…");
                lock.lock()?;
            }
            Err(fs::TryLockError::Error(e)) => return Err(e).context("locking the repository"),
        }
        // Stores made before PLAT-7 get the Spotlight marker on first open.
        let _ = platform::mark_store_unindexed(&dir);
        let mut store = ObjectStore::local(&dir.join("objects"))?;
        if let Some(k) = repo_keys {
            store = store.with_keys(k);
        }
        Ok(Repo {
            store,
            meta: Meta::open(&dir.join("meta.db"))?,
            root,
            store_dir: dir,
            binding,
            platform: PlatformPolicy::default(),
            _lock: lock,
        })
    }

    /// Open the repository containing `start` (searching parent directories).
    /// An encrypted repository is unlocked with [`Unlock::Auto`]
    /// (`LEDGER_PASSPHRASE`, `LEDGER_RECOVERY_KEY`, or the CLI's prompt).
    pub fn open(start: &Path) -> Result<Repo> {
        Self::open_in(start, platform::data_dir().as_deref(), &Unlock::Auto)
    }

    /// [`Repo::open`] with an explicit way to unlock an encrypted repository
    /// (ignored for unencrypted ones).
    pub fn open_with_unlock(start: &Path, unlock: &Unlock) -> Result<Repo> {
        Self::open_in(start, platform::data_dir().as_deref(), unlock)
    }

    /// [`Repo::open`] with an explicit per-machine data directory (registry).
    ///
    /// The nearest folder that is a repository wins, whether its store is in
    /// the folder (`.ledger/`) or registered externally. A folder registered
    /// externally that was moved or renamed on the same volume is found by
    /// its device and inode, and the registry is updated.
    pub fn open_with(start: &Path, data_dir: Option<&Path>) -> Result<Repo> {
        Self::open_in(start, data_dir, &Unlock::Auto)
    }

    /// The general open: explicit data directory and unlock method.
    pub fn open_in(start: &Path, data_dir: Option<&Path>, unlock: &Unlock) -> Result<Repo> {
        let start = start.canonicalize().with_context(|| format!("{} does not exist", start.display()))?;
        let entries = data_dir.map(|d| Registry::new(d).entries()).unwrap_or_default();
        for cur in start.ancestors() {
            let inside = cur.join(LEDGER_DIR).is_dir();
            let ext: Vec<&Binding> = entries.iter().filter(|b| b.folder == cur).collect();
            match (inside, ext.as_slice()) {
                (true, []) => return Self::open_at(cur.to_path_buf(), data_dir, unlock),
                (false, [b]) => return Self::open_external(cur.to_path_buf(), (*b).clone(), data_dir, unlock),
                (false, []) => {}
                _ => bail!(
                    "{} has more than one ledger store (an in-folder .ledger and/or several registered stores); \
                     remove the one you don't use",
                    cur.display()
                ),
            }
        }
        // Moved or renamed folder?
        if let Some(data) = data_dir {
            for cur in start.ancestors() {
                let Ok(id) = location::folder_id(cur) else { continue };
                let moved: Vec<&Binding> = entries
                    .iter()
                    .filter(|b| (b.folder_dev, b.folder_ino) == id && location::folder_id(&b.folder).ok() != Some(id))
                    .collect();
                if let [b] = moved.as_slice() {
                    let reg = Registry::new(data);
                    let _guard = reg.lock()?;
                    let mut nb = (*b).clone();
                    nb.folder = cur.to_path_buf();
                    reg.put(&nb)?;
                    eprintln!("ledger: {} was moved to {}; updated its store registration", b.folder.display(), cur.display());
                    let mut repo = Self::open_external(cur.to_path_buf(), nb, data_dir, unlock)?;
                    repo.meta.append_event("moved", &format!("root={} previous-root={}", cur.display(), b.folder.display()))?;
                    return Ok(repo);
                }
            }
        }
        bail!("not inside a ledger repository (run `ledger init` in the folder to protect)")
    }

    /// [`Repo::open`] *without* taking the repository lock, for background
    /// readers such as the search indexer, which must never delay a
    /// snapshot (SRCH-2).
    ///
    /// The handle MUST only be used to read objects, trees, refs and
    /// settings. Stored objects are immutable, so a concurrent snapshot can't
    /// change what is read; a concurrent `gc` can delete an object mid-read,
    /// which surfaces as an ordinary read error the caller must tolerate.
    pub fn open_read_only(start: &Path) -> Result<Repo> {
        OPEN_READ_ONLY.with(|u| u.set(true));
        let r = Self::open(start);
        OPEN_READ_ONLY.with(|u| u.set(false));
        r
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn head(&self) -> Result<Option<ObjectId>> {
        self.meta.get_ref(MAIN_REF)
    }

    pub fn read_commit(&self, id: &ObjectId) -> Result<Commit> {
        if id.kind() != Kind::Commit {
            bail!("{id} is not a commit");
        }
        Commit::decode(&self.store.get_object(id)?)
    }

    pub fn read_tree(&self, id: &ObjectId) -> Result<Tree> {
        Tree::decode(&self.store.get_object(id)?)
    }

    pub fn read_manifest(&self, id: &ObjectId) -> Result<Manifest> {
        Manifest::decode(&self.store.get_object(id)?)
    }

    /// Flatten a manifest (including child manifests) into its chunk refs.
    pub fn manifest_chunks(&self, id: &ObjectId) -> Result<Vec<ChunkRef>> {
        manifest_chunks(&self.store, id)
    }

    /// Stream a file's content into `w`, verifying every chunk.
    pub fn write_file_content(&self, manifest: &ObjectId, w: &mut impl Write) -> Result<u64> {
        write_file_content(&self.store, manifest, w)
    }

    /// Read `len` bytes at `offset` of the file at `rel` in `commit`, verified
    /// against the chunk IDs (via Bao outboards where chunks have them).
    pub fn read_file_range(&self, commit: &ObjectId, rel: &Path, offset: u64, len: u64) -> Result<Vec<u8>> {
        let tree = self.read_commit(commit)?.tree_id();
        let e = self.lookup(&tree, rel)?.ok_or_else(|| anyhow!("{} not in snapshot", rel.display()))?;
        let manifest = match (e.kind, e.object_id()) {
            (EntryKind::File, Some(m)) => m,
            _ => bail!("{} is not a file in that snapshot", rel.display()),
        };
        let mut out = Vec::with_capacity(len as usize);
        self.write_file_range(&manifest, offset, len, &mut out)?;
        Ok(out)
    }

    /// Stream `len` bytes at `offset` of a file's content into `w`, verified.
    /// Only the manifests, chunk frames and outboard nodes covering the range
    /// are read: child manifests are skipped by their lengths.
    pub fn write_file_range(&self, manifest: &ObjectId, offset: u64, len: u64, w: &mut impl Write) -> Result<()> {
        let m = self.read_manifest(manifest)?;
        if offset.checked_add(len).is_none_or(|end| end > m.size) {
            bail!("range {offset}+{len} is past the end of the file ({} bytes)", m.size);
        }
        let children = !m.children.is_empty();
        let (mut pos, mut at, mut left) = (0u64, offset, len);
        for r in if children { &m.children } else { &m.chunks } {
            if left == 0 {
                break;
            }
            if at < pos + r.len {
                let (start, n) = (at - pos, (pos + r.len - at).min(left));
                if children {
                    self.write_file_range(&ObjectId::new(Kind::Manifest, r.hash), start, n, w)?;
                } else {
                    w.write_all(&self.store.get_chunk_range_verified(&ObjectId::new(Kind::Chunk, r.hash), start, n)?)?;
                }
                at += n;
                left -= n;
            }
            pos += r.len;
        }
        if left > 0 {
            bail!("manifest {manifest} is shorter than its recorded size");
        }
        Ok(())
    }

    /// Find the tree entry at `rel` within `tree`.
    pub fn lookup(&self, tree: &ObjectId, rel: &Path) -> Result<Option<TreeEntry>> {
        let mut cur = *tree;
        let comps: Vec<_> = rel.components().collect();
        for (i, comp) in comps.iter().enumerate() {
            let name = comp.as_os_str().as_bytes();
            let t = self.read_tree(&cur)?;
            let Ok(pos) = t.entries.binary_search_by(|e| e.name.as_slice().cmp(name)) else {
                return Ok(None);
            };
            let e = t.entries[pos].clone();
            if i + 1 == comps.len() {
                return Ok(Some(e));
            }
            match e.object_id() {
                Some(id) if e.kind == EntryKind::Dir => cur = id,
                _ => return Ok(None),
            }
        }
        Ok(None)
    }

    /// Commits from `from` following first parents (newest first).
    pub fn log(&self, from: Option<ObjectId>, limit: usize) -> Result<Vec<(ObjectId, Commit)>> {
        let horizon = self.horizon()?;
        let shallow = self.shallow()?;
        let mut out = Vec::new();
        let mut cur = match from {
            Some(c) => Some(c),
            None => self.head()?,
        };
        while let Some(id) = cur {
            if out.len() >= limit {
                break;
            }
            let c = self.read_commit(&id)?;
            cur = if Some(id) == horizon || shallow.contains(&id) { None } else { c.parent_ids().first().copied() };
            out.push((id, c));
        }
        Ok(out)
    }

    /// The oldest retained commit; history before it has been pruned (§13).
    pub fn horizon(&self) -> Result<Option<ObjectId>> {
        self.meta.get_setting("horizon")?.filter(|s| !s.is_empty()).map(|s| ObjectId::parse(&s)).transpose()
    }

    /// Commits whose parents were never received because the remote they
    /// were fetched from had already pruned them (sync). History walks stop
    /// at them, as at the horizon.
    pub fn shallow(&self) -> Result<HashSet<ObjectId>> {
        let s = self.meta.get_setting(SHALLOW_SETTING)?.unwrap_or_default();
        s.split_whitespace().map(ObjectId::parse).collect()
    }

    /// Does history end at `id` (the horizon, or a shallow commit)?
    pub fn history_ends_at(&self, id: &ObjectId) -> Result<bool> {
        Ok(self.horizon()? == Some(*id) || self.shallow()?.contains(id))
    }

    /// The store directory (`<root>/.ledger`, or the external store).
    pub fn ledger_dir(&self) -> PathBuf {
        self.store_dir.clone()
    }

    /// The registry binding, if the store is external (PLAT-1).
    pub fn binding(&self) -> Option<&Binding> {
        self.binding.as_ref()
    }

    /// Resolve `HEAD`, `HEAD~N`, `main`, a full commit id, or a unique prefix.
    pub fn resolve(&self, spec: &str) -> Result<ObjectId> {
        let (base, back) = match spec.split_once('~') {
            Some((b, n)) => (b, if n.is_empty() { 1 } else { n.parse::<usize>().context("bad ~N suffix")? }),
            None => (spec, 0),
        };
        let mut id = match base {
            "HEAD" | "head" | "main" | "" => self.head()?.ok_or_else(|| anyhow!("no snapshots yet"))?,
            // Other refs, e.g. `remotes/origin/main` (or `origin/main`).
            s if s.contains('/') && self.meta.get_ref(s)?.is_some() => self.meta.get_ref(s)?.unwrap(),
            s if s.contains('/') && self.meta.get_ref(&format!("remotes/{s}"))?.is_some() => {
                self.meta.get_ref(&format!("remotes/{s}"))?.unwrap()
            }
            s => {
                if let Ok(id) = ObjectId::parse(s) {
                    if id.kind() == Kind::Commit && s.len() == 54 {
                        id
                    } else {
                        bail!("{s} is not a commit id")
                    }
                } else {
                    let needle = if s.starts_with("k_") { s.to_string() } else { format!("k_{s}") };
                    let hits: Vec<ObjectId> = self
                        .log(None, usize::MAX)?
                        .into_iter()
                        .map(|(id, _)| id)
                        .filter(|id| id.to_string().starts_with(&needle))
                        .collect();
                    match hits.as_slice() {
                        [one] => *one,
                        [] => bail!("no commit matches {s:?}"),
                        _ => bail!("{s:?} is ambiguous ({} commits match)", hits.len()),
                    }
                }
            }
        };
        let horizon = self.horizon()?;
        for _ in 0..back {
            if Some(id) == horizon || self.shallow()?.contains(&id) {
                bail!("{spec}: history before {} was pruned by `ledger gc`", id.short());
            }
            id = *self
                .read_commit(&id)?
                .parent_ids()
                .first()
                .ok_or_else(|| anyhow!("{spec}: history is not that long"))?;
        }
        Ok(id)
    }

    /// Snapshot the working folder (§8.1, §5.2).
    pub fn snapshot(&mut self, opts: &SnapshotOptions) -> Result<Snapshot> {
        let t0 = Instant::now();
        let scan_start = now_ns();
        let cache = self.meta.load_scan_cache()?;
        // If the head commit itself is unreadable (e.g. its pack was damaged),
        // still snapshot: the folder is the best copy left, and objects lost
        // with the pack are stored again. Only carry-forward of unreadable
        // paths is unavailable then.
        let prev_tree = match self.head()? {
            Some(c) => self.read_commit(&c).ok().map(|c| c.tree_id()),
            None => None,
        };

        // 1. Walk the folder.
        let mut files: Vec<(PathBuf, fs::Metadata)> = Vec::new();
        let mut dirs: Vec<(PathBuf, fs::Metadata)> = Vec::new();
        let mut links: Vec<(PathBuf, fs::Metadata)> = Vec::new();
        let mut skipped: Vec<(PathBuf, String)> = Vec::new();
        let mut ignored: Vec<PathBuf> = Vec::new();
        let mut unstatable: Vec<(PathBuf, String)> = Vec::new();
        let mut failed_dirs: HashSet<PathBuf> = HashSet::new();
        let root = self.root.clone();
        let rules = IgnoreRules::load(&root)?;
        let mut ignored_by_rules = 0u64;
        let (probe, stubs) = (self.platform.placeholder_probe, self.platform.legacy_icloud_stubs);
        let mut ph_files: Vec<(PathBuf, fs::Metadata)> = Vec::new();
        let mut ph_dirs: Vec<PathBuf> = Vec::new();
        let mut ph_stubs: Vec<PathBuf> = Vec::new();
        let walker = walkdir::WalkDir::new(&root)
            .follow_links(false)
            .sort_by_file_name()
            .into_iter()
            .filter_entry(|e| {
                if e.depth() == 1 && e.file_name() == LEDGER_DIR {
                    return false;
                }
                let rel = e.path().strip_prefix(&root).unwrap_or(e.path());
                let ignored = rules.is_ignored(rel, e.file_type().is_dir());
                ignored_by_rules += ignored as u64;
                // A dataless directory (PLAT-2): listing it would make the
                // provider fetch it, so don't descend.
                if !ignored && e.depth() > 0 && e.file_type().is_dir() {
                    if let Ok(md) = e.metadata() {
                        if probe(e.path(), &md) {
                            ph_dirs.push(rel.to_path_buf());
                            return false;
                        }
                    }
                }
                !ignored
            });
        for item in walker {
            let e = match item {
                Ok(e) => e,
                Err(err) => {
                    let p = err.path().unwrap_or(&root);
                    let rel = p.strip_prefix(&root).unwrap_or(p).to_path_buf();
                    // An unreadable directory: keep its previous contents, never "delete" them.
                    if err.io_error().is_some() && p.is_dir() {
                        failed_dirs.insert(rel.clone());
                    }
                    skipped.push((rel, err.to_string()));
                    continue;
                }
            };
            let rel = e.path().strip_prefix(&root)?.to_path_buf();
            let md = match e.metadata() {
                Ok(m) => m,
                Err(err) => {
                    // E.g. inside a directory that can be listed but not
                    // entered: the entry exists, so it must not read as deleted.
                    unstatable.push((rel, err.to_string()));
                    continue;
                }
            };
            let ft = e.file_type();
            if ft.is_dir() {
                dirs.push((rel, md));
            } else if ft.is_file() {
                if probe(e.path(), &md) {
                    ph_files.push((rel, md));
                } else if let Some(target) = stubs.then(|| platform::legacy_icloud_stub_target(e.file_name())).flatten() {
                    // `.name.icloud`: an evicted `name` on pre-File Provider iCloud.
                    // The stub itself is iCloud bookkeeping, never recorded.
                    let real = rel.with_file_name(target);
                    if fs::symlink_metadata(root.join(&real)).is_err() {
                        ph_stubs.push(real);
                    }
                    ignored.push(rel);
                } else {
                    files.push((rel, md));
                }
            } else if ft.is_symlink() {
                links.push((rel, md));
            } else {
                ignored.push(rel);
            }
        }
        if failed_dirs.contains(Path::new("")) {
            bail!("cannot read the repository root {}", root.display());
        }

        // 2. Hash files in parallel, reusing the scan cache. Tensor files whose
        //    delta base is another file of this snapshot go in a second pass,
        //    once that file is stored (§5.4).
        let to_hash: Vec<(PathBuf, u64)> = files
            .iter()
            .filter(|(rel, md)| profile_for(rel, md.len()) == Profile::Tensor && cached_manifest(&cache, rel, md).is_none())
            .map(|(rel, md)| (rel.clone(), md.len()))
            .collect();
        let plan = if to_hash.is_empty() { delta::Plan::default() } else { delta::plan(self, prev_tree, &to_hash)? };
        let store = &self.store;
        let hash = |rel: &PathBuf, md: &fs::Metadata, base: Option<&DeltaBase>| {
            (rel.clone(), process_file(store, &root, rel, md, &cache, scan_start, base))
        };
        let (second, first): (Vec<_>, Vec<_>) = files.iter().partition(|(rel, _)| plan.deferred.contains_key(rel));
        let mut results: Vec<(PathBuf, Result<FileDone>)> =
            first.par_iter().map(|(rel, md)| hash(rel, md, plan.bases.get(rel))).collect();
        if !second.is_empty() {
            let mut bases: HashMap<&PathBuf, DeltaBase> = HashMap::new();
            for (rel, res) in &results {
                if let Ok(done) = res {
                    for (file, _) in plan.deferred.iter().filter(|(_, b)| *b == rel) {
                        if let Some(b) = DeltaBase::load(self, rel, &done.entry.object_id().expect("file entry"))? {
                            bases.insert(file, b);
                        }
                    }
                }
            }
            results.par_extend(second.par_iter().map(|(rel, md)| hash(rel, md, bases.get(rel))));
        }

        // 3. Assemble trees bottom-up.
        let mut stats = SnapshotStats { ignored_by_rules, ..Default::default() };
        let mut children: HashMap<PathBuf, Vec<TreeEntry>> = HashMap::new();
        let mut upserts = Vec::new();
        let carry_forward = |this: &Repo, rel: &Path| -> Result<Option<TreeEntry>> {
            match prev_tree {
                Some(t) => this.lookup(&t, rel),
                None => Ok(None),
            }
        };
        for (rel, res) in results {
            match res {
                Ok(done) => {
                    stats.files += 1;
                    stats.bytes_total += done.entry.size;
                    if done.hashed {
                        stats.files_hashed += 1;
                        stats.bytes_hashed += done.bytes_hashed;
                    }
                    stats.chunks_new += done.chunks_new;
                    stats.chunks_reused += done.chunks_reused;
                    stats.chunks_delta += done.chunks_delta;
                    stats.stored_bytes_new += done.stored_new;
                    if let Some(c) = done.cache {
                        upserts.push((rel.as_os_str().as_bytes().to_vec(), c));
                    }
                    children.entry(parent_of(&rel)).or_default().push(done.entry);
                }
                Err(err) if err.downcast_ref::<StoreWriteError>().is_some() => {
                    // Abort before any ref or scan-cache update: nothing is lost,
                    // and the error says why instead of "No changes".
                    return Err(err.context(format!("snapshot aborted while storing {}", rel.display())));
                }
                Err(err) => {
                    let mut reason = format!("{err:#}");
                    if let Some(prev) = carry_forward(self, &rel)? {
                        reason.push_str("; previous version kept");
                        children.entry(parent_of(&rel)).or_default().push(prev);
                    }
                    skipped.push((rel, reason));
                }
            }
        }
        for (rel, mut reason) in unstatable {
            if let Some(prev) = carry_forward(self, &rel)? {
                reason.push_str("; previous version kept");
                children.entry(parent_of(&rel)).or_default().push(prev);
            }
            skipped.push((rel, reason));
        }
        // Cloud placeholders (PLAT-2): never opened. Recorded from the scan
        // cache or the previous snapshot; otherwise left out of this
        // snapshot, and restore refuses to touch them.
        let mut placeholders: Vec<(PathBuf, PlaceholderRecord)> = Vec::new();
        for (rel, md) in &ph_files {
            let cached = match cached_manifest(&cache, rel, md) {
                Some(m) if self.store.has(&m)? => Some(m),
                _ => None,
            };
            let prev = carry_forward(self, rel)?;
            let rec = platform::placeholder_decision(cached.is_some(), prev.as_ref(), false);
            let entry = match rec {
                PlaceholderRecord::Cached => cached.map(|m| file_entry(rel, md, m)),
                PlaceholderRecord::PreviousVersion => prev,
                PlaceholderRecord::NotRecorded => None,
            };
            if let Some(e) = entry {
                stats.files += 1;
                stats.bytes_total += e.size;
                children.entry(parent_of(rel)).or_default().push(e);
            }
            placeholders.push((rel.clone(), rec));
        }
        for (rel, is_dir) in ph_stubs.iter().map(|r| (r, false)).chain(ph_dirs.iter().map(|r| (r, true))) {
            let prev = carry_forward(self, rel)?;
            let rec = platform::placeholder_decision(false, prev.as_ref(), is_dir);
            if rec == PlaceholderRecord::PreviousVersion {
                let e = prev.expect("previous entry");
                if e.kind == EntryKind::File {
                    stats.files += 1;
                    stats.bytes_total += e.size;
                }
                children.entry(parent_of(rel)).or_default().push(e);
            }
            placeholders.push((rel.clone(), rec));
        }
        placeholders.sort_by(|a, b| a.0.cmp(&b.0));
        stats.placeholders = placeholders.len() as u64;
        for (rel, md) in &links {
            match fs::read_link(root.join(rel)) {
                Ok(target) => {
                    stats.symlinks += 1;
                    children.entry(parent_of(rel)).or_default().push(TreeEntry {
                        name: name_bytes(rel),
                        kind: EntryKind::Symlink,
                        mode: mode_bits(md),
                        size: 0,
                        target: target.as_os_str().as_bytes().to_vec(),
                        mtime_ns: None,
                    });
                }
                Err(err) => skipped.push((rel.clone(), err.to_string())),
            }
        }
        dirs.sort_by_key(|(rel, _)| std::cmp::Reverse(rel.components().count()));
        let mut root_tree = None;
        for (rel, md) in &dirs {
            let is_root = rel.as_os_str().is_empty();
            if !is_root && failed_dirs.contains(rel) {
                if let Some(prev) = carry_forward(self, rel)?.filter(|p| p.kind == EntryKind::Dir) {
                    children.entry(parent_of(rel)).or_default().push(prev);
                    continue;
                }
            }
            let mut entries = children.remove(rel).unwrap_or_default();
            entries.sort_by(|a, b| a.name.cmp(&b.name));
            let id = self.store.put_object(Kind::Tree, &Tree { entries }.encode())?;
            stats.dirs += 1;
            if is_root {
                root_tree = Some(id);
            } else {
                children.entry(parent_of(rel)).or_default().push(TreeEntry {
                    name: name_bytes(rel),
                    kind: EntryKind::Dir,
                    mode: mode_bits(md),
                    size: 0,
                    target: id.hash().to_vec(),
                    mtime_ns: None,
                });
            }
        }
        let tree = root_tree.ok_or_else(|| anyhow!("repository root was not scanned"))?;

        // 4. Durability order (§6, specs/formats.md §7): objects are synced before
        //    the scan cache may point at them and before the ref may move.
        let seen: HashSet<&[u8]> = files.iter().chain(ph_files.iter()).map(|(r, _)| r.as_os_str().as_bytes()).collect();
        let removed: Vec<Vec<u8>> = cache.keys().filter(|k| !seen.contains(k.as_slice())).cloned().collect();
        let parent = self.head()?;
        let unchanged = parent.is_some() && !opts.allow_empty && prev_tree == Some(tree);
        if !opts.commit || unchanged {
            self.store.sync()?;
            self.meta.update_scan_cache(&upserts, &removed)?;
            stats.elapsed = t0.elapsed();
            return Ok(Snapshot { tree, commit: None, stats, skipped, ignored, placeholders });
        }

        // 5. Commit, sync, then move the ref atomically.
        let commit = Commit {
            tree: *tree.hash(),
            parents: parent.iter().map(|p| *p.hash()).collect(),
            author: opts.author.clone(),
            session: opts.session,
            time: now(),
            message: opts.message.clone(),
            meta: opts.meta.clone(),
        };
        let cid = self.store.put_object(Kind::Commit, &commit.encode())?;
        self.store.sync()?;
        self.meta.update_scan_cache(&upserts, &removed)?;
        if !self.meta.cas_ref(MAIN_REF, parent, cid)? {
            bail!("another process updated the repository during this snapshot; nothing was lost, retry");
        }
        self.meta.append_event(
            "commit",
            &format!(
                "{cid} tree={tree} parent={} author={}:{} session={} message={:?}",
                parent.map(|p| p.to_string()).unwrap_or_else(|| "-".into()),
                opts.author.kind.as_str(),
                opts.author.name,
                opts.session.map(|s| s.to_string()).unwrap_or_else(|| "-".into()),
                opts.message
            ),
        )?;
        stats.elapsed = t0.elapsed();
        Ok(Snapshot { tree, commit: Some(cid), stats, skipped, ignored, placeholders })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_reads_walk_child_manifests() {
        let dir = tempfile::tempdir().unwrap();
        let repo = Repo::init(dir.path()).unwrap();
        // More refs than one manifest holds, so the file gets child manifests.
        let pieces: Vec<Vec<u8>> = (0..MANIFEST_FANOUT + 500).map(|i| format!("piece {i};").into_bytes()).collect();
        let refs = pieces
            .iter()
            .map(|p| ChunkRef { hash: *repo.store.put_chunk(p, &[], None).unwrap().id.hash(), len: p.len() as u64 })
            .collect();
        let all = pieces.concat();
        let m = write_manifest(&repo.store, all.len() as u64, "doc", refs).unwrap();
        assert!(!repo.read_manifest(&m).unwrap().children.is_empty());
        let n = all.len() as u64;
        for (off, len) in [(0, 1), (5, 100_000), (n - 3000, 3000), (0, n), (n, 0)] {
            let mut out = Vec::new();
            repo.write_file_range(&m, off, len, &mut out).unwrap();
            assert!(out == all[off as usize..(off + len) as usize], "{off}+{len}");
        }
        assert!(repo.write_file_range(&m, n, 1, &mut Vec::new()).is_err());
    }
}
