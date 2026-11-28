//! Remotes: object storage that repositories push to and fetch from
//! (ARCHITECTURE.md §11, specs/formats.md §10).
//!
//! A remote is a key space holding
//!
//! ```text
//! LEDGER-REMOTE                 "ledger-remote 1\n"
//! objects/<same keys as the local store>   packs, loose objects, outboards
//! refs/<name>                   "ledger-ref 1\n<commit id>\n"
//! ```
//!
//! Objects are immutable and content-addressed, so they need no coordination:
//! two writers putting the same key put the same bytes. Only refs change, and
//! every ref change is a compare-and-swap ([`RefStore::cas`]):
//!
//! * `file://` remotes take an exclusive `flock` on `refs/<name>.lock`, re-read
//!   the ref, and replace it by write-temp + fsync + rename + fsync(dir).
//! * `s3://` remotes use conditional PUT: `If-None-Match: *` to create a ref,
//!   `If-Match: <etag read before>` to replace it. S3 has supported both since
//!   2024 (as do MinIO, R2 and moto); a server that ignores the headers would
//!   make the CAS unsafe, so [`open`] refuses such a remote (see
//!   [`S3Refs::probe_conditional_writes`]).
//!
//! The data plane is the [`Backend`] trait, rooted at `objects/`, so the
//! object store's packing and pack-index code runs unchanged against a remote.

use crate::id::ObjectId;
use crate::store::{Backend, Listed, LocalBackend};
use anyhow::{anyhow, bail, Context, Result};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const REMOTE_MARKER: &str = "LEDGER-REMOTE";
pub const REMOTE_MARKER_BODY: &str = "ledger-remote 1\n";
const REF_MAGIC: &str = "ledger-ref 1";

/// A parsed remote URL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RemoteUrl {
    /// A local directory used as a bucket.
    File(PathBuf),
    /// `s3://bucket/prefix`; endpoint, region and credentials come from the environment.
    S3 { bucket: String, prefix: String },
}

impl RemoteUrl {
    pub fn parse(url: &str) -> Result<Self> {
        if let Some(rest) = url.strip_prefix("file://") {
            if !rest.starts_with('/') {
                bail!("file:// remote must be an absolute path (file:///path/to/dir), got {url:?}");
            }
            return Ok(RemoteUrl::File(PathBuf::from(rest)));
        }
        if let Some(rest) = url.strip_prefix("s3://") {
            let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
            if bucket.is_empty() {
                bail!("s3:// remote needs a bucket: s3://bucket/prefix");
            }
            let prefix = prefix.trim_matches('/').to_string();
            if prefix.split('/').any(|c| c == "." || c == "..") {
                bail!("s3:// prefix must not contain . or .. components");
            }
            return Ok(RemoteUrl::S3 { bucket: bucket.into(), prefix });
        }
        bail!("unsupported remote URL {url:?}: use file:///path or s3://bucket/prefix")
    }
}

impl std::fmt::Display for RemoteUrl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RemoteUrl::File(p) => write!(f, "file://{}", p.display()),
            RemoteUrl::S3 { bucket, prefix } => write!(f, "s3://{bucket}/{prefix}"),
        }
    }
}

/// A ref as read from a remote: its commit and the token a CAS must present.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteRef {
    pub commit: ObjectId,
    /// Opaque version token: the S3 ETag, or the ref body for `file://`.
    pub token: String,
}

/// Ref storage with compare-and-swap.
pub trait RefStore: Send + Sync {
    fn read(&self, name: &str) -> Result<Option<RemoteRef>>;
    /// Set `name` to `new` only if it is still `expected` (None: absent).
    /// Returns Ok(false) if it is not; never overwrites a moved ref.
    fn cas(&self, name: &str, expected: Option<&RemoteRef>, new: ObjectId) -> Result<bool>;
}

pub fn validate_ref_name(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name.split('/').all(|c| !c.is_empty() && c != "." && c != ".." && !c.ends_with(".lock"))
        && name.chars().all(|c| c.is_ascii_alphanumeric() || "-_./".contains(c));
    if !ok {
        bail!("invalid ref name {name:?}");
    }
    Ok(())
}

pub fn encode_ref(commit: &ObjectId) -> String {
    format!("{REF_MAGIC}\n{commit}\n")
}

pub fn decode_ref(body: &[u8]) -> Result<ObjectId> {
    let s = std::str::from_utf8(body).context("ref is not UTF-8")?;
    let mut lines = s.lines();
    if lines.next() != Some(REF_MAGIC) {
        bail!("not a ledger ref (expected {REF_MAGIC:?})");
    }
    let id = ObjectId::parse(lines.next().ok_or_else(|| anyhow!("ref has no commit"))?)?;
    if id.kind() != crate::id::Kind::Commit || lines.next().is_some() || !s.ends_with('\n') {
        bail!("malformed ref");
    }
    Ok(id)
}

/// An opened remote.
pub struct Remote {
    pub url: RemoteUrl,
    /// Rooted at `objects/`.
    pub objects: Arc<dyn Backend>,
    pub refs: Box<dyn RefStore>,
    marker: Box<dyn Fn(bool) -> Result<bool> + Send + Sync>,
}

impl Remote {
    /// Assemble a remote from parts (tests wrap the backend to inject failures).
    pub fn from_parts(
        url: RemoteUrl,
        objects: Arc<dyn Backend>,
        refs: Box<dyn RefStore>,
        marker: Box<dyn Fn(bool) -> Result<bool> + Send + Sync>,
    ) -> Self {
        Self { url, objects, refs, marker }
    }

    /// Check the format marker. With `create`, write it if absent. Returns
    /// whether the remote is initialised. Refuses an unknown format.
    pub fn check_marker(&self, create: bool) -> Result<bool> {
        (self.marker)(create)
    }

    /// The same remote with its object backend replaced (tests).
    pub fn with_objects(self, objects: Arc<dyn Backend>) -> Self {
        Self { objects, ..self }
    }
}

/// Lets an `Arc<dyn Backend>` be handed to an [`crate::store::ObjectStore`].
pub struct SharedBackend(pub Arc<dyn Backend>);

impl Backend for SharedBackend {
    fn put(&self, key: &str, bytes: &[u8]) -> Result<bool> {
        self.0.put(key, bytes)
    }
    fn get(&self, key: &str) -> Result<Vec<u8>> {
        self.0.get(key)
    }
    fn get_range(&self, key: &str, start: u64, len: u64) -> Result<Vec<u8>> {
        self.0.get_range(key, start, len)
    }
    fn exists(&self, key: &str) -> Result<bool> {
        self.0.exists(key)
    }
    fn list(&self, prefix: &str) -> Result<Vec<Listed>> {
        self.0.list(prefix)
    }
    fn delete(&self, key: &str) -> Result<()> {
        self.0.delete(key)
    }
    fn sync(&self) -> Result<()> {
        self.0.sync()
    }
}

pub fn open(url: &RemoteUrl) -> Result<Remote> {
    match url {
        RemoteUrl::File(root) => open_file(root),
        #[cfg(feature = "s3")]
        RemoteUrl::S3 { bucket, prefix } => s3::open(url, bucket, prefix),
        #[cfg(not(feature = "s3"))]
        RemoteUrl::S3 { .. } => bail!("this build of ledger has no S3 support (feature \"s3\")"),
    }
}

fn check_marker_body(body: &[u8]) -> Result<()> {
    if body != REMOTE_MARKER_BODY.as_bytes() {
        bail!(
            "{REMOTE_MARKER} says {:?}: not a ledger remote, or a newer format",
            String::from_utf8_lossy(body).trim()
        );
    }
    Ok(())
}

// ----- file:// -----

fn open_file(root: &Path) -> Result<Remote> {
    if root.exists() && !root.is_dir() {
        bail!("{} is not a directory", root.display());
    }
    let objects: Arc<dyn Backend> = Arc::new(LazyLocal { root: root.join("objects"), inner: std::sync::OnceLock::new() });
    let refs = Box::new(FileRefs { dir: root.join("refs") });
    let mroot = root.to_path_buf();
    let marker = Box::new(move |create: bool| -> Result<bool> {
        let p = mroot.join(REMOTE_MARKER);
        match fs::read(&p) {
            Ok(b) => check_marker_body(&b).map(|_| true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if !create {
                    return Ok(false);
                }
                fs::create_dir_all(&mroot).with_context(|| format!("creating {}", mroot.display()))?;
                write_durable(&mroot, REMOTE_MARKER, REMOTE_MARKER_BODY.as_bytes())?;
                Ok(true)
            }
            Err(e) => Err(e).with_context(|| format!("reading {}", p.display())),
        }
    });
    Ok(Remote::from_parts(RemoteUrl::File(root.to_path_buf()), objects, refs, marker))
}

/// A [`LocalBackend`] created on first use, so opening a remote that does
/// not exist yet (fetch from an empty remote) creates nothing.
struct LazyLocal {
    root: PathBuf,
    inner: std::sync::OnceLock<LocalBackend>,
}

impl LazyLocal {
    fn get(&self) -> Result<&LocalBackend> {
        if let Some(b) = self.inner.get() {
            return Ok(b);
        }
        let b = LocalBackend::new(&self.root)?;
        Ok(self.inner.get_or_init(|| b))
    }
}

impl Backend for LazyLocal {
    fn put(&self, key: &str, bytes: &[u8]) -> Result<bool> {
        self.get()?.put(key, bytes)
    }
    fn get(&self, key: &str) -> Result<Vec<u8>> {
        self.get()?.get(key)
    }
    fn get_range(&self, key: &str, start: u64, len: u64) -> Result<Vec<u8>> {
        self.get()?.get_range(key, start, len)
    }
    fn exists(&self, key: &str) -> Result<bool> {
        Ok(self.root.join(key).exists())
    }
    fn list(&self, prefix: &str) -> Result<Vec<Listed>> {
        if !self.root.exists() {
            return Ok(vec![]);
        }
        self.get()?.list(prefix)
    }
    fn delete(&self, key: &str) -> Result<()> {
        self.get()?.delete(key)
    }
    fn sync(&self) -> Result<()> {
        match self.inner.get() {
            Some(b) => b.sync(),
            None => Ok(()),
        }
    }
}

/// Write `dir/name` atomically and durably: temp file, fsync, rename, fsync dir.
fn write_durable(dir: &Path, name: &str, body: &[u8]) -> Result<()> {
    let tmp = dir.join(format!(".tmp-{name}-{}", std::process::id()));
    {
        let mut f = fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        f.write_all(body)?;
        f.sync_all()?;
    }
    let dest = dir.join(name);
    fs::rename(&tmp, &dest).with_context(|| format!("renaming into {}", dest.display()))?;
    fs::File::open(dir)?.sync_all().with_context(|| format!("syncing {}", dir.display()))?;
    Ok(())
}

/// `file://` refs: one small file per ref, replaced under an exclusive lock.
///
/// Correct on local filesystems and on network filesystems whose `flock` is
/// honoured across clients; **not** across a folder replicated by a sync
/// engine (Dropbox, iCloud), which is one reason PLAT-4 refuses those.
pub struct FileRefs {
    pub dir: PathBuf,
}

impl FileRefs {
    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

impl RefStore for FileRefs {
    fn read(&self, name: &str) -> Result<Option<RemoteRef>> {
        validate_ref_name(name)?;
        match fs::read(self.path(name)) {
            Ok(b) => {
                let commit = decode_ref(&b).with_context(|| format!("remote ref {name}"))?;
                Ok(Some(RemoteRef { commit, token: String::from_utf8_lossy(&b).into_owned() }))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).with_context(|| format!("reading remote ref {name}")),
        }
    }

    fn cas(&self, name: &str, expected: Option<&RemoteRef>, new: ObjectId) -> Result<bool> {
        validate_ref_name(name)?;
        let path = self.path(name);
        let dir = path.parent().expect("ref path has a parent").to_path_buf();
        fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let lock_path = PathBuf::from(format!("{}.lock", path.display()));
        let lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .with_context(|| format!("opening {}", lock_path.display()))?;
        // Released by the kernel if this process dies, so a crash never
        // leaves the ref locked.
        lock.lock().with_context(|| format!("locking {}", lock_path.display()))?;
        let current = self.read(name)?;
        if current.as_ref().map(|r| r.commit) != expected.map(|r| r.commit) {
            return Ok(false);
        }
        let file_name = path.file_name().expect("ref has a file name").to_string_lossy().into_owned();
        write_durable(&dir, &file_name, encode_ref(&new).as_bytes())?;
        drop(lock);
        Ok(true)
    }
}

// ----- s3:// -----

#[cfg(feature = "s3")]
pub mod s3 {
    //! S3-compatible remotes through Apache OpenDAL.
    //!
    //! The [`Backend`] trait is synchronous; each call runs the async OpenDAL
    //! operation to completion on a shared multi-threaded tokio runtime, so
    //! many sync worker threads can have requests in flight at once.
    //!
    //! Configuration (environment): `LEDGER_S3_ENDPOINT` or `AWS_ENDPOINT_URL`,
    //! `AWS_REGION` / `AWS_DEFAULT_REGION` (default `us-east-1`),
    //! `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`.
    //! `LEDGER_S3_VIRTUAL_HOST=1` selects virtual-host-style addressing.

    use super::*;
    use opendal::{ErrorKind, Operator};
    use std::sync::OnceLock;
    use std::time::Duration;

    fn runtime() -> &'static tokio::runtime::Runtime {
        static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
        RT.get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(4)
                .enable_all()
                .thread_name("ledger-s3")
                .build()
                .expect("starting the S3 I/O runtime")
        })
    }

    fn env(names: &[&str]) -> Option<String> {
        names.iter().find_map(|n| std::env::var(n).ok().filter(|v| !v.is_empty()))
    }

    fn operator(bucket: &str, root: &str) -> Result<Operator> {
        opendal::install_default();
        let mut b = opendal::services::S3::default().bucket(bucket).root(root);
        if let Some(e) = env(&["LEDGER_S3_ENDPOINT", "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL"]) {
            b = b.endpoint(&e);
        }
        b = b.region(&env(&["AWS_REGION", "AWS_DEFAULT_REGION"]).unwrap_or_else(|| "us-east-1".into()));
        if let Some(k) = env(&["AWS_ACCESS_KEY_ID"]) {
            b = b.access_key_id(&k);
        }
        if let Some(s) = env(&["AWS_SECRET_ACCESS_KEY"]) {
            b = b.secret_access_key(&s);
        }
        if let Some(t) = env(&["AWS_SESSION_TOKEN"]) {
            b = b.session_token(&t);
        }
        if env(&["LEDGER_S3_VIRTUAL_HOST"]).as_deref() == Some("1") {
            b = b.enable_virtual_host_style();
        }
        let op = Operator::new(b)
            .context("configuring S3")?
            .layer(opendal::layers::TimeoutLayer::new().with_timeout(Duration::from_secs(120)).with_io_timeout(Duration::from_secs(60)));
        Ok(op)
    }

    fn block<T>(f: impl std::future::IntoFuture<Output = opendal::Result<T>>) -> opendal::Result<T> {
        runtime().block_on(f.into_future())
    }

    pub(super) fn open(url: &RemoteUrl, bucket: &str, prefix: &str) -> Result<Remote> {
        let base = if prefix.is_empty() { "/".to_string() } else { format!("/{prefix}/") };
        let objects: Arc<dyn Backend> = Arc::new(S3Backend { op: operator(bucket, &format!("{base}objects/"))? });
        let top = operator(bucket, &base)?;
        let refs = Box::new(S3Refs { op: top.clone() });
        let marker = Box::new(move |create: bool| -> Result<bool> {
            match block(top.read(REMOTE_MARKER)) {
                Ok(b) => check_marker_body(&b.to_vec()).map(|_| true),
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    if !create {
                        return Ok(false);
                    }
                    match block(top.write_with(REMOTE_MARKER, REMOTE_MARKER_BODY.as_bytes().to_vec()).if_not_exists(true)) {
                        Ok(_) => {}
                        // Someone else initialised it first: fine if it's ours.
                        Err(e) if matches!(e.kind(), ErrorKind::ConditionNotMatch | ErrorKind::AlreadyExists) => {}
                        Err(e) => return Err(anyhow!(e)).context("writing the remote marker"),
                    }
                    let body = block(top.read(REMOTE_MARKER)).map_err(|e| anyhow!(e))?;
                    check_marker_body(&body.to_vec())?;
                    S3Refs { op: top.clone() }.probe_conditional_writes()?;
                    Ok(true)
                }
                Err(e) => Err(anyhow!(e)).context("reading the remote marker"),
            }
        });
        Ok(Remote::from_parts(url.clone(), objects, refs, marker))
    }

    pub struct S3Backend {
        op: Operator,
    }

    fn ctx(e: opendal::Error, what: &str, key: &str) -> anyhow::Error {
        anyhow!("{what} {key}: {e}")
    }

    impl Backend for S3Backend {
        fn put(&self, key: &str, bytes: &[u8]) -> Result<bool> {
            // Keys are content addresses, so an overwrite writes identical
            // bytes; callers check existence first to save the upload.
            block(self.op.write(key, bytes.to_vec())).map_err(|e| ctx(e, "uploading", key))?;
            Ok(true)
        }
        fn get(&self, key: &str) -> Result<Vec<u8>> {
            Ok(block(self.op.read(key)).map_err(|e| ctx(e, "downloading", key))?.to_vec())
        }
        fn get_range(&self, key: &str, start: u64, len: u64) -> Result<Vec<u8>> {
            if len == 0 {
                return Ok(vec![]);
            }
            let b = block(self.op.read_with(key).range(start..start + len)).map_err(|e| ctx(e, "downloading", key))?.to_vec();
            if b.len() as u64 != len {
                bail!("short read of {key}: wanted {len} bytes at {start}, got {}", b.len());
            }
            Ok(b)
        }
        fn exists(&self, key: &str) -> Result<bool> {
            block(self.op.exists(key)).map_err(|e| ctx(e, "checking", key))
        }
        fn list(&self, prefix: &str) -> Result<Vec<Listed>> {
            let dir = if prefix.is_empty() { "/".to_string() } else { format!("{}/", prefix.trim_end_matches('/')) };
            let entries = match block(self.op.list_with(&dir).recursive(true)) {
                Ok(e) => e,
                Err(e) if e.kind() == ErrorKind::NotFound => return Ok(vec![]),
                Err(e) => return Err(ctx(e, "listing", &dir)),
            };
            Ok(entries
                .into_iter()
                .filter(|e| e.metadata().is_file())
                .map(|e| Listed {
                    key: e.path().trim_start_matches('/').to_string(),
                    size: e.metadata().content_length(),
                    modified: e.metadata().last_modified().map(Into::into),
                })
                .collect())
        }
        fn delete(&self, key: &str) -> Result<()> {
            block(self.op.delete(key)).map_err(|e| ctx(e, "deleting", key))
        }
        fn sync(&self) -> Result<()> {
            // A PUT that returned success is durable (S3's contract).
            Ok(())
        }
    }

    /// S3 refs: conditional PUT on `refs/<name>`.
    pub struct S3Refs {
        op: Operator,
    }

    impl S3Refs {
        fn key(name: &str) -> String {
            format!("refs/{name}")
        }

        /// Refuse a server that ignores conditional writes: create a probe
        /// key with `If-None-Match: *` twice; the second must be refused.
        pub fn probe_conditional_writes(&self) -> Result<()> {
            let key = format!("refs/.cas-probe-{}", blake3::hash(format!("{:?}{}", std::time::SystemTime::now(), std::process::id()).as_bytes()).to_hex());
            block(self.op.write_with(&key, b"probe".to_vec()).if_not_exists(true)).map_err(|e| anyhow!(e))?;
            let second = block(self.op.write_with(&key, b"probe".to_vec()).if_not_exists(true));
            let _ = block(self.op.delete(&key));
            match second {
                Err(e) if matches!(e.kind(), ErrorKind::ConditionNotMatch | ErrorKind::AlreadyExists) => Ok(()),
                Ok(_) => bail!(
                    "this S3 server ignores conditional writes (If-None-Match), so ledger cannot update refs safely; \
                     use a server that supports them (AWS S3, MinIO, R2, …)"
                ),
                Err(e) => Err(anyhow!(e)).context("probing conditional writes"),
            }
        }
    }

    impl RefStore for S3Refs {
        fn read(&self, name: &str) -> Result<Option<RemoteRef>> {
            validate_ref_name(name)?;
            let key = Self::key(name);
            // Read the ETag *and* the body; a stat followed by a read could
            // pair a new body with an old ETag, so take the ETag from a stat
            // and accept the body only if a second stat agrees.
            loop {
                let m1 = match block(self.op.stat(&key)) {
                    Ok(m) => m,
                    Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
                    Err(e) => return Err(ctx(e, "reading ref", &key)),
                };
                let etag = m1.etag().ok_or_else(|| anyhow!("S3 server returned no ETag for {key}"))?.to_string();
                let body = match block(self.op.read_with(&key).if_match(&etag)) {
                    Ok(b) => b.to_vec(),
                    Err(e) if matches!(e.kind(), ErrorKind::ConditionNotMatch | ErrorKind::NotFound) => continue,
                    Err(e) => return Err(ctx(e, "reading ref", &key)),
                };
                let commit = decode_ref(&body).with_context(|| format!("remote ref {name}"))?;
                return Ok(Some(RemoteRef { commit, token: etag }));
            }
        }

        fn cas(&self, name: &str, expected: Option<&RemoteRef>, new: ObjectId) -> Result<bool> {
            validate_ref_name(name)?;
            let key = Self::key(name);
            let w = self.op.write_with(&key, encode_ref(&new).into_bytes());
            let r = match expected {
                None => block(w.if_not_exists(true)),
                Some(r) => block(w.if_match(&r.token)),
            };
            match r {
                Ok(_) => Ok(true),
                Err(e) if matches!(e.kind(), ErrorKind::ConditionNotMatch | ErrorKind::AlreadyExists) => Ok(false),
                // If-Match on a ref deleted meanwhile.
                Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
                Err(e) => Err(ctx(e, "updating ref", &key)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_urls() {
        assert_eq!(RemoteUrl::parse("file:///tmp/x").unwrap(), RemoteUrl::File("/tmp/x".into()));
        assert_eq!(
            RemoteUrl::parse("s3://b/p/q/").unwrap(),
            RemoteUrl::S3 { bucket: "b".into(), prefix: "p/q".into() }
        );
        assert!(RemoteUrl::parse("file://relative").is_err());
        assert!(RemoteUrl::parse("http://x").is_err());
        assert!(RemoteUrl::parse("s3:///p").is_err());
    }

    #[test]
    fn ref_encoding_roundtrips_and_rejects_garbage() {
        let id = crate::objects::Commit {
            tree: [0; 32],
            parents: vec![],
            author: crate::objects::Author::system(),
            session: None,
            time: "2026-01-01T00:00:00.000Z".into(),
            message: "x".into(),
            meta: vec![],
        }
        .id();
        assert_eq!(decode_ref(encode_ref(&id).as_bytes()).unwrap(), id);
        assert!(decode_ref(b"ledger-ref 1\nk_nope\n").is_err());
        assert!(decode_ref(format!("ledger-ref 2\n{id}\n").as_bytes()).is_err());
        assert!(validate_ref_name("main").is_ok());
        assert!(validate_ref_name("../x").is_err());
        assert!(validate_ref_name("a.lock").is_err());
    }

    #[test]
    fn file_ref_cas_never_overwrites_a_moved_ref() {
        let dir = tempfile::tempdir().unwrap();
        let refs = FileRefs { dir: dir.path().join("refs") };
        let mk = |m: &str| {
            crate::objects::Commit {
                tree: [0; 32],
                parents: vec![],
                author: crate::objects::Author::system(),
                session: None,
                time: "2026-01-01T00:00:00.000Z".into(),
                message: m.into(),
                meta: vec![],
            }
            .id()
        };
        let (a, b, c) = (mk("a"), mk("b"), mk("c"));
        assert!(refs.read("main").unwrap().is_none());
        assert!(refs.cas("main", None, a).unwrap());
        assert!(!refs.cas("main", None, b).unwrap(), "create must fail when the ref exists");
        let ra = refs.read("main").unwrap().unwrap();
        assert!(refs.cas("main", Some(&ra), b).unwrap());
        assert!(!refs.cas("main", Some(&ra), c).unwrap(), "stale expected value must fail");
        assert_eq!(refs.read("main").unwrap().unwrap().commit, b);
    }
}
