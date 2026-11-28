//! Push, fetch and fast-forward between a repository and a remote
//! (SYNC-1..8; ARCHITECTURE.md §11; protocol in specs/formats.md §10).
//!
//! **Push**: upload every object in the closure of local `main` that the
//! remote lacks (small objects packed into new packs, large ones loose,
//! outboards loose), make them durable, upload the commits last, then CAS
//! the remote ref from the value read at the start. A failed CAS means
//! someone else pushed: the push is refused, nothing is overwritten.
//!
//! **Fetch**: download the closure of the remote ref, verifying every object
//! before it is stored, make it durable, store the commits last, then CAS the
//! remote-tracking ref `remotes/<name>/main`. Never touches the folder or
//! `main`. [`fast_forward`] then moves `main` (and the folder) explicitly.
//!
//! Invariant used for skipping (both directions): *a commit present in a
//! store has its whole closure present in that store*, because commits are
//! always written after the rest of their closure is durable. Trees,
//! manifests and chunks carry no such promise (an interrupted transfer
//! leaves some), so their presence only skips the transfer, never the walk.

use crate::platform::sync_engine_for;
use crate::diff::diff_trees;
use crate::frame::LARGE_FRAME_SIZE;
use crate::id::{Kind, ObjectId};
use crate::objects::{Commit, EntryKind, Manifest, Tree, TreeEntry};
use crate::remote::{self, Remote, RemoteRef, RemoteUrl, SharedBackend};
use crate::repo::{IgnoreRules, Repo, SnapshotOptions, LEDGER_DIR, MAIN_REF, SHALLOW_SETTING};
use crate::restore::apply_changes;
use crate::store::{object_key, outboard_key, ObjectStore, PackWriter, LOOSE_THRESHOLD, MIN_DELTA_CHUNK, PACK_TARGET};
use crate::transfer::{Job, JobDone, ObjState, Pool, RetryPolicy, Status};
use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The remote ref that `main` is pushed to and fetched from.
pub const REMOTE_BRANCH: &str = "main";
/// Status file of the current or last transfer (read by `ledger sync status`).
pub const STATUS_FILE: &str = "sync-status";

/// Coalesce packed objects into one ranged GET when gaps are at most this...
const COALESCE_GAP: u64 = 256 * 1024;
/// ...and the range stays under this.
const COALESCE_MAX: u64 = 8 * 1024 * 1024;
/// Small objects read and verified per parallel batch while building packs.
const PACK_BATCH: usize = 2048;

pub fn tracking_ref(remote: &str) -> String {
    format!("remotes/{remote}/{REMOTE_BRANCH}")
}

pub struct SyncOptions {
    /// Transfers in flight.
    pub jobs: usize,
    pub retry: RetryPolicy,
    /// Override PLAT-4 / SYNC-8.
    pub allow_cloud_folder: bool,
    /// Print progress to stderr.
    pub progress: bool,
    /// Called on push after every object is durable on the remote, right
    /// before the ref compare-and-swap (tests use it to race two pushes).
    pub before_ref_update: Option<Box<dyn Fn() + Send + Sync>>,
}

impl Default for SyncOptions {
    fn default() -> Self {
        Self { jobs: 16, retry: RetryPolicy::default(), allow_cloud_folder: false, progress: false, before_ref_update: None }
    }
}

/// The remote moved, or histories diverged: refused, nothing overwritten (SYNC-2).
#[derive(Debug)]
pub struct Diverged(pub String);

impl std::fmt::Display for Diverged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Diverged {}

/// Some objects could not be transferred; no ref was moved (SYNC-1, SYNC-5).
#[derive(Debug)]
pub struct TransferFailed {
    pub failures: Vec<(String, String)>,
}

impl std::fmt::Display for TransferFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} object(s) could not be transferred, so no ref was moved", self.failures.len())?;
        for (n, why) in self.failures.iter().take(5) {
            write!(f, "\n  {n}: {why}")?;
        }
        if self.failures.len() > 5 {
            write!(f, "\n  … {} more (see `ledger sync status`)", self.failures.len() - 5)?;
        }
        write!(f, "\nEverything that did arrive is kept; run the command again to resume.")
    }
}
impl std::error::Error for TransferFailed {}

// ----- remote configuration (settings `remote.<name>.url`) -----

fn validate_remote_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 64 || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        bail!("invalid remote name {name:?} (letters, digits, - and _)");
    }
    Ok(())
}

/// Refuse to sync a folder (or store, or `file://` bucket) that another sync
/// engine manages (PLAT-4, SYNC-8).
pub fn guard_cloud_folder(repo: &Repo, url: Option<&RemoteUrl>, allow: bool) -> Result<()> {
    if allow {
        return Ok(());
    }
    let mut places = vec![repo.root().to_path_buf(), repo.ledger_dir()];
    if let Some(RemoteUrl::File(p)) = url {
        places.push(p.clone());
    }
    for p in places {
        if let Some(info) = sync_engine_for(&p) {
            bail!(
                "refusing to sync {}: {}. Two sync engines on one folder fight each other (restores get \
                 re-uploaded, conflict copies multiply) and file:// ref locking does not work across a \
                 replicated folder. Move the folder or remote elsewhere, or pass --allow-cloud-folder to override.",
                p.display(),
                info.describe()
            );
        }
    }
    Ok(())
}

pub fn add_remote(repo: &mut Repo, name: &str, url: &str, allow_cloud_folder: bool) -> Result<RemoteUrl> {
    validate_remote_name(name)?;
    let parsed = RemoteUrl::parse(url)?;
    if repo.meta.get_setting(&format!("remote.{name}.url"))?.is_some() {
        bail!("remote {name} already exists");
    }
    if let RemoteUrl::File(p) = &parsed {
        let p = p.canonicalize().unwrap_or_else(|_| p.clone());
        if p.starts_with(repo.root()) {
            bail!("a file:// remote must be outside the folder it syncs ({})", repo.root().display());
        }
    }
    guard_cloud_folder(repo, Some(&parsed), allow_cloud_folder)?;
    repo.meta.set_setting(&format!("remote.{name}.url"), &parsed.to_string())?;
    if allow_cloud_folder {
        repo.meta.set_setting(&format!("remote.{name}.allow_cloud_folder"), "1")?;
    }
    repo.meta.append_event("remote-add", &format!("name={name} url={parsed}"))?;
    Ok(parsed)
}

pub fn remotes(repo: &Repo) -> Result<Vec<(String, String)>> {
    Ok(repo
        .meta
        .settings_with_prefix("remote.")?
        .into_iter()
        .filter_map(|(k, v)| k.strip_prefix("remote.")?.strip_suffix(".url").map(|n| (n.to_string(), v)))
        .collect())
}

pub fn remote_url(repo: &Repo, name: &str) -> Result<RemoteUrl> {
    validate_remote_name(name)?;
    let url = repo
        .meta
        .get_setting(&format!("remote.{name}.url"))?
        .ok_or_else(|| anyhow!("no remote named {name} (add one with `ledger remote add {name} <url>`)"))?;
    RemoteUrl::parse(&url)
}

/// Whether `remote add --allow-cloud-folder` recorded an override.
pub fn remote_allows_cloud(repo: &Repo, name: &str) -> Result<bool> {
    Ok(repo.meta.get_setting(&format!("remote.{name}.allow_cloud_folder"))?.as_deref() == Some("1"))
}

/// Remove a remote's configuration and its remote-tracking ref. The objects
/// stay until `ledger gc` finds them unreferenced.
pub fn remove_remote(repo: &mut Repo, name: &str) -> Result<()> {
    remote_url(repo, name)?;
    repo.meta.delete_setting(&format!("remote.{name}.url"))?;
    repo.meta.delete_setting(&format!("remote.{name}.allow_cloud_folder"))?;
    let t = tracking_ref(name);
    if let Some(c) = repo.meta.get_ref(&t)? {
        repo.meta.delete_ref(&t, c)?;
    }
    repo.meta.append_event("remote-remove", &format!("name={name}"))?;
    Ok(())
}

pub fn open_remote(repo: &Repo, name: &str) -> Result<Remote> {
    remote::open(&remote_url(repo, name)?)
}

fn status_path(repo: &Repo) -> PathBuf {
    repo.ledger_dir().join(STATUS_FILE)
}

/// The status file of the running or last transfer, without taking the
/// repository lock (a push holds it). For `ledger sync status`. Finds the
/// store in the folder or, for an external store (PLAT-1), via the registry.
pub fn read_status(start: &Path) -> Result<String> {
    let start = start.canonicalize()?;
    let bindings = crate::platform::data_dir().map(|d| crate::location::Registry::new(d).entries()).unwrap_or_default();
    for dir in start.ancestors() {
        let inside = dir.join(LEDGER_DIR);
        let d = if inside.is_dir() {
            Some(inside)
        } else {
            bindings.iter().find(|b| b.folder == dir).map(|b| b.store.clone())
        };
        if let Some(d) = d {
            return match std::fs::read_to_string(d.join(STATUS_FILE)) {
                Ok(s) => Ok(s),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok("no transfer has run yet\n".into()),
                Err(e) => Err(e.into()),
            };
        }
    }
    bail!("not inside a ledger repository")
}

// ----- history helpers -----

/// Is `ancestor` reachable from `from` through parents (or equal)? Walks
/// only commit objects present locally (past the horizon too, as long as
/// they are there), stopping at shallow commits.
pub fn is_ancestor(repo: &Repo, ancestor: &ObjectId, from: &ObjectId) -> Result<bool> {
    let shallow = repo.shallow()?;
    let mut stack = vec![*from];
    let mut seen = HashSet::new();
    while let Some(c) = stack.pop() {
        if c == *ancestor {
            return Ok(true);
        }
        if !seen.insert(c) || shallow.contains(&c) || !repo.store.has(&c)? {
            continue;
        }
        stack.extend(repo.read_commit(&c)?.parent_ids());
    }
    Ok(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relation {
    /// Same commit (or both absent).
    Same,
    /// Local has commits the other side lacks; the other is an ancestor.
    Ahead,
    /// The other side has commits local lacks; local is an ancestor (fast-forward possible).
    Behind,
    Diverged,
}

pub fn relation(repo: &Repo, local: Option<ObjectId>, other: Option<ObjectId>) -> Result<Relation> {
    Ok(match (local, other) {
        (a, b) if a == b => Relation::Same,
        (_, None) => Relation::Ahead,
        (None, Some(_)) => Relation::Behind,
        (Some(l), Some(o)) => {
            if is_ancestor(repo, &o, &l)? {
                Relation::Ahead
            } else if is_ancestor(repo, &l, &o)? {
                Relation::Behind
            } else {
                Relation::Diverged
            }
        }
    })
}

// ----- closure walk -----

/// Objects in the closure of a set of commits, minus what is shared with
/// their bases (see [`walk`]).
#[derive(Default)]
struct Closure {
    trees: Vec<ObjectId>,
    manifests: Vec<ObjectId>,
    /// Chunks with their plaintext length (from the manifests).
    chunks: Vec<(ObjectId, u64)>,
}

/// Walk trees and manifests level by level from `roots`: pairs of a tree and
/// an optional *base* tree whose closure is known to be at the destination
/// (or in this same transfer). Entries identical to the base's are skipped,
/// so the work is proportional to what changed. Before reading a level,
/// `ensure` is called with its objects: fetch downloads them there, push has
/// them already. Objects still missing afterwards (failed transfers, already
/// reported) are skipped so the rest of the walk proceeds.
fn walk(store: &ObjectStore, roots: Vec<(ObjectId, Option<ObjectId>)>, ensure: &mut dyn FnMut(&[ObjectId]) -> Result<()>) -> Result<Closure> {
    let mut out = Closure::default();
    let mut seen: HashSet<ObjectId> = HashSet::new();
    let mut manifests: Vec<ObjectId> = Vec::new();
    let mut level = roots;
    while !level.is_empty() {
        level.retain(|(t, b)| Some(*t) != *b && seen.insert(*t));
        let ids: Vec<ObjectId> = level.iter().map(|(t, _)| *t).collect();
        ensure(&ids)?;
        out.trees.extend(&ids);
        let mut next = Vec::new();
        for (t, b) in level {
            if !store.has(&t)? {
                continue;
            }
            let tree = Tree::decode(&store.get_object(&t)?)?;
            let base: HashMap<Vec<u8>, TreeEntry> = match b {
                Some(b) if store.has(&b)? => {
                    Tree::decode(&store.get_object(&b)?)?.entries.into_iter().map(|e| (e.name.clone(), e)).collect()
                }
                _ => HashMap::new(),
            };
            for e in tree.entries {
                let be = base.get(&e.name);
                match (e.kind, e.object_id()) {
                    (EntryKind::Dir, Some(id)) => {
                        let bid = be.filter(|x| x.kind == EntryKind::Dir).and_then(|x| x.object_id());
                        next.push((id, bid));
                    }
                    (EntryKind::File, Some(id)) => {
                        let same = be.is_some_and(|x| x.kind == EntryKind::File && x.object_id() == Some(id));
                        if !same && seen.insert(id) {
                            manifests.push(id);
                        }
                    }
                    _ => {}
                }
            }
        }
        level = next;
    }
    let mut chunk_seen = HashSet::new();
    let mut level = manifests;
    while !level.is_empty() {
        ensure(&level)?;
        out.manifests.extend(&level);
        let mut next = Vec::new();
        for m in level {
            if !store.has(&m)? {
                continue;
            }
            let man = Manifest::decode(&store.get_object(&m)?)?;
            for c in man.chunks {
                let id = ObjectId::new(Kind::Chunk, c.hash);
                if chunk_seen.insert(id) {
                    out.chunks.push((id, c.len));
                }
            }
            for c in man.children {
                let id = ObjectId::new(Kind::Manifest, c.hash);
                if seen.insert(id) {
                    next.push(id);
                }
            }
        }
        level = next;
    }
    Ok(out)
}

// ===== push =====

#[derive(Debug)]
pub struct PushReport {
    pub remote_before: Option<ObjectId>,
    pub pushed: ObjectId,
    pub up_to_date: bool,
    pub commits: usize,
    pub objects_sent: u64,
    pub objects_present: u64,
    pub bytes_sent: u64,
    pub packs_sent: usize,
    pub elapsed: Duration,
}

/// Remote has `id`? Small objects are always packed, so their presence is
/// answered by the remote's pack indexes (read once at open); large ones
/// need a HEAD.
/// The remote's objects as a store, decoding with this repository's keys
/// (an encrypted remote holds sealed, keyed objects: §12.9).
fn remote_store(repo: &Repo, remote: &Remote) -> Result<ObjectStore> {
    let store = ObjectStore::new(Box::new(SharedBackend(remote.objects.clone()))).context("reading the remote's pack indexes")?;
    Ok(match repo.store.keys() {
        Some(k) => store.with_keys(k.clone()),
        None => store,
    })
}

fn remote_has(rstore: &ObjectStore, local: &ObjectStore, id: &ObjectId) -> Result<bool> {
    if rstore.pack_location(id).is_some() {
        return Ok(true);
    }
    if local.pack_location(id).is_some() {
        return Ok(false);
    }
    rstore.backend().exists(&object_key(id))
}

pub fn push(repo: &mut Repo, name: &str, remote: &Remote, opts: &SyncOptions) -> Result<PushReport> {
    let t0 = Instant::now();
    let allow = opts.allow_cloud_folder || remote_allows_cloud(repo, name).unwrap_or(false);
    guard_cloud_folder(repo, Some(&remote.url), allow)?;
    let tip = repo.head()?.ok_or_else(|| anyhow!("nothing to push: no snapshots yet"))?;
    repo.store.sync()?;
    let policy = &opts.retry;
    remote.check_marker(true).context("initialising the remote")?;
    crate::remote_keys::check_compatible(repo, remote, true)?;
    let before = policy.run(|| remote.refs.read(REMOTE_BRANCH)).context("reading the remote ref")?;
    let mut report = PushReport {
        remote_before: before.as_ref().map(|r| r.commit),
        pushed: tip,
        up_to_date: false,
        commits: 0,
        objects_sent: 0,
        objects_present: 0,
        bytes_sent: 0,
        packs_sent: 0,
        elapsed: Duration::ZERO,
    };
    if let Some(r) = &before {
        if r.commit == tip {
            report.up_to_date = true;
            set_tracking(repo, name, tip)?;
            report.elapsed = t0.elapsed();
            return Ok(report);
        }
        if !repo.store.has(&r.commit)? {
            return Err(Diverged(format!(
                "the remote's main is at {}, which this repository doesn't have: someone else pushed. \
                 Run `ledger fetch {name}`, then restore or fast-forward; nothing was overwritten.",
                r.commit.short()
            ))
            .into());
        }
        if !is_ancestor(repo, &r.commit, &tip)? {
            return Err(Diverged(format!(
                "local main ({}) and the remote's main ({}) have diverged; refusing to overwrite the remote. \
                 Merging is not supported: `ledger restore remotes/{name}/main` takes the remote's files \
                 as a new local snapshot (your history is kept).",
                tip.short(),
                r.commit.short()
            ))
            .into());
        }
    }

    let local = &repo.store;
    let rstore = remote_store(repo, remote)?;
    for e in rstore.load_errors() {
        eprintln!("ledger: warning: remote pack unreadable (its objects will be re-sent): {e}");
    }

    // 1. Commits the remote lacks, newest first.
    let horizon = repo.horizon()?;
    let shallow = repo.shallow()?;
    let mut commits: Vec<(ObjectId, Commit)> = Vec::new();
    let mut on_remote: HashSet<ObjectId> = HashSet::new();
    let mut seen = HashSet::new();
    let mut stack = vec![tip];
    while let Some(c) = stack.pop() {
        if !seen.insert(c) {
            continue;
        }
        if policy.run(|| remote_has(&rstore, local, &c))? {
            on_remote.insert(c);
            continue;
        }
        let commit = repo.read_commit(&c)?;
        if Some(c) != horizon && !shallow.contains(&c) {
            for p in commit.parent_ids() {
                if local.has(&p)? {
                    stack.push(p);
                }
            }
        } else if let Some(p) = commit.parent_ids().first() {
            // History ends here locally, but the remote may still hold the
            // parent (kept by our remote-tracking ref): diff against it.
            if local.has(p)? && policy.run(|| remote_has(&rstore, local, p))? {
                on_remote.insert(*p);
            }
        }
        commits.push((c, commit));
    }
    report.commits = commits.len();
    let in_push: HashSet<ObjectId> = commits.iter().map(|(c, _)| *c).collect();
    let mut roots = Vec::new();
    for (_, c) in &commits {
        let base = match c.parent_ids().first() {
            Some(p) if in_push.contains(p) || on_remote.contains(p) => Some(repo.read_commit(p)?.tree_id()),
            _ => None,
        };
        roots.push((c.tree_id(), base));
    }

    // 2. Closure: trees, manifests, chunks, delta bases, outboards.
    let closure = walk(local, roots, &mut |_| Ok(()))?;
    let mut lens: HashMap<ObjectId, u64> = closure.chunks.iter().copied().collect();
    let mut frontier: Vec<ObjectId> = closure.chunks.iter().filter(|(_, l)| *l >= MIN_DELTA_CHUNK).map(|(id, _)| *id).collect();
    while let Some(c) = frontier.pop() {
        if let (_, Some(base)) = local.peek_chunk(&c)? {
            if let std::collections::hash_map::Entry::Vacant(e) = lens.entry(base) {
                e.insert(local.peek_chunk(&base)?.0);
                frontier.push(base);
            }
        }
    }
    let mut objects: Vec<ObjectId> = closure.trees;
    objects.extend(closure.manifests);
    objects.extend(lens.keys().copied());
    let outboard_candidates: Vec<ObjectId> = lens.iter().filter(|(_, l)| **l > LARGE_FRAME_SIZE as u64).map(|(id, _)| *id).collect();

    // 3. Upload everything but the commits.
    let status = Status::new(format!("push {name}"), Some(status_path(repo))).with_progress(opts.progress);
    status.set_phase("uploading objects");
    let mut small: Vec<ObjectId> = Vec::new();
    let mut large: Vec<ObjectId> = Vec::new();
    for id in objects {
        if rstore.pack_location(&id).is_some() {
            status.set(&id.to_string(), ObjState::Present);
        } else if local.pack_location(&id).is_some() {
            small.push(id);
        } else {
            large.push(id);
        }
    }
    let packs_sent = Mutex::new(0usize);
    let remote_objects = &remote.objects;
    Pool::scope(opts.jobs, &status, policy.clone(), |pool| {
        for id in large {
            pool.submit(Job::new(vec![id.to_string()], move || {
                let key = object_key(&id);
                if remote_objects.exists(&key)? {
                    return Ok(JobDone::Present);
                }
                let raw = local.get_raw(&id)?;
                local.verify_raw(&id, &raw).context("local copy failed verification; run `ledger verify`")?;
                remote_objects.put(&key, &raw)?;
                Ok(JobDone::Transferred(raw.len() as u64))
            }));
        }
        for id in outboard_candidates {
            let key = outboard_key(&id);
            if !local.backend().exists(&key).unwrap_or(false) {
                continue;
            }
            pool.submit(Job::new(vec![key.clone()], move || {
                if remote_objects.exists(&key)? {
                    return Ok(JobDone::Present);
                }
                let ob = local.backend().get(&key)?;
                remote_objects.put(&key, &ob)?;
                Ok(JobDone::Transferred(ob.len() as u64))
            }));
        }
        // Small objects: read and verify in parallel batches, pack, and hand
        // each full pack to the pool (bounded, so memory stays bounded).
        let mut pack = PackWriter::default();
        let send = |pack: PackWriter| {
            let names: Vec<String> = pack.ids().iter().map(|i| i.to_string()).collect();
            let (key, bytes) = pack.finish();
            *packs_sent.lock().unwrap() += 1;
            pool.submit_heavy(Job::new(names, move || {
                remote_objects.put(&key, &bytes)?;
                Ok(JobDone::Transferred(bytes.len() as u64))
            }));
        };
        for batch in small.chunks(PACK_BATCH) {
            let read: Vec<(ObjectId, Result<Vec<u8>>)> = batch
                .par_iter()
                .map(|id| {
                    let r = local.get_raw(id).and_then(|raw| {
                        local.verify_raw(id, &raw).context("local copy failed verification; run `ledger verify`")?;
                        Ok(raw)
                    });
                    (*id, r)
                })
                .collect();
            for (id, r) in read {
                match r {
                    Ok(raw) => {
                        status.set(&id.to_string(), ObjState::Queued);
                        pack.add(id, &raw);
                        if pack.len() >= PACK_TARGET {
                            send(std::mem::take(&mut pack));
                        }
                    }
                    Err(e) => status.set(&id.to_string(), ObjState::Failed(format!("{e:#}"))),
                }
            }
        }
        if !pack.is_empty() {
            send(pack);
        }
    });
    let failures = status.failures();
    if !failures.is_empty() {
        status.write_state("failed");
        return Err(TransferFailed { failures }.into());
    }
    status.set_phase("syncing");
    policy.run(|| remote.objects.sync()).context("making uploaded objects durable on the remote")?;

    // 4. Commits last: once one is on the remote, so is its closure.
    status.set_phase("uploading commits");
    if !commits.is_empty() {
        let mut pack = PackWriter::default();
        for (c, _) in commits.iter().rev() {
            let raw = local.get_raw(c)?;
            local.verify_raw(c, &raw)?;
            if raw.len() >= LOOSE_THRESHOLD {
                policy.run(|| remote.objects.put(&object_key(c), &raw))?;
            } else {
                pack.add(*c, &raw);
            }
        }
        if !pack.is_empty() {
            let (key, bytes) = pack.finish();
            policy.run(|| remote.objects.put(&key, &bytes)).context("uploading commits")?;
            status.add_bytes(bytes.len() as u64);
            *packs_sent.lock().unwrap() += 1;
        }
        policy.run(|| remote.objects.sync())?;
    }

    // 5. Compare-and-swap the remote ref (SYNC-1, SYNC-2).
    status.set_phase("updating remote ref");
    if let Some(hook) = &opts.before_ref_update {
        hook();
    }
    let swapped = policy.run(|| remote.refs.cas(REMOTE_BRANCH, before.as_ref(), tip))?;
    if !swapped {
        status.write_state("refused: remote moved");
        let now = remote.refs.read(REMOTE_BRANCH).ok().flatten().map(|r| r.commit.short()).unwrap_or_else(|| "?".into());
        return Err(Diverged(format!(
            "someone else pushed while this push ran (the remote's main is now {now}); refusing to overwrite it. \
             Your objects were uploaded and are kept. Run `ledger fetch {name}` to see what changed."
        ))
        .into());
    }
    set_tracking(repo, name, tip)?;
    let c = status.counts();
    report.objects_sent = c.done;
    report.objects_present = c.present;
    report.bytes_sent = c.bytes;
    report.packs_sent = *packs_sent.lock().unwrap();
    report.elapsed = t0.elapsed();
    status.write_state("finished");
    repo.meta.append_event(
        "push",
        &format!(
            "remote={name} from={} to={tip} commits={} objects={} bytes={}",
            report.remote_before.map(|c| c.to_string()).unwrap_or_else(|| "-".into()),
            report.commits,
            report.objects_sent,
            report.bytes_sent
        ),
    )?;
    Ok(report)
}

fn set_tracking(repo: &mut Repo, name: &str, commit: ObjectId) -> Result<()> {
    let t = tracking_ref(name);
    let cur = repo.meta.get_ref(&t)?;
    if cur != Some(commit) && !repo.meta.cas_ref(&t, cur, commit)? {
        bail!("remote-tracking ref {t} changed unexpectedly");
    }
    Ok(())
}

// ===== fetch =====

#[derive(Debug)]
pub struct FetchReport {
    pub tip: Option<ObjectId>,
    pub previous: Option<ObjectId>,
    pub up_to_date: bool,
    pub commits: usize,
    pub objects_received: u64,
    pub objects_present: u64,
    pub bytes_received: u64,
    pub elapsed: Duration,
}

struct FetchCtx<'r> {
    local: &'r ObjectStore,
    rstore: &'r ObjectStore,
    remote: &'r Remote,
    /// Chunk plaintext lengths (decides whether to look for an outboard).
    lens: Mutex<HashMap<ObjectId, u64>>,
    /// Objects of a coalesced range that failed on their own; retried singly.
    bad: Mutex<Vec<ObjectId>>,
    /// Delta bases learnt from remote header peeks.
    peeks: Mutex<HashMap<ObjectId, (u64, Option<ObjectId>)>>,
}

impl FetchCtx<'_> {
    /// Verify one received object (and its outboard) and store it (SYNC-3).
    fn receive(&self, id: &ObjectId, raw: &[u8]) -> Result<u64> {
        if self.local.has(id)? {
            return Ok(0);
        }
        let len = self.lens.lock().unwrap().get(id).copied().unwrap_or(0);
        let ob = if id.kind() == Kind::Chunk && len > LARGE_FRAME_SIZE as u64 {
            let key = outboard_key(id);
            if self.remote.objects.exists(&key)? { Some(self.remote.objects.get(&key)?) } else { None }
        } else {
            None
        };
        self.local.put_raw_verified(id, raw, ob.as_deref())?;
        Ok(raw.len() as u64 + ob.map_or(0, |o| o.len() as u64))
    }
}

/// Queue downloads of `ids` (those not present locally): loose objects one
/// GET each, packed objects as coalesced ranged GETs.
fn submit_fetch<'a>(pool: &Pool<'a>, ctx: &'a FetchCtx<'a>, status: &Status, ids: &[ObjectId]) -> Result<()> {
    let mut by_pack: HashMap<String, Vec<(u64, u32, ObjectId)>> = HashMap::new();
    for id in ids {
        if ctx.local.has(id)? {
            status.set(&id.to_string(), ObjState::Present);
            continue;
        }
        match ctx.rstore.pack_location(id) {
            Some(l) => by_pack.entry(l.pack).or_default().push((l.offset, l.len, *id)),
            None => submit_single(pool, ctx, *id),
        }
    }
    for (pack, mut entries) in by_pack {
        entries.sort();
        let mut groups: Vec<Vec<(u64, u32, ObjectId)>> = Vec::new();
        for e in entries {
            match groups.last_mut() {
                Some(g) if {
                    let (s, _, _) = g[0];
                    let (lo, ll, _) = *g.last().unwrap();
                    let end = lo + ll as u64;
                    e.0 <= end + COALESCE_GAP && e.0 + e.1 as u64 - s <= COALESCE_MAX
                } => g.push(e),
                _ => groups.push(vec![e]),
            }
        }
        for g in groups {
            let pack = pack.clone();
            let names = g.iter().map(|(_, _, id)| id.to_string()).collect();
            pool.submit(Job::new(names, move || {
                let start = g[0].0;
                let end = g.iter().map(|(o, l, _)| o + *l as u64).max().unwrap();
                let buf = ctx.remote.objects.get_range(&pack, start, end - start)?;
                let mut n = 0;
                for (off, len, id) in &g {
                    let raw = &buf[(off - start) as usize..(off - start) as usize + *len as usize];
                    match ctx.receive(id, raw) {
                        Ok(b) => n += b,
                        // Don't fail the neighbours: retry this one on its own.
                        Err(_) => ctx.bad.lock().unwrap().push(*id),
                    }
                }
                Ok(JobDone::Transferred(n))
            }));
        }
    }
    Ok(())
}

fn submit_single<'a>(pool: &Pool<'a>, ctx: &'a FetchCtx<'a>, id: ObjectId) {
    pool.submit(Job::new(vec![id.to_string()], move || {
        let raw = ctx.rstore.get_raw(&id)?;
        Ok(JobDone::Transferred(ctx.receive(&id, &raw)?))
    }));
}

/// Download `ids`, wait, then retry singly any that failed inside a batch.
fn fetch_level<'a>(pool: &Pool<'a>, ctx: &'a FetchCtx<'a>, status: &Status, ids: &[ObjectId]) -> Result<()> {
    submit_fetch(pool, ctx, status, ids)?;
    pool.wait_idle();
    let bad = std::mem::take(&mut *ctx.bad.lock().unwrap());
    for id in bad {
        status.reopen(&id.to_string());
        submit_single(pool, ctx, id);
    }
    pool.wait_idle();
    Ok(())
}

/// A chunk is usable here: present, and (if it is a delta) so is its chain.
/// GC keeps the bases of live chunks only, so a leftover delta chunk can lack one.
fn local_chunk_complete(local: &ObjectStore, id: &ObjectId, len: u64) -> Result<bool> {
    if !local.has(id)? {
        return Ok(false);
    }
    if len != 0 && len < MIN_DELTA_CHUNK {
        return Ok(true);
    }
    let mut cur = *id;
    for _ in 0..=crate::store::MAX_DELTA_DEPTH {
        match local.peek_chunk(&cur) {
            Ok((_, Some(b))) if local.has(&b)? => cur = b,
            Ok((_, Some(_))) | Err(_) => return Ok(false),
            Ok((_, None)) => return Ok(true),
        }
    }
    Ok(false)
}

pub fn fetch(repo: &mut Repo, name: &str, remote: &Remote, opts: &SyncOptions) -> Result<FetchReport> {
    let t0 = Instant::now();
    let allow = opts.allow_cloud_folder || remote_allows_cloud(repo, name).unwrap_or(false);
    guard_cloud_folder(repo, Some(&remote.url), allow)?;
    let policy = &opts.retry;
    let tref = tracking_ref(name);
    let previous = repo.meta.get_ref(&tref)?;
    let mut report = FetchReport {
        tip: None,
        previous,
        up_to_date: false,
        commits: 0,
        objects_received: 0,
        objects_present: 0,
        bytes_received: 0,
        elapsed: Duration::ZERO,
    };
    if !policy.run(|| remote.check_marker(false))? {
        report.up_to_date = true;
        report.elapsed = t0.elapsed();
        return Ok(report); // an empty remote
    }
    crate::remote_keys::check_compatible(repo, remote, false)?;
    let Some(RemoteRef { commit: tip, .. }) = policy.run(|| remote.refs.read(REMOTE_BRANCH)).context("reading the remote ref")? else {
        report.up_to_date = true;
        report.elapsed = t0.elapsed();
        return Ok(report);
    };
    report.tip = Some(tip);
    repo.store.sync()?;
    // Commits whose closure is complete here. Not just "present": GC can
    // leave a pruned commit object behind in a pack it keeps for other
    // objects, without the rest of its closure.
    let retained: HashSet<ObjectId> = crate::verify::retained_commits(repo)?.into_iter().collect();
    if retained.contains(&tip) {
        report.up_to_date = previous == Some(tip);
        set_tracking(repo, name, tip)?;
        report.elapsed = t0.elapsed();
        return Ok(report);
    }
    let rstore = remote_store(repo, remote)?;
    for e in rstore.load_errors() {
        eprintln!("ledger: warning: remote pack unreadable: {e}");
    }
    let local = &repo.store;
    let status = Status::new(format!("fetch {name}"), Some(status_path(repo))).with_progress(opts.progress);

    // 1. Commits we lack, verified, held in memory until the end.
    status.set_phase("reading commits");
    let remote_has_commit = |c: &ObjectId| -> Result<bool> {
        Ok(rstore.pack_location(c).is_some() || policy.run(|| rstore.backend().exists(&object_key(c)))?)
    };
    let mut commits: Vec<(ObjectId, Vec<u8>, Commit)> = Vec::new();
    let mut new_shallow: Vec<ObjectId> = Vec::new();
    let mut seen = HashSet::new();
    let mut stack = vec![tip];
    while let Some(c) = stack.pop() {
        if !seen.insert(c) || retained.contains(&c) {
            continue;
        }
        if !remote_has_commit(&c)? {
            bail!("the remote's main names commit {c}, which the remote does not hold: the remote is damaged");
        }
        let raw = policy.run(|| rstore.get_raw(&c)).with_context(|| format!("downloading commit {c}"))?;
        let bytes = local.verify_raw(&c, &raw).with_context(|| format!("commit {c} from the remote"))?;
        let commit = Commit::decode(&bytes)?;
        let mut missing_parent = false;
        for p in commit.parent_ids() {
            if retained.contains(&p) {
                continue;
            }
            if remote_has_commit(&p)? {
                stack.push(p);
            } else {
                missing_parent = true; // pruned on the remote (its horizon)
            }
        }
        if missing_parent {
            new_shallow.push(c);
        }
        status.add_bytes(raw.len() as u64);
        commits.push((c, raw, commit));
    }
    report.commits = commits.len();
    let in_fetch: HashSet<ObjectId> = commits.iter().map(|(c, _, _)| *c).collect();
    let mut roots = Vec::new();
    for (_, _, c) in &commits {
        let base = match c.parent_ids().first() {
            Some(p) if retained.contains(p) => Some(repo.read_commit(p)?.tree_id()),
            Some(p) if in_fetch.contains(p) => commits.iter().find(|(id, _, _)| id == p).map(|(_, _, pc)| pc.tree_id()),
            _ => None,
        };
        roots.push((c.tree_id(), base));
    }

    // 2. Trees and manifests level by level, then chunks by delta depth.
    let ctx = FetchCtx {
        local,
        rstore: &rstore,
        remote,
        lens: Mutex::new(HashMap::new()),
        bad: Mutex::new(Vec::new()),
        peeks: Mutex::new(HashMap::new()),
    };
    let walked: Result<()> = Pool::scope(opts.jobs, &status, policy.clone(), |pool| {
        status.set_phase("trees and manifests");
        let closure = walk(local, roots, &mut |ids| fetch_level(pool, &ctx, &status, ids))?;
        let mut need: HashMap<ObjectId, u64> = HashMap::new();
        for (id, len) in &closure.chunks {
            if !local_chunk_complete(local, id, *len)? {
                need.insert(*id, *len);
            }
        }
        // Delta bases: peek the header of every big chunk we need (§3.1 rule 5).
        status.set_phase("delta headers");
        let mut frontier: Vec<ObjectId> = need.iter().filter(|(_, l)| **l >= MIN_DELTA_CHUNK).map(|(id, _)| *id).collect();
        while !frontier.is_empty() {
            for id in frontier.drain(..) {
                let ctx = &ctx;
                pool.submit(Job::new(vec![format!("header of {id}")], move || {
                    let p = ctx.rstore.peek_chunk(&id)?;
                    ctx.peeks.lock().unwrap().insert(id, p);
                    Ok(JobDone::Transferred(crate::frame::HEADER_PEEK_LEN as u64))
                }));
            }
            pool.wait_idle();
            let peeks = ctx.peeks.lock().unwrap().clone();
            for (_, base) in peeks.values() {
                let Some(b) = base else { continue };
                if need.contains_key(b) || local_chunk_complete(local, b, 0)? {
                    continue;
                }
                // A base's own length comes from its header.
                let (len, _) = policy.run(|| rstore.peek_chunk(b))?;
                need.insert(*b, len);
                if len >= MIN_DELTA_CHUNK {
                    frontier.push(*b);
                }
            }
        }
        ctx.lens.lock().unwrap().extend(need.iter().map(|(k, v)| (*k, *v)));
        // Level = hops to a base already local (or none): bases first, so a
        // delta chunk can be verified when it arrives.
        let peeks = ctx.peeks.lock().unwrap().clone();
        let level_of = |mut id: ObjectId| {
            let mut l = 0;
            while let Some((_, Some(b))) = peeks.get(&id) {
                if !need.contains_key(b) || l > crate::store::MAX_DELTA_DEPTH {
                    break;
                }
                l += 1;
                id = *b;
            }
            l
        };
        let mut levels: Vec<Vec<ObjectId>> = Vec::new();
        for id in need.keys() {
            let l = level_of(*id);
            if levels.len() <= l {
                levels.resize(l + 1, Vec::new());
            }
            levels[l].push(*id);
        }
        status.set_phase("chunks");
        for ids in &levels {
            fetch_level(pool, &ctx, &status, ids)?;
        }
        Ok(())
    });
    let failures = status.failures();
    if walked.is_err() || !failures.is_empty() {
        // Keep what arrived (verified) so a rerun resumes from here.
        let _ = local.sync();
        status.write_state("failed");
        walked?;
        return Err(TransferFailed { failures }.into());
    }

    // 3. Durable, then commits, durable, then the tracking ref (SYNC-1).
    status.set_phase("storing commits");
    local.sync()?;
    for (c, raw, _) in &commits {
        local.put_raw_verified(c, raw, None)?;
    }
    local.sync()?;
    if !new_shallow.is_empty() {
        let mut sh = repo.shallow()?;
        sh.extend(new_shallow);
        let v: Vec<String> = sh.iter().map(|c| c.to_string()).collect();
        repo.meta.set_setting(SHALLOW_SETTING, &v.join(" "))?;
    }
    if !repo.meta.cas_ref(&tref, previous, tip)? {
        bail!("remote-tracking ref {tref} changed during fetch");
    }
    let c = status.counts();
    report.objects_received = c.done;
    report.objects_present = c.present;
    report.bytes_received = c.bytes;
    report.elapsed = t0.elapsed();
    status.write_state("finished");
    repo.meta.append_event(
        "fetch",
        &format!(
            "remote={name} from={} to={tip} commits={} objects={} bytes={}",
            previous.map(|c| c.to_string()).unwrap_or_else(|| "-".into()),
            report.commits,
            report.objects_received,
            report.bytes_received
        ),
    )?;
    Ok(report)
}

// ===== fast-forward =====

#[derive(Debug)]
pub struct FastForward {
    pub from: Option<ObjectId>,
    pub to: ObjectId,
    pub applied: usize,
    pub verified: bool,
}

/// Move `main` to `remotes/<name>/main` when `main` is an ancestor of it,
/// updating the folder to match. Explicit (never done by fetch, SYNC-6) and
/// refused unless the folder matches `main` exactly, so nothing unsnapshotted
/// can be lost (DUR-4: the pre-state is already committed).
pub fn fast_forward(repo: &mut Repo, name: &str) -> Result<FastForward> {
    let tref = tracking_ref(name);
    let target = repo.meta.get_ref(&tref)?.ok_or_else(|| anyhow!("nothing fetched from {name} yet: run `ledger fetch {name}`"))?;
    let head = repo.head()?;
    if head == Some(target) {
        return Ok(FastForward { from: head, to: target, applied: 0, verified: true });
    }
    // A main whose snapshot is empty (e.g. `ledger init` in a new folder
    // before the first fetch) holds nothing to lose, so it may be replaced.
    let head_empty = match head {
        Some(h) => repo.read_tree(&repo.read_commit(&h)?.tree_id())?.entries.is_empty(),
        None => true,
    };
    if let Some(h) = head.filter(|_| !head_empty) {
        if !is_ancestor(repo, &h, &target)? {
            return Err(Diverged(format!(
                "cannot fast-forward: local main ({}) is not an ancestor of {tref} ({}). \
                 `ledger restore {tref}` takes those files as a new snapshot instead (local history is kept).",
                h.short(),
                target.short()
            ))
            .into());
        }
    }
    let probe = repo.snapshot(&SnapshotOptions::probe())?;
    let head_tree = match head {
        Some(h) => Some(repo.read_commit(&h)?.tree_id()),
        None => None,
    };
    let clean = match head_tree {
        Some(t) => t == probe.tree,
        None => false,
    } || (head_empty && repo.read_tree(&probe.tree)?.entries.is_empty());
    if !clean || !probe.skipped.is_empty() {
        bail!(
            "the folder has changes that are not in a snapshot; refusing to fast-forward over them. \
             Run `ledger snapshot` first (main then diverges from {tref}; use `ledger restore {tref}`)."
        );
    }
    let target_tree = repo.read_commit(&target)?.tree_id();
    let rules = IgnoreRules::load(repo.root())?;
    let changes: Vec<_> = diff_trees(repo, Some(probe.tree), Some(target_tree))?
        .into_iter()
        .filter(|c| {
            let dir = [&c.new, &c.old].iter().any(|e| e.as_ref().is_some_and(|e| e.kind == EntryKind::Dir));
            !rules.is_ignored(&c.path, dir)
        })
        .collect();
    let applied = apply_changes(repo, &changes).with_context(|| {
        format!("fast-forward stopped midway; `ledger restore {}` puts the folder back", head.map(|h| h.short()).unwrap_or_default())
    })?;
    if !repo.meta.cas_ref(MAIN_REF, head, target)? {
        bail!("main moved during fast-forward");
    }
    let post = repo.snapshot(&SnapshotOptions::probe())?;
    let verified = post.tree == target_tree;
    repo.meta.append_event(
        "fast-forward",
        &format!(
            "remote={name} from={} to={target} applied={applied} verified={verified}",
            head.map(|c| c.to_string()).unwrap_or_else(|| "-".into())
        ),
    )?;
    Ok(FastForward { from: head, to: target, applied, verified })
}
