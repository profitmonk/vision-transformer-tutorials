//! Retention and garbage collection (ARCHITECTURE.md §13).
//!
//! 1. **Retention** picks a *horizon*: the oldest commit to keep. History before
//!    it is pruned. Commits are never rewritten; the horizon is recorded in the
//!    metadata store and `log` stops there.
//! 2. **Mark** everything reachable from retained commits, including the
//!    bases of delta chunks.
//! 3. **Sweep**: delete unmarked loose objects and the outboards of unmarked
//!    chunks, delete packs with no live objects, and compact packs that are
//!    mostly garbage. Compaction writes and
//!    syncs the new pack *before* deleting the old one, so a crash at any point
//!    loses nothing that is still referenced.

use crate::id::{Kind, ObjectId};
use crate::meta::SessionStatus;
use crate::objects::EntryKind;
use crate::repo::Repo;
use crate::store::MIN_DELTA_CHUNK;
use crate::verify::retained_commits_from;
use anyhow::Result;
use std::collections::HashSet;
use std::time::{Duration, SystemTime};

#[derive(Clone, Debug)]
pub struct GcOptions {
    /// Prune snapshots older than this many days. None = keep all history.
    pub keep_days: Option<f64>,
    /// Always keep at least this many recent snapshots.
    pub keep_min: usize,
    /// Never delete objects or packs written more recently than this.
    pub grace: Duration,
    /// Compact packs whose live share is below this fraction.
    pub compact_below: f64,
    pub dry_run: bool,
}

impl Default for GcOptions {
    fn default() -> Self {
        Self { keep_days: None, keep_min: 10, grace: Duration::from_secs(600), compact_below: 0.5, dry_run: false }
    }
}

#[derive(Debug, Default)]
pub struct GcReport {
    pub new_horizon: Option<ObjectId>,
    pub commits_kept: usize,
    pub commits_pruned: usize,
    pub sessions_expired: usize,
    pub live_objects: usize,
    pub loose_deleted: usize,
    pub outboards_deleted: usize,
    pub packs_deleted: usize,
    pub packs_compacted: usize,
    pub objects_moved: usize,
    pub bytes_freed: u64,
}

fn age(t: Option<SystemTime>) -> Duration {
    t.and_then(|t| SystemTime::now().duration_since(t).ok()).unwrap_or(Duration::MAX)
}

/// Every object reachable from retained commits.
pub fn mark(repo: &Repo) -> Result<HashSet<ObjectId>> {
    mark_with_horizon(repo, repo.horizon()?)
}

/// [`mark`], as if the horizon were `horizon`.
fn mark_with_horizon(repo: &Repo, horizon: Option<ObjectId>) -> Result<HashSet<ObjectId>> {
    let mut live = HashSet::new();
    for cid in retained_commits_from(repo, horizon)? {
        live.insert(cid);
        let mut trees = vec![repo.read_commit(&cid)?.tree_id()];
        while let Some(t) = trees.pop() {
            // Subtree skipping: an already-marked tree's contents are marked too.
            if !live.insert(t) {
                continue;
            }
            for e in repo.read_tree(&t)?.entries {
                match (e.kind, e.object_id()) {
                    (EntryKind::Dir, Some(id)) => trees.push(id),
                    (EntryKind::File, Some(id)) => mark_manifest(repo, id, &mut live)?,
                    _ => {}
                }
            }
        }
    }
    Ok(live)
}

fn mark_manifest(repo: &Repo, id: ObjectId, live: &mut HashSet<ObjectId>) -> Result<()> {
    if !live.insert(id) {
        return Ok(());
    }
    let m = repo.read_manifest(&id)?;
    for c in &m.chunks {
        let cid = ObjectId::new(Kind::Chunk, c.hash);
        if live.insert(cid) && c.len >= MIN_DELTA_CHUNK {
            mark_delta_bases(repo, cid, live)?;
        }
    }
    for c in m.children {
        mark_manifest(repo, ObjectId::new(Kind::Manifest, c.hash), live)?;
    }
    Ok(())
}

/// Mark the delta chain under a chunk (§5.4). Only chunks of at least
/// MIN_DELTA_CHUNK can be deltas, so smaller ones are never peeked at. A base
/// that is already live had its own chain marked when it became live (or is
/// too small to have one), so the walk stops there.
fn mark_delta_bases(repo: &Repo, chunk: ObjectId, live: &mut HashSet<ObjectId>) -> Result<()> {
    let mut next = repo.store.peek_chunk(&chunk)?.1;
    while let Some(base) = next {
        if !live.insert(base) {
            break;
        }
        next = repo.store.peek_chunk(&base)?.1;
    }
    Ok(())
}

/// Choose the new horizon from the retention policy. Returns None if nothing
/// should be pruned.
fn choose_horizon(repo: &Repo, opts: &GcOptions) -> Result<Option<(ObjectId, usize, usize)>> {
    let Some(days) = opts.keep_days else { return Ok(None) };
    let chain = repo.log(None, usize::MAX)?; // newest first, already bounded by any old horizon
    if chain.is_empty() {
        return Ok(None);
    }
    let cutoff = SystemTime::now() - Duration::from_secs_f64(days * 86_400.0);
    // Index of the oldest commit we must keep.
    let mut keep = opts.keep_min.max(1).min(chain.len()) - 1;
    for (i, (_, c)) in chain.iter().enumerate() {
        let t = humantime::parse_rfc3339(&c.time).unwrap_or(SystemTime::UNIX_EPOCH);
        if t >= cutoff {
            keep = keep.max(i);
        }
    }
    // Sessions still under review must stay undoable.
    for s in repo.meta.sessions()? {
        if matches!(s.status, SessionStatus::Running | SessionStatus::Review) {
            if let Some(i) = chain.iter().position(|(id, _)| *id == s.start) {
                keep = keep.max(i);
            }
        }
    }
    if keep + 1 >= chain.len() {
        return Ok(None);
    }
    Ok(Some((chain[keep].0, keep + 1, chain.len() - keep - 1)))
}

pub fn gc(repo: &mut Repo, opts: &GcOptions) -> Result<GcReport> {
    let mut r = GcReport::default();
    repo.store.sync()?;

    // 1. Retention.
    let old_horizon = repo.horizon()?;
    if let Some((h, kept, pruned)) = choose_horizon(repo, opts)? {
        r.new_horizon = Some(h);
        r.commits_kept = kept;
        r.commits_pruned = pruned;
        if !opts.dry_run {
            repo.meta.set_setting("horizon", &h.to_string())?;
        }
    } else {
        r.commits_kept = repo.log(None, usize::MAX)?.len();
    }

    // 2. Mark (with the new horizon, even in a dry run). A dry run must not
    //    store the proposed horizon, not even transiently: a crash would make
    //    its pruning permanent (formal/tla/Gc.tla, GC-3).
    let live = mark_with_horizon(repo, r.new_horizon.or(old_horizon))?;
    r.live_objects = live.len();

    // Sessions whose start was pruned can no longer be undone.
    let retained: HashSet<ObjectId> = live.iter().filter(|id| id.kind() == Kind::Commit).copied().collect();
    for s in repo.meta.sessions()? {
        if !retained.contains(&s.start) && s.status != SessionStatus::Expired {
            r.sessions_expired += 1;
            if !opts.dry_run {
                repo.meta.set_session_status(s.id, SessionStatus::Expired)?;
            }
        }
    }

    // Scan-cache entries may name manifests no retained commit uses (written by
    // `status` probes, or by a snapshot that crashed before moving the ref).
    // A snapshot trusts a cached manifest that is present without checking its
    // chunks, so drop such entries (durably) before deleting anything: the
    // manifest's pack may survive while its chunks go (formal/tla/Gc.tla, DUR-2).
    if !opts.dry_run {
        let stale: Vec<Vec<u8>> = repo
            .meta
            .load_scan_cache()?
            .into_iter()
            .filter(|(_, e)| !live.contains(&ObjectId::new(Kind::Manifest, e.manifest)))
            .map(|(path, _)| path)
            .collect();
        if !stale.is_empty() {
            repo.meta.update_scan_cache(&[], &stale)?;
        }
    }

    // 3a. Loose objects.
    for (id, l) in repo.store.loose()? {
        if !live.contains(&id) && age(l.modified) >= opts.grace {
            r.loose_deleted += 1;
            r.bytes_freed += l.size;
            if !opts.dry_run {
                repo.store.delete_loose(&id)?;
            }
        }
    }

    // 3b. Outboards (§3.1) live exactly as long as their chunk, packed or loose.
    for (id, l) in repo.store.outboards()? {
        if !live.contains(&id) && age(l.modified) >= opts.grace {
            r.outboards_deleted += 1;
            r.bytes_freed += l.size;
            if !opts.dry_run {
                repo.store.delete_outboard(&id)?;
            }
        }
    }

    // 3c. Packs: delete empty ones, compact sparse ones.
    let mut to_delete = Vec::new();
    for p in repo.store.packs() {
        if age(p.modified) < opts.grace {
            continue;
        }
        let live_entries: Vec<&(ObjectId, u64, u32)> = p.entries.iter().filter(|(id, _, _)| live.contains(id)).collect();
        let live_bytes: u64 = live_entries.iter().map(|(_, _, len)| *len as u64).sum();
        if live_entries.is_empty() {
            r.packs_deleted += 1;
            r.bytes_freed += p.size;
            to_delete.push(p.key.clone());
        } else if live_entries.len() < p.entries.len() && (live_bytes as f64) < opts.compact_below * p.size as f64 {
            // (A pack with no garbage is never compacted: rewriting it frees
            // nothing, and a compacted pack would come out byte-identical, under
            // the same key, which the loop below would then delete.)
            r.packs_compacted += 1;
            r.objects_moved += live_entries.len();
            r.bytes_freed += p.size - live_bytes;
            if !opts.dry_run {
                let ids: Vec<ObjectId> = live_entries.iter().map(|(id, _, _)| *id).collect();
                repo.store.repack(&ids)?;
            }
            to_delete.push(p.key.clone());
        }
    }
    if !opts.dry_run {
        // The compacted copies must be durable before any old pack goes away.
        repo.store.sync()?;
        for key in &to_delete {
            // Never delete the only stored copy of a live object.
            if repo.store.pack_holds_only_copy(key, &live) {
                continue;
            }
            repo.store.delete_pack(key)?;
        }
        repo.meta.append_event(
            "gc",
            &format!(
                "horizon={} pruned_commits={} loose_deleted={} packs_deleted={} packs_compacted={} bytes_freed={}",
                r.new_horizon.or(old_horizon).map(|h| h.to_string()).unwrap_or_else(|| "-".into()),
                r.commits_pruned,
                r.loose_deleted,
                r.packs_deleted,
                r.packs_compacted,
                r.bytes_freed
            ),
        )?;
    }
    Ok(r)
}
