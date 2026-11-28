//! Full integrity check and storage statistics.

use crate::id::{Kind, ObjectId};
use crate::objects::EntryKind;
use crate::repo::Repo;
use crate::store::{OutboardCheck, MIN_DELTA_CHUNK};
use anyhow::{bail, Result};
use std::collections::{HashMap, HashSet};
use std::os::unix::fs::MetadataExt;

#[derive(Debug, Default)]
pub struct VerifyReport {
    pub commits: usize,
    pub trees: usize,
    pub manifests: usize,
    pub chunks: usize,
    pub chunk_bytes: u64,
    pub events: usize,
    pub packs: usize,
    pub unreachable: usize,
    /// Chunk outboards checked against their chunk (§3.1).
    pub outboards: usize,
    /// Multi-frame chunks without an outboard (written before outboards existed).
    pub outboards_missing: usize,
}

/// Retained commits: every ref (including remote-tracking refs) back to the
/// retention horizon (§13) or a shallow commit (sync).
pub(crate) fn retained_commits(repo: &Repo) -> Result<Vec<ObjectId>> {
    retained_commits_from(repo, repo.horizon()?)
}

/// [`retained_commits`], as if the horizon were `horizon`.
pub(crate) fn retained_commits_from(repo: &Repo, horizon: Option<ObjectId>) -> Result<Vec<ObjectId>> {
    let shallow = repo.shallow()?;
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut stack: Vec<ObjectId> = repo.meta.refs()?.into_iter().map(|(_, c)| c).collect();
    while let Some(cid) = stack.pop() {
        if !seen.insert(cid) {
            continue;
        }
        out.push(cid);
        if Some(cid) != horizon && !shallow.contains(&cid) {
            stack.extend(repo.read_commit(&cid)?.parent_ids());
        }
    }
    Ok(out)
}

/// Walk every retained object, verify its hash, and check the event log.
///
/// A damaged pack always fails verification, but the walk still runs so the
/// error says whether any snapshot actually lost data: a pack torn by a crash
/// before it was synced holds nothing a snapshot refers to.
pub fn verify(repo: &Repo) -> Result<VerifyReport> {
    let walk = verify_objects(repo);
    let damaged = repo.store.load_errors();
    let Some(first) = damaged.first() else { return walk };
    match walk {
        Ok(r) => bail!(
            "damaged pack: {first} ({} damaged pack(s)); all {} retained snapshots are intact without them",
            damaged.len(),
            r.commits
        ),
        Err(e) => Err(e.context(format!("damaged pack: {first} ({} damaged pack(s))", damaged.len()))),
    }
}

fn verify_objects(repo: &Repo) -> Result<VerifyReport> {
    let mut r = VerifyReport { events: repo.meta.verify_events()?, packs: repo.store.packs().len(), ..Default::default() };
    let mut seen: HashSet<ObjectId> = HashSet::new();
    for cid in retained_commits(repo)? {
        seen.insert(cid);
        let c = repo.read_commit(&cid)?;
        r.commits += 1;
        let mut trees = vec![c.tree_id()];
        while let Some(tid) = trees.pop() {
            if !seen.insert(tid) {
                continue;
            }
            r.trees += 1;
            for e in repo.read_tree(&tid)?.entries {
                match (e.kind, e.object_id()) {
                    (EntryKind::Dir, Some(id)) => trees.push(id),
                    (EntryKind::File, Some(id)) => verify_manifest(repo, &id, &mut seen, &mut r)?,
                    _ => {}
                }
            }
        }
    }
    r.unreachable = repo.store.all_ids()?.into_iter().filter(|id| !seen.contains(id)).count();
    Ok(r)
}

fn verify_manifest(repo: &Repo, id: &ObjectId, seen: &mut HashSet<ObjectId>, r: &mut VerifyReport) -> Result<()> {
    if !seen.insert(*id) {
        return Ok(());
    }
    r.manifests += 1;
    let m = repo.read_manifest(id)?;
    for c in &m.chunks {
        let cid = ObjectId::new(Kind::Chunk, c.hash);
        if seen.insert(cid) {
            // For a delta chunk this decodes and hash-checks the whole chain.
            let (len, outboard) = repo.store.verify_chunk(&cid)?;
            if len != c.len {
                bail!("chunk length mismatch in {id}");
            }
            r.chunks += 1;
            r.chunk_bytes += len;
            match outboard {
                OutboardCheck::Consistent => r.outboards += 1,
                OutboardCheck::Missing => r.outboards_missing += 1,
                OutboardCheck::NotNeeded => {}
            }
            if c.len >= MIN_DELTA_CHUNK {
                // Count the chain's bases as verified (and reachable) without
                // decoding them again. As in GC, stop at a base already seen.
                let mut next = repo.store.peek_chunk(&cid)?.1;
                while let Some(base) = next.filter(|b| seen.insert(*b)) {
                    let (len, b) = repo.store.peek_chunk(&base)?;
                    r.chunks += 1;
                    r.chunk_bytes += len;
                    next = b;
                }
            }
        }
    }
    for child in &m.children {
        verify_manifest(repo, &ObjectId::new(Kind::Manifest, child.hash), seen, r)?;
    }
    Ok(())
}

#[derive(Debug, Default)]
pub struct Stats {
    pub commits: usize,
    /// Size of the latest snapshot.
    pub head_bytes: u64,
    pub head_files: u64,
    /// Sum of the sizes of every retained snapshot (what full copies would cost).
    pub all_snapshots_bytes: u64,
    /// Bytes of stored objects (packs, loose and outboards), after dedup and compression.
    pub stored_bytes: u64,
    pub packs: usize,
    pub loose_objects: usize,
    /// Disk space actually allocated for `.ledger` (includes filesystem block overhead).
    pub allocated_bytes: u64,
}

fn tree_size(repo: &Repo, id: &ObjectId, memo: &mut HashMap<ObjectId, (u64, u64)>) -> Result<(u64, u64)> {
    if let Some(v) = memo.get(id) {
        return Ok(*v);
    }
    let (mut bytes, mut files) = (0, 0);
    for e in repo.read_tree(id)?.entries {
        match e.kind {
            EntryKind::File => {
                bytes += e.size;
                files += 1;
            }
            EntryKind::Dir => {
                let (b, f) = tree_size(repo, &e.object_id().unwrap(), memo)?;
                bytes += b;
                files += f;
            }
            EntryKind::Symlink => {}
        }
    }
    memo.insert(*id, (bytes, files));
    Ok((bytes, files))
}

pub fn stats(repo: &Repo) -> Result<Stats> {
    let mut s = Stats::default();
    let mut memo = HashMap::new();
    let log = repo.log(None, usize::MAX)?;
    for (i, (_, c)) in log.iter().enumerate() {
        let (b, f) = tree_size(repo, &c.tree_id(), &mut memo)?;
        if i == 0 {
            s.head_bytes = b;
            s.head_files = f;
        }
        s.all_snapshots_bytes += b;
    }
    s.commits = log.len();
    let packs = repo.store.packs();
    s.packs = packs.len();
    s.stored_bytes = packs.iter().map(|p| p.size).sum();
    let loose = repo.store.loose()?;
    s.loose_objects = loose.len();
    s.stored_bytes += loose.iter().map(|(_, l)| l.size).sum::<u64>();
    s.stored_bytes += repo.store.outboards()?.iter().map(|(_, l)| l.size).sum::<u64>();
    for e in walkdir::WalkDir::new(repo.ledger_dir()).into_iter().flatten() {
        if let Ok(md) = e.metadata() {
            s.allocated_bytes += md.blocks() * 512;
        }
    }
    Ok(s)
}
