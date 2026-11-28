//! Full integrity check and storage statistics.

use crate::id::{Kind, ObjectId};
use crate::objects::EntryKind;
use crate::repo::Repo;
use crate::store::parse_object_key;
use anyhow::Result;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Default)]
pub struct VerifyReport {
    pub commits: usize,
    pub trees: usize,
    pub manifests: usize,
    pub chunks: usize,
    pub chunk_bytes: u64,
    pub events: usize,
    pub unreachable: usize,
}

/// Walk every object reachable from every ref and verify its hash, plus the event log.
pub fn verify(repo: &Repo) -> Result<VerifyReport> {
    let mut r = VerifyReport { events: repo.meta.verify_events()?, ..Default::default() };
    let mut seen: HashSet<ObjectId> = HashSet::new();
    let mut commits: Vec<ObjectId> = repo.meta.refs()?.into_iter().map(|(_, c)| c).collect();
    while let Some(cid) = commits.pop() {
        if !seen.insert(cid) {
            continue;
        }
        let c = repo.read_commit(&cid)?;
        r.commits += 1;
        commits.extend(c.parent_ids());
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
    let stored = repo.store.backend().list()?;
    r.unreachable = stored.iter().filter_map(|(k, _)| parse_object_key(k)).filter(|id| !seen.contains(id)).count();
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
            let data = repo.store.get_chunk(&cid)?;
            r.chunks += 1;
            r.chunk_bytes += data.len() as u64;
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
    /// Sum of the sizes of every snapshot in history (what full copies would cost).
    pub all_snapshots_bytes: u64,
    /// Bytes actually stored on disk (after dedup and compression).
    pub stored_bytes: u64,
    pub stored_objects: usize,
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
    for (_, size) in repo.store.backend().list()? {
        s.stored_bytes += size;
        s.stored_objects += 1;
    }
    Ok(s)
}
