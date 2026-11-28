//! Choosing delta bases for tensor files (ARCHITECTURE.md §5.4).
//!
//! A tensor-profile file is stored chunk by chunk as XOR deltas against a
//! *base file*, when one can be found. Its chunk at offset `o` (relative to
//! its data origin, see [`tensor_origin`]) uses as base the base file's chunk
//! at the same relative offset; the store then keeps the delta only if it
//! saves enough (`ObjectStore::put_chunk_delta`). The base file is, in order:
//!
//! 1. the previous version of the same path in the parent commit;
//! 2. another file of the parent commit with the same size (fine-tunes keep
//!    their base's architecture, so their size matches to the byte);
//! 3. another file of *this* snapshot with the same size. Such files are
//!    hashed in a second pass, once their base (the first file of the group,
//!    in path order) is stored.
//!
//! Only tensor-profile manifests qualify as bases: their chunks are aligned
//! the same way, and CDC chunks of older `large` manifests are not.

use crate::chunker::{profile_for, tensor_origin, Profile, ORIGIN_PEEK_LEN};
use crate::id::{Kind, ObjectId};
use crate::objects::EntryKind;
use crate::repo::Repo;
use anyhow::Result;
use std::collections::{BTreeMap, HashMap};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

/// The chunks of a base file, by offset relative to its data origin.
pub struct DeltaBase {
    by_offset: HashMap<i64, ObjectId>,
}

impl DeltaBase {
    /// Load a base file from its manifest. None unless it used the tensor profile.
    pub fn load(repo: &Repo, path: &Path, manifest: &ObjectId) -> Result<Option<DeltaBase>> {
        let m = repo.read_manifest(manifest)?;
        if m.profile != Profile::Tensor.name() {
            return Ok(None);
        }
        let chunks = repo.manifest_chunks(manifest)?;
        let Some(first) = chunks.first() else { return Ok(None) };
        let peek = first.len.min(ORIGIN_PEEK_LEN as u64);
        let head = repo.store.get_chunk_range(&ObjectId::new(Kind::Chunk, first.hash), 0, peek)?;
        let origin = tensor_origin(path, &head, m.size) as i64;
        let mut by_offset = HashMap::with_capacity(chunks.len());
        let mut off = 0i64;
        for c in &chunks {
            by_offset.insert(off - origin, ObjectId::new(Kind::Chunk, c.hash));
            off += c.len as i64;
        }
        Ok(Some(DeltaBase { by_offset }))
    }

    /// The base chunk for a chunk starting `rel` bytes from the data origin.
    pub fn chunk_at(&self, rel: i64) -> Option<&ObjectId> {
        self.by_offset.get(&rel)
    }
}

/// Delta bases for the tensor files a snapshot is about to hash.
#[derive(Default)]
pub struct Plan {
    /// Files whose base is in the parent commit.
    pub bases: HashMap<PathBuf, DeltaBase>,
    /// Files whose base is another file of this snapshot: file → base path.
    pub deferred: HashMap<PathBuf, PathBuf>,
}

/// Plan bases for `files` (path, size): tensor-profile files that will be
/// hashed, in path order. `parent` is the parent commit's tree.
pub fn plan(repo: &Repo, parent: Option<ObjectId>, files: &[(PathBuf, u64)]) -> Result<Plan> {
    let mut out = Plan::default();
    // Same-size tensor files of the parent tree, built only if needed: it
    // reads every tree of the parent commit.
    let mut by_size: Option<HashMap<u64, Vec<(PathBuf, ObjectId)>>> = None;
    let mut unresolved: BTreeMap<u64, Vec<&PathBuf>> = BTreeMap::new();
    for (rel, size) in files {
        if let Some(tree) = parent {
            if let Some(m) = repo.lookup(&tree, rel)?.filter(|e| e.kind == EntryKind::File).and_then(|e| e.object_id()) {
                if let Some(b) = DeltaBase::load(repo, rel, &m)? {
                    out.bases.insert(rel.clone(), b);
                    continue;
                }
            }
            if by_size.is_none() {
                by_size = Some(tensor_files_by_size(repo, tree)?);
            }
            if let Some(b) = same_size_base(repo, by_size.as_ref().and_then(|m| m.get(size)), rel)? {
                out.bases.insert(rel.clone(), b);
                continue;
            }
        }
        unresolved.entry(*size).or_default().push(rel);
    }
    for group in unresolved.values() {
        if let [anchor, rest @ ..] = group.as_slice() {
            for rel in rest {
                out.deferred.insert((*rel).clone(), (*anchor).clone());
            }
        }
    }
    Ok(out)
}

/// The first candidate (other than `rel` itself) that loads as a base.
fn same_size_base(repo: &Repo, candidates: Option<&Vec<(PathBuf, ObjectId)>>, rel: &Path) -> Result<Option<DeltaBase>> {
    for (path, m) in candidates.into_iter().flatten() {
        if path != rel {
            if let Some(b) = DeltaBase::load(repo, path, m)? {
                return Ok(Some(b));
            }
        }
    }
    Ok(None)
}

/// Files of `tree` that the tensor profile applies to, by size, in path order.
fn tensor_files_by_size(repo: &Repo, tree: ObjectId) -> Result<HashMap<u64, Vec<(PathBuf, ObjectId)>>> {
    let mut out: HashMap<u64, Vec<(PathBuf, ObjectId)>> = HashMap::new();
    let mut stack = vec![(PathBuf::new(), tree)];
    while let Some((dir, t)) = stack.pop() {
        for e in repo.read_tree(&t)?.entries {
            let path = dir.join(std::ffi::OsStr::from_bytes(&e.name));
            match (e.kind, e.object_id()) {
                (EntryKind::Dir, Some(id)) => stack.push((path, id)),
                (EntryKind::File, Some(id)) if profile_for(&path, e.size) == Profile::Tensor => {
                    out.entry(e.size).or_default().push((path, id))
                }
                _ => {}
            }
        }
    }
    for v in out.values_mut() {
        v.sort();
    }
    Ok(out)
}
