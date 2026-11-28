//! Search for ledger repositories (ARCHITECTURE.md §10, REQUIREMENTS.md §14).
//!
//! ```text
//! retained commits ─▶ trees ─▶ manifests not yet indexed
//!     ─▶ read content from the object store (never the working folder)
//!     ─▶ Extractor (text) ─▶ passages ─▶ FTS5 rows + quantized embeddings
//!        keyed by manifest hash in .ledger/index.db
//! query ─▶ tree of the commit asked for (default HEAD) gives path → manifest
//!     ─▶ BM25 (FTS5) ∪ vector similarity, fused by reciprocal rank
//!     ─▶ snippets read back from the object store
//! ```
//!
//! The index is derived data: it is never read by snapshot, restore or
//! verify, and deleting `index.db` only costs a rebuild (SRCH-1). Indexing
//! is a separate command that opens the repository without its lock, so a
//! snapshot is never delayed or failed by it (SRCH-2).

pub mod content;
pub mod db;
pub mod embed;
pub mod extract;
pub mod search;

use anyhow::{bail, Result};
use db::{binarize, quantize_i8, IndexDb, INDEX_FILE};
use embed::Embedder;
use extract::{chunk, Extractor, Skip, TextExtractor, SNIFF_LEN};
use ledger_core::id::{Kind, ObjectId};
use ledger_core::objects::EntryKind;
use ledger_core::repo::{IgnoreRules, Repo};
use ledger_core::store::ObjectStore;
use rayon::prelude::*;
use rusqlite::params;
use std::collections::{HashMap, HashSet};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub fn index_path(repo: &Repo) -> PathBuf {
    repo.ledger_dir().join(INDEX_FILE)
}

/// SRCH-5: the index holds extracted terms and embeddings of file content,
/// so for an encrypted repository it must itself be encrypted. That is not
/// implemented yet; until it is, indexing and search refuse to run on a
/// repository that is marked encrypted (meta setting `encryption`, or a key
/// file under `.ledger/`). The encryption work should make this check call
/// its own "is encrypted" predicate, and either encrypt `index.db` (e.g.
/// SQLCipher, or page-level AEAD with a key derived from the repository
/// key) or keep it refused. The sync layer must never upload `index.db`.
pub fn check_not_encrypted(repo: &Repo) -> Result<()> {
    let marked = repo.meta.get_setting("encryption")?.is_some_and(|v| !v.is_empty() && v != "none");
    let keyfile = ["keys", "keys.json", "keyring", "key"].iter().any(|f| repo.ledger_dir().join(f).exists());
    if marked || keyfile {
        bail!(
            "this repository is encrypted; a search index would store its content's terms and embeddings \
             in plaintext, and encrypted indexes are not implemented yet (SRCH-5), so search is disabled"
        );
    }
    Ok(())
}

/// Commits reachable from refs, stopping at the retention horizon.
pub fn retained_commits(repo: &Repo) -> Result<HashSet<ObjectId>> {
    let horizon = repo.horizon()?;
    let mut seen = HashSet::new();
    let mut stack: Vec<ObjectId> = repo.meta.refs()?.into_iter().map(|(_, c)| c).collect();
    while let Some(c) = stack.pop() {
        if seen.insert(c) && Some(c) != horizon {
            stack.extend(repo.read_commit(&c)?.parent_ids());
        }
    }
    Ok(seen)
}

/// A file in a commit's tree.
#[derive(Clone, Debug)]
pub struct FileRef {
    pub path: PathBuf,
    pub manifest: ObjectId,
    pub size: u64,
}

/// Every file in `tree`, minus paths excluded by `.ledgerignore` (SRCH-5).
/// Trees are already free of ignored paths, since snapshot never records
/// them; filtering again with the current rules also hides files that were
/// snapshotted before the user added a rule for them.
pub fn files_in_tree(repo: &Repo, tree: &ObjectId, ignore: Option<&IgnoreRules>) -> Result<Vec<FileRef>> {
    let mut out = Vec::new();
    let mut stack = vec![(PathBuf::new(), *tree)];
    while let Some((prefix, t)) = stack.pop() {
        for e in repo.read_tree(&t)?.entries {
            let path = prefix.join(std::ffi::OsStr::from_bytes(&e.name));
            let is_dir = e.kind == EntryKind::Dir;
            if ignore.is_some_and(|i| i.is_ignored(&path, is_dir)) {
                continue;
            }
            match (e.kind, e.object_id()) {
                (EntryKind::Dir, Some(id)) => stack.push((path, id)),
                (EntryKind::File, Some(id)) => out.push(FileRef { path, manifest: id, size: e.size }),
                _ => {}
            }
        }
    }
    Ok(out)
}

/// Unique manifests under the given commits, with one path each (used as a
/// file-type hint). Shared subtrees are walked once.
fn manifests_under(repo: &Repo, commits: &[ObjectId], ignore: &IgnoreRules) -> Result<HashMap<ObjectId, (PathBuf, u64)>> {
    let mut seen_trees = HashSet::new();
    let mut out = HashMap::new();
    for c in commits {
        let mut stack = vec![(PathBuf::new(), repo.read_commit(c)?.tree_id())];
        while let Some((prefix, t)) = stack.pop() {
            if !seen_trees.insert((prefix.clone(), t)) {
                continue;
            }
            for e in repo.read_tree(&t)?.entries {
                let path = prefix.join(std::ffi::OsStr::from_bytes(&e.name));
                if ignore.is_ignored(&path, e.kind == EntryKind::Dir) {
                    continue;
                }
                match (e.kind, e.object_id()) {
                    (EntryKind::Dir, Some(id)) => stack.push((path, id)),
                    (EntryKind::File, Some(id)) => {
                        out.entry(id).or_insert((path, e.size));
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Debug)]
pub struct IndexOptions {
    /// Index only this commit's files (default: every retained commit).
    pub commit: Option<ObjectId>,
    /// Files larger than this are recorded as `too_large` and not read.
    pub max_file_bytes: u64,
    pub passage_bytes: usize,
    pub overlap_bytes: usize,
    /// Stop after this long (the rest is picked up by the next run).
    pub time_limit: Option<Duration>,
    /// Also store int8 vectors (512 B/passage at 512 dims) for exact
    /// re-ranking. Off by default: sign bits alone (64 B) re-ranked against
    /// the float query lose little quality and keep the index ~8x smaller.
    pub int8_vectors: bool,
}

impl Default for IndexOptions {
    fn default() -> Self {
        Self { commit: None, max_file_bytes: 4 << 20, passage_bytes: 1536, overlap_bytes: 192, time_limit: None, int8_vectors: false }
    }
}

#[derive(Debug, Default)]
pub struct IndexReport {
    /// Unique file contents in scope.
    pub contents: usize,
    pub already_indexed: usize,
    pub indexed_text: usize,
    pub skipped: HashMap<&'static str, usize>,
    pub errors: Vec<(PathBuf, String)>,
    pub passages: usize,
    pub bytes_read: u64,
    pub text_bytes: u64,
    pub incomplete: bool,
    pub elapsed: Duration,
}

/// Sign bits, int8 scale, int8 values.
type QuantVec = (Vec<u8>, f32, Vec<u8>);

enum Outcome {
    Text { encoding: extract::Encoding, passages: Vec<(extract::Passage, String, Option<QuantVec>)> },
    Skipped(Skip),
    Error(String),
}

struct Processed {
    manifest: ObjectId,
    size: u64,
    bytes_read: u64,
    outcome: Outcome,
}

fn process(
    store: &ObjectStore,
    x: &dyn Extractor,
    emb: Option<&dyn Embedder>,
    opts: &IndexOptions,
    manifest: ObjectId,
    path: &Path,
    size: u64,
) -> Processed {
    let mut p = Processed { manifest, size, bytes_read: 0, outcome: Outcome::Skipped(Skip::Empty) };
    if size == 0 {
        return p;
    }
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let run = || -> Result<Outcome> {
        let head = content::read_range(store, &manifest, 0, SNIFF_LEN as u64)?;
        if let Err(s) = x.sniff(&name, &head) {
            return Ok(Outcome::Skipped(s));
        }
        if size > opts.max_file_bytes {
            return Ok(Outcome::Skipped(Skip::TooLarge));
        }
        let bytes = content::read_all(store, &manifest)?;
        let (text, encoding) = match x.extract(&bytes) {
            Ok(t) => t,
            Err(s) => return Ok(Outcome::Skipped(s)),
        };
        let passages = chunk(&text, opts.passage_bytes, opts.overlap_bytes)
            .into_iter()
            .map(|ps| {
                let t = text[ps.start..ps.end].to_string();
                let v = emb.map(|e| {
                    let v = e.embed(&t);
                    let (scale, q) = if opts.int8_vectors { quantize_i8(&v) } else { (0.0, vec![]) };
                    (binarize(&v), scale, q)
                });
                (ps, t, v)
            })
            .collect();
        Ok(Outcome::Text { encoding, passages })
    };
    p.outcome = match run() {
        Ok(o) => o,
        Err(e) => Outcome::Error(format!("{e:#}")),
    };
    if !matches!(p.outcome, Outcome::Skipped(Skip::Media | Skip::Binary)) {
        p.bytes_read = size;
    }
    p
}

fn write_batch(db: &mut IndexDb, batch: Vec<Processed>, emb: Option<&dyn Embedder>, extractor: &str, r: &mut IndexReport) -> Result<()> {
    let tx = db.conn.transaction()?;
    for p in batch {
        r.bytes_read += p.bytes_read;
        let (status, encoding, passages) = match p.outcome {
            Outcome::Error(e) => {
                r.errors.push((PathBuf::from(p.manifest.to_string()), e));
                continue;
            }
            Outcome::Skipped(s) => {
                *r.skipped.entry(s.as_str()).or_default() += 1;
                (s.as_str(), None, vec![])
            }
            Outcome::Text { encoding, passages } => {
                r.indexed_text += 1;
                ("text", Some(encoding.as_str()), passages)
            }
        };
        let hash = p.manifest.hash().to_vec();
        let old: Option<i64> = tx.query_row("SELECT id FROM docs WHERE manifest=?1", [&hash], |r| r.get(0)).ok();
        if let Some(id) = old {
            tx.execute("DELETE FROM fts WHERE rowid IN (SELECT id FROM passages WHERE doc=?1)", [id])?;
            tx.execute("DELETE FROM vec_q8 WHERE id IN (SELECT id FROM passages WHERE doc=?1)", [id])?;
            tx.execute("DELETE FROM vec_bin WHERE doc=?1", [id])?;
            tx.execute("DELETE FROM passages WHERE doc=?1", [id])?;
            tx.execute("DELETE FROM docs WHERE id=?1", [id])?;
        }
        let has_vec = passages.iter().all(|(_, _, v)| v.is_some());
        tx.execute(
            "INSERT INTO docs(manifest,size,status,encoding,passages,extractor,embedder) VALUES(?1,?2,?3,?4,?5,?6,?7)",
            params![
                hash,
                p.size as i64,
                status,
                encoding,
                passages.len() as i64,
                extractor,
                if status == "text" && has_vec { emb.map(|e| e.id()) } else { None }
            ],
        )?;
        let doc = tx.last_insert_rowid();
        let mut ins_p = tx.prepare_cached("INSERT INTO passages(doc,start,len,line) VALUES(?1,?2,?3,?4)")?;
        let mut ins_f = tx.prepare_cached("INSERT INTO fts(rowid,text) VALUES(?1,?2)")?;
        let mut ins_b = tx.prepare_cached("INSERT INTO vec_bin(id,doc,bits) VALUES(?1,?2,?3)")?;
        let mut ins_q = tx.prepare_cached("INSERT INTO vec_q8(id,scale,q) VALUES(?1,?2,?3)")?;
        for (ps, text, v) in passages {
            ins_p.execute(params![doc, ps.start as i64, (ps.end - ps.start) as i64, ps.line as i64])?;
            let pid = tx.last_insert_rowid();
            ins_f.execute(params![pid, text])?;
            r.passages += 1;
            r.text_bytes += text.len() as u64;
            if let Some((bits, scale, q)) = v {
                ins_b.execute(params![pid, doc, bits])?;
                if !q.is_empty() {
                    ins_q.execute(params![pid, scale as f64, q])?;
                }
            }
        }
    }
    tx.commit()?;
    Ok(())
}

/// Index every retained commit (or one commit): only contents not yet in
/// the index are read. Safe to interrupt at any point; each batch commits.
pub fn index(repo: &Repo, db: &mut IndexDb, emb: Option<&dyn Embedder>, opts: &IndexOptions) -> Result<IndexReport> {
    check_not_encrypted(repo)?;
    let t0 = Instant::now();
    let mut r = IndexReport::default();
    if let Some(e) = emb {
        match db.get("embedder")? {
            Some(old) if old != e.id() => {
                eprintln!("ledger: embedding model changed ({old} → {}); re-embedding everything", e.id());
                db.drop_vectors()?;
                db.set("embedder", &e.id())?;
            }
            Some(_) => {}
            None => db.set("embedder", &e.id())?,
        }
    }
    let commits: Vec<ObjectId> = match opts.commit {
        Some(c) => vec![c],
        None => retained_commits(repo)?.into_iter().collect(),
    };
    let ignore = IgnoreRules::load(repo.root())?;
    let all = manifests_under(repo, &commits, &ignore)?;
    r.contents = all.len();

    let mut known: HashMap<[u8; 32], (String, Option<String>)> = HashMap::new();
    {
        let mut st = db.conn.prepare("SELECT manifest, status, embedder FROM docs")?;
        let rows = st.query_map([], |row| Ok((row.get::<_, Vec<u8>>(0)?, row.get::<_, String>(1)?, row.get::<_, Option<String>>(2)?)))?;
        for row in rows {
            let (h, s, e) = row?;
            if let Ok(h) = <[u8; 32]>::try_from(h.as_slice()) {
                known.insert(h, (s, e));
            }
        }
    }
    let want_emb = emb.map(|e| e.id());
    let mut todo: Vec<(ObjectId, PathBuf, u64)> = all
        .into_iter()
        .filter(|(m, _)| match known.get(m.hash()) {
            None => true,
            Some((s, e)) => s == "text" && want_emb.is_some() && e.as_ref() != want_emb.as_ref(),
        })
        .map(|(m, (p, s))| (m, p, s))
        .collect();
    r.already_indexed = r.contents - todo.len();
    // Small files first: the most documents searchable soonest.
    todo.sort_by_key(|(_, _, s)| *s);

    let x = TextExtractor { max_bytes: opts.max_file_bytes };
    let store: &ObjectStore = &repo.store;
    let mut i = 0;
    while i < todo.len() {
        if opts.time_limit.is_some_and(|l| t0.elapsed() >= l) {
            r.incomplete = true;
            break;
        }
        let (mut j, mut bytes) = (i, 0u64);
        while j < todo.len() && j - i < 2048 && bytes < (64 << 20) {
            bytes += todo[j].2.min(opts.max_file_bytes);
            j += 1;
        }
        let batch: Vec<Processed> =
            todo[i..j].par_iter().map(|(m, p, s)| process(store, &x, emb, opts, *m, p, *s)).collect();
        // Report errors by path, not manifest id.
        let paths: HashMap<ObjectId, PathBuf> = todo[i..j].iter().map(|(m, p, _)| (*m, p.clone())).collect();
        let n_err = r.errors.len();
        write_batch(db, batch, emb, x.name(), &mut r)?;
        for e in &mut r.errors[n_err..] {
            if let Ok(m) = ObjectId::parse(&e.0.to_string_lossy()) {
                if let Some(p) = paths.get(&m) {
                    e.0 = p.clone();
                }
            }
        }
        i = j;
    }
    db.set("last_indexed", &ledger_core::meta::now())?;
    r.elapsed = t0.elapsed();
    Ok(r)
}

#[derive(Debug, Default)]
pub struct PruneReport {
    pub docs_removed: usize,
    pub docs_kept: usize,
}

/// SRCH-3: drop index entries whose content is no longer reachable from a
/// retained commit. Run after `ledger gc` (the CLI does this).
pub fn prune(repo: &Repo, db: &mut IndexDb) -> Result<PruneReport> {
    let live: HashSet<[u8; 32]> = ledger_core::gc::mark(repo)?
        .into_iter()
        .filter(|id| id.kind() == Kind::Manifest)
        .map(|id| *id.hash())
        .collect();
    let mut dead = Vec::new();
    let mut r = PruneReport::default();
    {
        let mut st = db.conn.prepare("SELECT id, manifest FROM docs")?;
        let rows = st.query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?)))?;
        for row in rows {
            let (id, h) = row?;
            if <[u8; 32]>::try_from(h.as_slice()).is_ok_and(|h| live.contains(&h)) {
                r.docs_kept += 1;
            } else {
                dead.push(id);
            }
        }
    }
    let tx = db.conn.transaction()?;
    for id in &dead {
        tx.execute("DELETE FROM fts WHERE rowid IN (SELECT id FROM passages WHERE doc=?1)", [id])?;
        tx.execute("DELETE FROM vec_q8 WHERE id IN (SELECT id FROM passages WHERE doc=?1)", [id])?;
        tx.execute("DELETE FROM vec_bin WHERE doc=?1", [id])?;
        tx.execute("DELETE FROM passages WHERE doc=?1", [id])?;
        tx.execute("DELETE FROM docs WHERE id=?1", [id])?;
    }
    tx.commit()?;
    r.docs_removed = dead.len();
    Ok(r)
}

#[derive(Debug, Default)]
pub struct IndexStats {
    pub docs: u64,
    pub text_docs: u64,
    pub passages: u64,
    pub vectors: u64,
    pub file_bytes: u64,
    pub embedder: Option<String>,
}

pub fn stats(db: &IndexDb) -> Result<IndexStats> {
    let q = |sql: &str| -> Result<u64> { Ok(db.conn.query_row(sql, [], |r| r.get::<_, i64>(0))? as u64) };
    Ok(IndexStats {
        docs: q("SELECT count(*) FROM docs")?,
        text_docs: q("SELECT count(*) FROM docs WHERE status='text'")?,
        passages: q("SELECT count(*) FROM passages")?,
        vectors: q("SELECT count(*) FROM vec_bin")?,
        file_bytes: std::fs::metadata(db.conn.path().unwrap_or("")).map(|m| m.len()).unwrap_or(0),
        embedder: db.get("embedder")?,
    })
}
