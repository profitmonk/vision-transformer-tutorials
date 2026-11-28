//! Query: keyword (FTS5 BM25), semantic (embeddings), or hybrid (reciprocal
//! rank fusion of both), scoped to one commit's tree (SRCH-4).

use crate::db::{binarize, dot_i8, hamming, IndexDb};
use crate::embed::Embedder;
use crate::extract::{best_line, decode, Encoding};
use crate::{check_not_encrypted, content, files_in_tree, retained_commits};
use anyhow::{anyhow, bail, Result};
use ledger_core::diff::{diff_trees, ChangeKind};
use ledger_core::id::{Kind, ObjectId};
use ledger_core::repo::{IgnoreRules, Repo};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Hybrid,
    Keyword,
    Semantic,
}

#[derive(Clone, Debug)]
pub struct SearchOptions {
    /// Commit to search (default HEAD). Must be retained (SRCH-3).
    pub commit: Option<ObjectId>,
    /// Repo-relative path prefix, or a glob if it contains `*?[{`.
    pub path: Option<String>,
    /// File extensions to keep (without dots), e.g. `["rs", "md"]`.
    pub types: Vec<String>,
    /// Only files the session added or modified, as of its end snapshot
    /// (unless `commit` is given).
    pub session: Option<u64>,
    pub mode: Mode,
    pub limit: usize,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self { commit: None, path: None, types: vec![], session: None, mode: Mode::Hybrid, limit: 10 }
    }
}

#[derive(Clone, Debug)]
pub struct Hit {
    pub path: PathBuf,
    /// Other paths in the commit with identical content.
    pub other_paths: Vec<PathBuf>,
    pub score: f64,
    pub line: u32,
    pub snippet: String,
    pub keyword_rank: Option<usize>,
    pub semantic_rank: Option<usize>,
}

#[derive(Debug, Default)]
pub struct SearchReport {
    pub commit: Option<ObjectId>,
    pub hits: Vec<Hit>,
    pub files_in_scope: usize,
    /// Files in scope that are not indexed (yet), e.g. `ledger index` not run since.
    pub unindexed_in_scope: usize,
    pub scope_time: Duration,
    pub keyword_time: Duration,
    pub semantic_time: Duration,
    pub snippet_time: Duration,
}

/// Lowercase alphanumeric words of the query.
pub fn query_terms(q: &str) -> Vec<String> {
    q.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w.to_lowercase()).collect()
}

/// FTS5 MATCH expression: every whitespace-separated word becomes a quoted
/// term, or a quoted phrase if it has inner punctuation (`foo_bar` →
/// `"foo bar"`), so user input can never be FTS5 syntax.
///
/// With `OR`, common English words are dropped: "how to bake a loaf" must
/// not match every passage containing "a".
fn fts_query(q: &str, op: &str) -> Option<String> {
    let or = op.contains("OR");
    let parts: Vec<String> = q
        .split_whitespace()
        .filter_map(|w| {
            let t = query_terms(w);
            let stop = or && t.len() == 1 && STOPWORDS.binary_search(&t[0].as_str()).is_ok();
            (!t.is_empty() && !stop).then(|| format!("\"{}\"", t.join(" ")))
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join(op))
}

/// Sorted.
const STOPWORDS: &[&str] = &[
    "a", "about", "after", "all", "an", "and", "any", "are", "as", "at", "be", "been", "but", "by", "can", "could", "did",
    "do", "does", "for", "from", "get", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "me",
    "my", "no", "not", "of", "on", "or", "our", "out", "so", "some", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "to", "up", "us", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "would", "you", "your",
];

const RRF_K: f64 = 60.0;
/// Passages taken from each ranker before fusion.
const DEPTH: usize = 200;
/// Hamming prefilter survivors re-ranked with int8 vectors.
const RERANK: usize = 1000;
/// In hybrid mode, semantic candidates below this fraction of the best
/// cosine similarity are not fused.
const SEMANTIC_FLOOR: f64 = 0.5;

struct Scope {
    commit: ObjectId,
    /// doc id → (manifest, encoding)
    docs: HashMap<i64, (ObjectId, Encoding)>,
    paths: HashMap<ObjectId, Vec<PathBuf>>,
    files: usize,
    unindexed: usize,
}

/// Commits whose file lists are cached (most recently used).
const FILE_CACHE_COMMITS: i64 = 8;

/// All files of a commit (before ignore rules), from a small cache in the
/// index: walking a 5,000-directory tree costs a few hundred ms per query,
/// and a commit's tree never changes. Only the most recently searched
/// commits are kept, so the cache stays a few MB.
fn cached_files(repo: &Repo, db: &IndexDb, commit: &ObjectId) -> Result<Vec<crate::FileRef>> {
    let key = commit.hash().to_vec();
    let blob: Option<Vec<u8>> =
        db.conn.query_row("SELECT files FROM commit_files WHERE commit_id=?1", [&key], |r| r.get(0)).ok();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as i64).unwrap_or(0);
    if let Some(b) = blob.as_deref().and_then(decode_files) {
        let _ = db.conn.execute("UPDATE commit_files SET used=?2 WHERE commit_id=?1", rusqlite::params![key, now]);
        return Ok(b);
    }
    let files = files_in_tree(repo, &repo.read_commit(commit)?.tree_id(), None)?;
    let mut b = Vec::new();
    for f in &files {
        let p = f.path.as_os_str().as_bytes();
        b.extend_from_slice(f.manifest.hash());
        b.extend_from_slice(&f.size.to_le_bytes());
        b.extend_from_slice(&(p.len() as u32).to_le_bytes());
        b.extend_from_slice(p);
    }
    // A failed cache write (e.g. a concurrent indexer holds the write lock) is harmless.
    let _ = db.conn.execute(
        "INSERT OR REPLACE INTO commit_files(commit_id, used, files) VALUES (?1, ?2, ?3)",
        rusqlite::params![key, now, b],
    );
    let _ = db.conn.execute(
        "DELETE FROM commit_files WHERE commit_id NOT IN (SELECT commit_id FROM commit_files ORDER BY used DESC LIMIT ?1)",
        [FILE_CACHE_COMMITS],
    );
    Ok(files)
}

fn decode_files(mut b: &[u8]) -> Option<Vec<crate::FileRef>> {
    let mut out = Vec::new();
    while !b.is_empty() {
        let h: [u8; 32] = b.get(..32)?.try_into().ok()?;
        let size = u64::from_le_bytes(b.get(32..40)?.try_into().ok()?);
        let n = u32::from_le_bytes(b.get(40..44)?.try_into().ok()?) as usize;
        let p = b.get(44..44 + n)?;
        out.push(crate::FileRef {
            path: PathBuf::from(std::ffi::OsStr::from_bytes(p)),
            manifest: ObjectId::new(Kind::Manifest, h),
            size,
        });
        b = &b[44 + n..];
    }
    Some(out)
}

fn scope(repo: &Repo, db: &IndexDb, o: &SearchOptions) -> Result<Scope> {
    let retained = retained_commits(repo)?;
    let mut only: Option<HashSet<PathBuf>> = None;
    let commit = match (o.commit, o.session) {
        (Some(c), _) => c,
        (None, Some(s)) => {
            let s = repo.meta.session(s)?.ok_or_else(|| anyhow!("no session {s}"))?;
            s.end.ok_or_else(|| anyhow!("session {} is still running", s.id))?
        }
        (None, None) => repo.head()?.ok_or_else(|| anyhow!("no snapshots yet"))?,
    };
    if !retained.contains(&commit) {
        bail!("{} is not a retained snapshot (pruned by `ledger gc`, or not in this repository)", commit.short());
    }
    if let Some(sid) = o.session {
        let s = repo.meta.session(sid)?.ok_or_else(|| anyhow!("no session {sid}"))?;
        let end = s.end.ok_or_else(|| anyhow!("session {sid} is still running"))?;
        let (a, b) = (repo.read_commit(&s.start)?.tree_id(), repo.read_commit(&end)?.tree_id());
        only = Some(
            diff_trees(repo, Some(a), Some(b))?
                .into_iter()
                .filter(|c| matches!(c.kind, ChangeKind::Added | ChangeKind::Modified | ChangeKind::TypeChanged))
                .map(|c| c.path)
                .collect(),
        );
    }
    let glob = match &o.path {
        Some(p) if p.contains(['*', '?', '[', '{']) => Some(globset::Glob::new(p)?.compile_matcher()),
        _ => None,
    };
    let prefix = o.path.as_ref().filter(|_| glob.is_none()).map(|p| PathBuf::from(p.trim_start_matches("./")));
    let types: Vec<String> = o.types.iter().map(|t| t.trim_start_matches('.').to_ascii_lowercase()).collect();
    let ignore = IgnoreRules::load(repo.root())?;
    let mut paths: HashMap<ObjectId, Vec<PathBuf>> = HashMap::new();
    let mut files = 0;
    for f in cached_files(repo, db, &commit)? {
        if ignore.is_ignored(&f.path, false)
            || prefix.as_ref().is_some_and(|p| !f.path.starts_with(p))
            || glob.as_ref().is_some_and(|g| !g.is_match(&f.path))
            || (!types.is_empty()
                && !f.path.extension().is_some_and(|e| types.contains(&e.to_string_lossy().to_ascii_lowercase())))
            || only.as_ref().is_some_and(|s| !s.contains(&f.path))
        {
            continue;
        }
        files += 1;
        paths.entry(f.manifest).or_default().push(f.path);
    }
    let mut docs = HashMap::new();
    let mut indexed = 0;
    let mut st = db.conn.prepare_cached("SELECT id, manifest, status, encoding FROM docs")?;
    let rows = st.query_map([], |r| {
        Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?, r.get::<_, String>(2)?, r.get::<_, Option<String>>(3)?))
    })?;
    for row in rows {
        let (id, h, status, enc) = row?;
        let Ok(h) = <[u8; 32]>::try_from(h.as_slice()) else { continue };
        let m = ObjectId::new(Kind::Manifest, h);
        if let Some(ps) = paths.get(&m) {
            indexed += ps.len();
            if status == "text" {
                docs.insert(id, (m, enc.as_deref().and_then(Encoding::parse).unwrap_or(Encoding::Utf8Lossy)));
            }
        }
    }
    Ok(Scope { commit, docs, paths, files, unindexed: files - indexed })
}

/// (passage id, doc id), best first.
fn keyword(db: &IndexDb, sc: &Scope, q: &str, want: usize, enough: usize) -> Result<Vec<(i64, i64, f64)>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for op in [" ", " OR "] {
        let Some(expr) = fts_query(q, op) else { break };
        let mut st = db.conn.prepare_cached(
            "SELECT f.rowid, f.rank, p.doc FROM
               (SELECT rowid, rank FROM fts WHERE fts MATCH ?1 ORDER BY rank LIMIT ?2) f
             JOIN passages p ON p.id = f.rowid ORDER BY f.rank",
        )?;
        let rows = st.query_map(rusqlite::params![expr, (want * 20) as i64], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?, r.get::<_, i64>(2)?))
        })?;
        for row in rows {
            let (pid, rank, doc) = row?;
            if sc.docs.contains_key(&doc) && seen.insert(pid) {
                out.push((pid, doc, -rank));
                if out.len() >= want {
                    return Ok(out);
                }
            }
        }
        // A single word gains nothing from OR. If every word matched in
        // enough passages for a page of results, skip OR too: on a large
        // corpus an OR of common words ranks hundreds of thousands of rows.
        if q.split_whitespace().nth(1).is_none() || out.len() >= enough {
            break;
        }
    }
    Ok(out)
}

fn semantic(db: &IndexDb, sc: &Scope, emb: &dyn Embedder, q: &str, want: usize) -> Result<Vec<(i64, i64, f64)>> {
    let qv = emb.embed(q);
    if qv.iter().all(|x| *x == 0.0) {
        return Ok(vec![]);
    }
    let qb = binarize(&qv);
    // Max-heap on distance keeps the RERANK nearest.
    let mut heap: BinaryHeap<(u32, i64, i64, Vec<u8>)> = BinaryHeap::new();
    let mut st = db.conn.prepare_cached("SELECT id, doc, bits FROM vec_bin")?;
    let mut rows = st.query([])?;
    while let Some(r) = rows.next()? {
        let doc: i64 = r.get(1)?;
        if !sc.docs.contains_key(&doc) {
            continue;
        }
        let bits = r.get_ref(2)?.as_blob()?;
        if bits.len() != qb.len() {
            continue;
        }
        let d = hamming(bits, &qb);
        if heap.len() < RERANK {
            heap.push((d, r.get(0)?, doc, bits.to_vec()));
        } else if d < heap.peek().unwrap().0 {
            heap.pop();
            heap.push((d, r.get(0)?, doc, bits.to_vec()));
        }
    }
    // Re-rank: exact-ish with int8 vectors where stored, else the float
    // query against the stored sign vector (asymmetric binary scoring).
    let mut get = db.conn.prepare_cached("SELECT scale, q FROM vec_q8 WHERE id=?1")?;
    let mut scored = Vec::with_capacity(heap.len());
    let norm = (qv.len() as f32).sqrt();
    for (_, pid, doc, bits) in heap {
        let q8: Option<(f64, Vec<u8>)> = get.query_row([pid], |r| Ok((r.get(0)?, r.get(1)?))).ok();
        let s = match q8 {
            Some((scale, q)) if q.len() == qv.len() => dot_i8(&qv, scale as f32, &q),
            _ => {
                let dot: f32 = qv.iter().enumerate().map(|(i, x)| if bits[i / 8] >> (i % 8) & 1 == 1 { *x } else { -*x }).sum();
                dot / norm
            }
        };
        scored.push((pid, doc, s as f64));
    }
    scored.sort_by(|a, b| b.2.total_cmp(&a.2));
    scored.truncate(want);
    Ok(scored)
}

pub fn search(repo: &Repo, db: &IndexDb, emb: Option<&dyn Embedder>, query: &str, o: &SearchOptions) -> Result<SearchReport> {
    check_not_encrypted(repo)?;
    let mut rep = SearchReport::default();
    let t = Instant::now();
    let sc = scope(repo, db, o)?;
    rep.commit = Some(sc.commit);
    rep.files_in_scope = sc.files;
    rep.unindexed_in_scope = sc.unindexed;
    rep.scope_time = t.elapsed();

    let depth = DEPTH.max(o.limit * 5);
    let t = Instant::now();
    let kw = if o.mode != Mode::Semantic { keyword(db, &sc, query, depth, o.limit)? } else { vec![] };
    rep.keyword_time = t.elapsed();
    let t = Instant::now();
    let mut sem = match (o.mode, emb) {
        (Mode::Keyword, _) => vec![],
        (_, Some(e)) => semantic(db, &sc, e, query, depth)?,
        (Mode::Semantic, None) => bail!("semantic search needs an embedding model"),
        (Mode::Hybrid, None) => vec![],
    };
    // Vector search always returns *something*; in a fusion, passages far
    // less similar than the best one would only add noise to the ranking.
    if o.mode == Mode::Hybrid {
        if let Some(top) = sem.first().map(|s| s.2) {
            sem.retain(|s| s.2 > 0.0 && s.2 >= SEMANTIC_FLOOR * top);
        }
    }
    rep.semantic_time = t.elapsed();

    // Fuse per passage, then keep each document's best passage.
    struct Cand {
        doc: i64,
        score: f64,
        kw: Option<usize>,
        sem: Option<usize>,
    }
    let mut by_passage: HashMap<i64, Cand> = HashMap::new();
    let fuse = o.mode == Mode::Hybrid;
    for (rank, (pid, doc, s)) in kw.iter().enumerate() {
        let c = by_passage.entry(*pid).or_insert(Cand { doc: *doc, score: 0.0, kw: None, sem: None });
        c.kw = Some(rank + 1);
        c.score += if fuse { 1.0 / (RRF_K + rank as f64 + 1.0) } else { *s };
    }
    for (rank, (pid, doc, s)) in sem.iter().enumerate() {
        let c = by_passage.entry(*pid).or_insert(Cand { doc: *doc, score: 0.0, kw: None, sem: None });
        c.sem = Some(rank + 1);
        c.score += if fuse { 1.0 / (RRF_K + rank as f64 + 1.0) } else { *s };
    }
    let mut best: HashMap<i64, (i64, Cand)> = HashMap::new();
    for (pid, c) in by_passage {
        match best.get(&c.doc) {
            Some((_, b)) if b.score >= c.score => {}
            _ => {
                best.insert(c.doc, (pid, c));
            }
        }
    }
    let mut ranked: Vec<(i64, Cand)> = best.into_values().collect();
    ranked.sort_by(|a, b| b.1.score.total_cmp(&a.1.score).then(a.0.cmp(&b.0)));
    ranked.truncate(o.limit);

    let t = Instant::now();
    let terms: Vec<String> = query_terms(query).into_iter().map(|w| w.chars().take(5).collect()).collect();
    let mut pst = db.conn.prepare_cached("SELECT start, len, line FROM passages WHERE id=?1")?;
    for (pid, c) in ranked {
        let (manifest, enc) = sc.docs[&c.doc];
        let (start, len, line): (i64, i64, i64) = pst.query_row([pid], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
        let text = match enc {
            Encoding::Utf8 => content::read_range(&repo.store, &manifest, start as u64, len as u64)
                .map(|b| String::from_utf8_lossy(&b).into_owned()),
            e => content::read_all(&repo.store, &manifest).map(|b| {
                let s = decode(&b, e);
                let (a, z) = (start as usize, (start + len) as usize);
                s.get(a..z.min(s.len())).unwrap_or("").to_string()
            }),
        };
        let (line, snippet) = match text {
            Ok(t) => best_line(&t, line as u32, &terms),
            Err(e) => (line as u32, format!("(content unavailable: {e})")),
        };
        let mut ps = sc.paths.get(&manifest).cloned().unwrap_or_default();
        ps.sort();
        let path = ps.remove(0);
        rep.hits.push(Hit { path, other_paths: ps, score: c.score, line, snippet, keyword_rank: c.kw, semantic_rank: c.sem });
    }
    rep.snippet_time = t.elapsed();
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_building() {
        assert!(STOPWORDS.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(fts_query("kmalloc_array GFP", " ").unwrap(), "\"kmalloc array\" \"gfp\"");
        assert_eq!(fts_query("how to bake a loaf", " OR ").unwrap(), "\"bake\" OR \"loaf\"");
        assert_eq!(fts_query("\"x\" AND (", " ").unwrap(), "\"x\" \"and\"");
        assert_eq!(fts_query("*** ()", " "), None);
    }
}
