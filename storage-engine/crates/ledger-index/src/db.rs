//! The index store: `.ledger/index.db`, a SQLite database separate from
//! `meta.db`. Everything in it is derived from the object store and keyed by
//! manifest (content) hash, never by path, so deleting the file loses
//! nothing and `ledger index` rebuilds it (SRCH-1).
//!
//! Tables:
//! * `docs`: one row per indexed manifest: status (`text`, or why it was
//!   skipped), encoding, the embedder its vectors came from.
//! * `passages`: byte range and first line of each passage of a doc.
//! * `fts`: contentless FTS5 table (rowid = passage id). Only the inverted
//!   index is stored, not the text; snippets are read back from the object
//!   store at query time.
//! * `vec_bin`: 1 bit per dimension (sign) for a fast Hamming prefilter.
//! * `vec_q8`: int8 vector plus scale, for re-ranking the prefilter's top
//!   candidates.

use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;

pub const INDEX_FILE: &str = "index.db";
const SCHEMA_VERSION: &str = "1";

pub struct IndexDb {
    pub conn: Connection,
}

impl IndexDb {
    pub fn open(path: &Path) -> Result<Self> {
        let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        conn.busy_timeout(std::time::Duration::from_secs(30))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        // Derived data: losing the last transactions on power loss is fine
        // (they are redone by the next `ledger index`).
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS docs (
                 id INTEGER PRIMARY KEY, manifest BLOB NOT NULL UNIQUE, size INTEGER NOT NULL,
                 status TEXT NOT NULL, encoding TEXT, passages INTEGER NOT NULL DEFAULT 0,
                 extractor TEXT, embedder TEXT);
             CREATE TABLE IF NOT EXISTS passages (
                 id INTEGER PRIMARY KEY, doc INTEGER NOT NULL, start INTEGER NOT NULL,
                 len INTEGER NOT NULL, line INTEGER NOT NULL);
             CREATE INDEX IF NOT EXISTS passages_doc ON passages(doc);
             CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
                 text, content='', contentless_delete=1,
                 tokenize='porter unicode61 remove_diacritics 2');
             CREATE TABLE IF NOT EXISTS vec_bin (id INTEGER PRIMARY KEY, doc INTEGER NOT NULL, bits BLOB NOT NULL);
             CREATE TABLE IF NOT EXISTS vec_q8 (id INTEGER PRIMARY KEY, scale REAL NOT NULL, q BLOB NOT NULL);
             CREATE TABLE IF NOT EXISTS commit_files (commit_id BLOB PRIMARY KEY, used INTEGER NOT NULL, files BLOB NOT NULL);",
        )?;
        let db = Self { conn };
        match db.get("schema")? {
            None => db.set("schema", SCHEMA_VERSION)?,
            Some(v) if v == SCHEMA_VERSION => {}
            Some(v) => anyhow::bail!(
                "{} has index schema {v}, expected {SCHEMA_VERSION}; delete it and run `ledger index` to rebuild",
                path.display()
            ),
        }
        Ok(db)
    }

    pub fn get(&self, key: &str) -> Result<Option<String>> {
        Ok(self.conn.query_row("SELECT value FROM meta WHERE key=?1", [key], |r| r.get(0)).optional()?)
    }

    pub fn set(&self, key: &str, value: &str) -> Result<()> {
        self.conn.execute("INSERT INTO meta(key,value) VALUES(?1,?2) ON CONFLICT(key) DO UPDATE SET value=excluded.value", params![key, value])?;
        Ok(())
    }

    /// Delete a doc's passages, FTS rows and vectors (keeps the doc row).
    pub fn clear_doc(&self, doc: i64) -> Result<()> {
        self.conn.execute("DELETE FROM fts WHERE rowid IN (SELECT id FROM passages WHERE doc=?1)", [doc])?;
        self.conn.execute("DELETE FROM vec_q8 WHERE id IN (SELECT id FROM passages WHERE doc=?1)", [doc])?;
        self.conn.execute("DELETE FROM vec_bin WHERE doc=?1", [doc])?;
        self.conn.execute("DELETE FROM passages WHERE doc=?1", [doc])?;
        Ok(())
    }

    pub fn delete_doc(&self, doc: i64) -> Result<()> {
        self.clear_doc(doc)?;
        self.conn.execute("DELETE FROM docs WHERE id=?1", [doc])?;
        Ok(())
    }

    /// Drop every vector (the embedder changed).
    pub fn drop_vectors(&self) -> Result<()> {
        self.conn.execute_batch("DELETE FROM vec_bin; DELETE FROM vec_q8; UPDATE docs SET embedder=NULL;")?;
        Ok(())
    }
}

// ---------- Quantization ----------

/// Sign bits, dimension i in bit (i % 8) of byte i / 8.
pub fn binarize(v: &[f32]) -> Vec<u8> {
    let mut b = vec![0u8; v.len().div_ceil(8)];
    for (i, x) in v.iter().enumerate() {
        if *x > 0.0 {
            b[i / 8] |= 1 << (i % 8);
        }
    }
    b
}

/// Symmetric int8: `v[i] ≈ q[i] * scale`.
pub fn quantize_i8(v: &[f32]) -> (f32, Vec<u8>) {
    let max = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    if max == 0.0 {
        return (0.0, vec![0; v.len()]);
    }
    let scale = max / 127.0;
    (scale, v.iter().map(|x| ((x / scale).round().clamp(-127.0, 127.0) as i8) as u8).collect())
}

pub fn dot_i8(query: &[f32], scale: f32, q: &[u8]) -> f32 {
    query.iter().zip(q).map(|(a, b)| a * (*b as i8) as f32).sum::<f32>() * scale
}

pub fn hamming(a: &[u8], b: &[u8]) -> u32 {
    let mut d = 0;
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        d += (u64::from_le_bytes(x.try_into().unwrap()) ^ u64::from_le_bytes(y.try_into().unwrap())).count_ones();
    }
    for (x, y) in ra.iter().zip(rb) {
        d += (x ^ y).count_ones();
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fts5_is_available_with_contentless_delete() {
        let dir = tempfile::tempdir().unwrap();
        let db = IndexDb::open(&dir.path().join("i.db")).unwrap();
        db.conn.execute("INSERT INTO fts(rowid, text) VALUES (7, 'deleting expired invoices')", []).unwrap();
        let hit: i64 = db.conn.query_row("SELECT rowid FROM fts WHERE fts MATCH 'invoice' ORDER BY bm25(fts)", [], |r| r.get(0)).unwrap();
        assert_eq!(hit, 7, "porter stemming matches the singular");
        db.conn.execute("DELETE FROM fts WHERE rowid=7", []).unwrap();
        let n: i64 = db.conn.query_row("SELECT count(*) FROM fts WHERE fts MATCH 'invoice'", [], |r| r.get(0)).unwrap();
        assert_eq!(n, 0);
    }

    #[test]
    fn quantization_preserves_similarity() {
        let a: Vec<f32> = (0..64).map(|i| ((i * 7 % 13) as f32 - 6.0) / 10.0).collect();
        let (s, q) = quantize_i8(&a);
        let exact: f32 = a.iter().map(|x| x * x).sum();
        assert!((dot_i8(&a, s, &q) - exact).abs() / exact < 0.01);
        assert_eq!(hamming(&binarize(&a), &binarize(&a)), 0);
        let neg: Vec<f32> = a.iter().map(|x| -x).collect();
        assert_eq!(hamming(&binarize(&a), &binarize(&neg)) as usize, a.iter().filter(|x| **x != 0.0).count());
    }
}
