//! Metadata store: refs, hash-chained event log, scan cache, sessions (§7, §8).

use crate::id::ObjectId;
use anyhow::{bail, Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use std::collections::HashMap;
use std::path::Path;

pub struct Meta {
    conn: Connection,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanEntry {
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: i64,
    pub ctime_ns: i64,
    pub mode: u32,
    pub manifest: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct Event {
    pub seq: i64,
    pub time: String,
    pub kind: String,
    pub payload: String,
    pub hash: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionStatus {
    Running,
    Review,
    Accepted,
    Undone,
    PartiallyUndone,
    /// Its starting snapshot was pruned by GC; it can no longer be undone.
    Expired,
}

impl SessionStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            SessionStatus::Running => "running",
            SessionStatus::Review => "review",
            SessionStatus::Accepted => "accepted",
            SessionStatus::Undone => "undone",
            SessionStatus::PartiallyUndone => "partially-undone",
            SessionStatus::Expired => "expired",
        }
    }

    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "running" => SessionStatus::Running,
            "review" => SessionStatus::Review,
            "accepted" => SessionStatus::Accepted,
            "undone" => SessionStatus::Undone,
            "partially-undone" => SessionStatus::PartiallyUndone,
            "expired" => SessionStatus::Expired,
            _ => bail!("unknown session status {s}"),
        })
    }
}

#[derive(Clone, Debug)]
pub struct Session {
    pub id: u64,
    pub name: String,
    pub command: String,
    pub start: ObjectId,
    pub end: Option<ObjectId>,
    pub status: SessionStatus,
    pub started: String,
    pub ended: Option<String>,
}

fn event_hash(prev: &[u8; 32], seq: i64, time: &str, kind: &str, payload: &str) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(prev);
    h.update(format!("{seq}\n{time}\n{kind}\n{payload}").as_bytes());
    *h.finalize().as_bytes()
}

pub fn now() -> String {
    humantime::format_rfc3339_millis(std::time::SystemTime::now()).to_string()
}

impl Meta {
    pub fn open(path: &Path) -> Result<Self> {
        let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "FULL")?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS refs (
                 name TEXT PRIMARY KEY, commit_id TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS events (
                 seq INTEGER PRIMARY KEY, time TEXT NOT NULL, kind TEXT NOT NULL,
                 payload TEXT NOT NULL, hash BLOB NOT NULL);
             CREATE TABLE IF NOT EXISTS scan_cache (
                 path BLOB PRIMARY KEY, ino INTEGER, size INTEGER, mtime_ns INTEGER,
                 ctime_ns INTEGER, mode INTEGER, manifest BLOB);
             CREATE TABLE IF NOT EXISTS settings (
                 key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS sessions (
                 id INTEGER PRIMARY KEY, name TEXT, command TEXT, start_commit TEXT NOT NULL,
                 end_commit TEXT, status TEXT NOT NULL, started TEXT NOT NULL, ended TEXT);",
        )?;
        Ok(Self { conn })
    }

    // ----- refs -----

    pub fn get_ref(&self, name: &str) -> Result<Option<ObjectId>> {
        let s: Option<String> = self
            .conn
            .query_row("SELECT commit_id FROM refs WHERE name = ?1", [name], |r| r.get(0))
            .optional()?;
        s.map(|s| ObjectId::parse(&s)).transpose()
    }

    /// Atomic compare-and-swap. Returns false if the ref was not at `expected`.
    pub fn cas_ref(&mut self, name: &str, expected: Option<ObjectId>, new: ObjectId) -> Result<bool> {
        let tx = self.conn.transaction()?;
        let cur: Option<String> = tx
            .query_row("SELECT commit_id FROM refs WHERE name = ?1", [name], |r| r.get(0))
            .optional()?;
        if cur.as_deref() != expected.map(|e| e.to_string()).as_deref() {
            return Ok(false);
        }
        tx.execute(
            "INSERT INTO refs (name, commit_id) VALUES (?1, ?2)
             ON CONFLICT(name) DO UPDATE SET commit_id = excluded.commit_id",
            params![name, new.to_string()],
        )?;
        tx.commit()?;
        Ok(true)
    }

    pub fn refs(&self) -> Result<Vec<(String, ObjectId)>> {
        let mut st = self.conn.prepare("SELECT name, commit_id FROM refs ORDER BY name")?;
        let rows = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        rows.map(|r| {
            let (n, c) = r?;
            Ok((n, ObjectId::parse(&c)?))
        })
        .collect()
    }

    /// Delete a ref if it is still at `expected` (CAS). Returns false if it moved.
    pub fn delete_ref(&mut self, name: &str, expected: ObjectId) -> Result<bool> {
        let n = self
            .conn
            .execute("DELETE FROM refs WHERE name = ?1 AND commit_id = ?2", params![name, expected.to_string()])?;
        Ok(n == 1)
    }

    // ----- settings -----

    pub fn get_setting(&self, key: &str) -> Result<Option<String>> {
        Ok(self.conn.query_row("SELECT value FROM settings WHERE key = ?1", [key], |r| r.get(0)).optional()?)
    }

    pub fn set_setting(&mut self, key: &str, value: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO settings (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    /// Settings whose key starts with `prefix`, sorted by key.
    pub fn settings_with_prefix(&self, prefix: &str) -> Result<Vec<(String, String)>> {
        let mut st = self.conn.prepare("SELECT key, value FROM settings WHERE substr(key, 1, ?2) = ?1 ORDER BY key")?;
        let rows = st.query_map(params![prefix, prefix.len() as i64], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn delete_setting(&mut self, key: &str) -> Result<()> {
        self.conn.execute("DELETE FROM settings WHERE key = ?1", [key])?;
        Ok(())
    }

    // ----- event log -----

    pub fn append_event(&mut self, kind: &str, payload: &str) -> Result<Event> {
        let tx = self.conn.transaction()?;
        let last: Option<(i64, Vec<u8>)> = tx
            .query_row("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1", [], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .optional()?;
        let (seq, prev) = match last {
            Some((s, h)) => (s + 1, h.try_into().map_err(|_| anyhow::anyhow!("bad stored hash"))?),
            None => (1, [0u8; 32]),
        };
        let time = now();
        let hash = event_hash(&prev, seq, &time, kind, payload);
        tx.execute(
            "INSERT INTO events (seq, time, kind, payload, hash) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![seq, time, kind, payload, hash.to_vec()],
        )?;
        tx.commit()?;
        Ok(Event { seq, time, kind: kind.into(), payload: payload.into(), hash })
    }

    pub fn events(&self) -> Result<Vec<Event>> {
        let mut st = self.conn.prepare("SELECT seq, time, kind, payload, hash FROM events ORDER BY seq")?;
        let rows = st.query_map([], |r| {
            Ok((r.get::<_, i64>(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get::<_, Vec<u8>>(4)?))
        })?;
        rows.map(|r| {
            let (seq, time, kind, payload, hash) = r?;
            Ok(Event {
                seq,
                time,
                kind,
                payload,
                hash: hash.try_into().map_err(|_| anyhow::anyhow!("bad stored hash"))?,
            })
        })
        .collect()
    }

    /// Recompute the hash chain. Returns the number of events verified.
    pub fn verify_events(&self) -> Result<usize> {
        let mut prev = [0u8; 32];
        let events = self.events()?;
        for (i, e) in events.iter().enumerate() {
            if e.seq != i as i64 + 1 {
                bail!("event log gap at seq {}", e.seq);
            }
            let h = event_hash(&prev, e.seq, &e.time, &e.kind, &e.payload);
            if h != e.hash {
                bail!("event log tampered or corrupt at seq {}", e.seq);
            }
            prev = h;
        }
        Ok(events.len())
    }

    // ----- scan cache -----

    pub fn load_scan_cache(&self) -> Result<HashMap<Vec<u8>, ScanEntry>> {
        let mut st = self
            .conn
            .prepare("SELECT path, ino, size, mtime_ns, ctime_ns, mode, manifest FROM scan_cache")?;
        let rows = st.query_map([], |r| {
            Ok((
                r.get::<_, Vec<u8>>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, i64>(4)?,
                r.get::<_, i64>(5)?,
                r.get::<_, Vec<u8>>(6)?,
            ))
        })?;
        let mut out = HashMap::new();
        for r in rows {
            let (p, ino, size, m, c, mode, man) = r?;
            if let Ok(manifest) = man.try_into() {
                out.insert(
                    p,
                    ScanEntry { ino: ino as u64, size: size as u64, mtime_ns: m, ctime_ns: c, mode: mode as u32, manifest },
                );
            }
        }
        Ok(out)
    }

    /// Upsert changed entries and delete paths that no longer exist.
    pub fn update_scan_cache(&mut self, upserts: &[(Vec<u8>, ScanEntry)], removed: &[Vec<u8>]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut up = tx.prepare(
                "INSERT INTO scan_cache (path, ino, size, mtime_ns, ctime_ns, mode, manifest)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(path) DO UPDATE SET ino=excluded.ino, size=excluded.size,
                   mtime_ns=excluded.mtime_ns, ctime_ns=excluded.ctime_ns, mode=excluded.mode,
                   manifest=excluded.manifest",
            )?;
            for (p, e) in upserts {
                up.execute(params![
                    p,
                    e.ino as i64,
                    e.size as i64,
                    e.mtime_ns,
                    e.ctime_ns,
                    e.mode as i64,
                    e.manifest.to_vec()
                ])?;
            }
            let mut del = tx.prepare("DELETE FROM scan_cache WHERE path = ?1")?;
            for p in removed {
                del.execute([p])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    // ----- sessions -----

    pub fn create_session(&mut self, name: &str, command: &str, start: ObjectId) -> Result<u64> {
        self.conn.execute(
            "INSERT INTO sessions (name, command, start_commit, status, started) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![name, command, start.to_string(), SessionStatus::Running.as_str(), now()],
        )?;
        Ok(self.conn.last_insert_rowid() as u64)
    }

    pub fn finish_session(&mut self, id: u64, end: ObjectId) -> Result<()> {
        self.conn.execute(
            "UPDATE sessions SET end_commit = ?1, status = ?2, ended = ?3 WHERE id = ?4",
            params![end.to_string(), SessionStatus::Review.as_str(), now(), id as i64],
        )?;
        Ok(())
    }

    pub fn set_session_status(&mut self, id: u64, status: SessionStatus) -> Result<()> {
        self.conn.execute(
            "UPDATE sessions SET status = ?1 WHERE id = ?2",
            params![status.as_str(), id as i64],
        )?;
        Ok(())
    }

    pub fn session(&self, id: u64) -> Result<Option<Session>> {
        Ok(self.sessions()?.into_iter().find(|s| s.id == id))
    }

    pub fn sessions(&self) -> Result<Vec<Session>> {
        let mut st = self.conn.prepare(
            "SELECT id, name, command, start_commit, end_commit, status, started, ended FROM sessions ORDER BY id",
        )?;
        let rows = st.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, Option<String>>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, String>(6)?,
                r.get::<_, Option<String>>(7)?,
            ))
        })?;
        rows.map(|r| {
            let (id, name, command, start, end, status, started, ended) = r?;
            Ok(Session {
                id: id as u64,
                name,
                command,
                start: ObjectId::parse(&start)?,
                end: end.map(|e| ObjectId::parse(&e)).transpose()?,
                status: SessionStatus::parse(&status)?,
                started,
                ended,
            })
        })
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::id::Kind;

    #[test]
    fn cas_semantics() {
        let dir = tempfile::tempdir().unwrap();
        let mut m = Meta::open(&dir.path().join("m.db")).unwrap();
        let a = ObjectId::for_object(Kind::Commit, b"a");
        let b = ObjectId::for_object(Kind::Commit, b"b");
        assert!(m.cas_ref("main", None, a).unwrap());
        assert!(!m.cas_ref("main", None, b).unwrap());
        assert!(m.cas_ref("main", Some(a), b).unwrap());
        assert_eq!(m.get_ref("main").unwrap(), Some(b));
    }

    #[test]
    fn event_chain_detects_tampering() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.db");
        let mut m = Meta::open(&path).unwrap();
        for i in 0..5 {
            m.append_event("test", &format!("event {i}")).unwrap();
        }
        assert_eq!(m.verify_events().unwrap(), 5);
        m.conn.execute("UPDATE events SET payload = 'forged' WHERE seq = 3", []).unwrap();
        assert!(m.verify_events().is_err());
    }
}
