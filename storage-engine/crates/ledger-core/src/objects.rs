//! Structured objects: manifest, tree, commit (ARCHITECTURE.md §3–4).
//!
//! Encoding is deterministic CBOR using **positional arrays** (no maps). Arrays
//! have no key-ordering ambiguity, and ciborium writes definite lengths and
//! shortest integer forms, so one logical object always has exactly one encoding.
//! Field 0 of every object is the format version.

use crate::id::{Kind, ObjectId};
use anyhow::{anyhow, bail, Context, Result};
use ciborium::value::{Integer, Value};

pub const FORMAT_VERSION: u64 = 1;

/// Max chunk refs held inline in one manifest before splitting (§5.3).
pub const MANIFEST_FANOUT: usize = 16_384;

// ---------- CBOR helpers ----------

pub(crate) fn to_cbor(v: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    ciborium::ser::into_writer(v, &mut out).expect("CBOR encoding to memory cannot fail");
    out
}

pub(crate) fn from_cbor(b: &[u8]) -> Result<Value> {
    ciborium::de::from_reader(b).map_err(|e| anyhow!("invalid CBOR: {e}"))
}

fn int(n: u64) -> Value {
    Value::Integer(Integer::from(n))
}

fn sint(n: i64) -> Value {
    Value::Integer(Integer::from(n))
}

fn arr(v: &Value) -> Result<&Vec<Value>> {
    v.as_array().ok_or_else(|| anyhow!("expected array"))
}

fn u64_of(v: &Value) -> Result<u64> {
    let i = v.as_integer().ok_or_else(|| anyhow!("expected integer"))?;
    u64::try_from(i128::from(i)).map_err(|_| anyhow!("integer out of range"))
}

fn i64_of(v: &Value) -> Result<i64> {
    let i = v.as_integer().ok_or_else(|| anyhow!("expected integer"))?;
    i64::try_from(i128::from(i)).map_err(|_| anyhow!("integer out of range"))
}

fn bytes_of(v: &Value) -> Result<&Vec<u8>> {
    v.as_bytes().ok_or_else(|| anyhow!("expected bytes"))
}

fn hash_of(v: &Value) -> Result<[u8; 32]> {
    bytes_of(v)?
        .as_slice()
        .try_into()
        .map_err(|_| anyhow!("expected 32-byte hash"))
}

fn text_of(v: &Value) -> Result<String> {
    v.as_text()
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("expected text"))
}

fn opt_text(v: &Value) -> Result<Option<String>> {
    if v.is_null() {
        Ok(None)
    } else {
        text_of(v).map(Some)
    }
}

fn check_version(fields: &[Value], what: &str) -> Result<()> {
    let v = u64_of(fields.first().ok_or_else(|| anyhow!("empty {what}"))?)?;
    if v != FORMAT_VERSION {
        bail!("{what} has format version {v}; this build understands {FORMAT_VERSION}");
    }
    Ok(())
}

// ---------- Manifest ----------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkRef {
    pub hash: [u8; 32],
    pub len: u64,
}

/// File content: ordered chunk refs, or (for huge files) child manifests.
/// Exactly one of `chunks` / `children` is non-empty, except for empty files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub size: u64,
    pub profile: String,
    pub chunks: Vec<ChunkRef>,
    pub children: Vec<ChunkRef>,
}

fn refs_to_value(refs: &[ChunkRef]) -> Value {
    Value::Array(
        refs.iter()
            .map(|r| Value::Array(vec![Value::Bytes(r.hash.to_vec()), int(r.len)]))
            .collect(),
    )
}

fn refs_from_value(v: &Value) -> Result<Vec<ChunkRef>> {
    arr(v)?
        .iter()
        .map(|e| {
            let f = arr(e)?;
            if f.len() != 2 {
                bail!("chunk ref must have 2 fields");
            }
            Ok(ChunkRef { hash: hash_of(&f[0])?, len: u64_of(&f[1])? })
        })
        .collect()
}

impl Manifest {
    pub fn encode(&self) -> Vec<u8> {
        to_cbor(&Value::Array(vec![
            int(FORMAT_VERSION),
            int(self.size),
            Value::Text(self.profile.clone()),
            refs_to_value(&self.chunks),
            refs_to_value(&self.children),
        ]))
    }

    pub fn decode(b: &[u8]) -> Result<Self> {
        let v = from_cbor(b)?;
        let f = arr(&v).context("manifest")?;
        check_version(f, "manifest")?;
        if f.len() != 5 {
            bail!("manifest must have 5 fields");
        }
        Ok(Manifest {
            size: u64_of(&f[1])?,
            profile: text_of(&f[2])?,
            chunks: refs_from_value(&f[3])?,
            children: refs_from_value(&f[4])?,
        })
    }

    pub fn id(&self) -> ObjectId {
        ObjectId::for_object(Kind::Manifest, &self.encode())
    }
}

// ---------- Tree ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryKind {
    File = 0,
    Dir = 1,
    Symlink = 2,
}

impl EntryKind {
    fn from_u64(n: u64) -> Result<Self> {
        Ok(match n {
            0 => EntryKind::File,
            1 => EntryKind::Dir,
            2 => EntryKind::Symlink,
            _ => bail!("unknown entry kind {n}"),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeEntry {
    /// Raw file-name bytes (not required to be UTF-8).
    pub name: Vec<u8>,
    pub kind: EntryKind,
    /// Unix permission bits (lower 12 bits of st_mode).
    pub mode: u32,
    /// File size in bytes (0 for directories and symlinks).
    pub size: u64,
    /// 32-byte manifest hash (file), tree hash (dir), or the link target bytes (symlink).
    pub target: Vec<u8>,
    /// Modification time in ns since the Unix epoch. Files only; None for dirs.
    pub mtime_ns: Option<i64>,
}

impl TreeEntry {
    pub fn object_id(&self) -> Option<ObjectId> {
        let kind = match self.kind {
            EntryKind::File => Kind::Manifest,
            EntryKind::Dir => Kind::Tree,
            EntryKind::Symlink => return None,
        };
        let hash: [u8; 32] = self.target.as_slice().try_into().ok()?;
        Some(ObjectId::new(kind, hash))
    }

    pub fn name_lossy(&self) -> String {
        String::from_utf8_lossy(&self.name).into_owned()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tree {
    /// Sorted by `name`, byte order, no duplicates.
    pub entries: Vec<TreeEntry>,
}

impl Tree {
    pub fn encode(&self) -> Vec<u8> {
        debug_assert!(self.entries.windows(2).all(|w| w[0].name < w[1].name));
        let entries = self
            .entries
            .iter()
            .map(|e| {
                Value::Array(vec![
                    Value::Bytes(e.name.clone()),
                    int(e.kind as u64),
                    int(e.mode as u64),
                    int(e.size),
                    Value::Bytes(e.target.clone()),
                    e.mtime_ns.map(sint).unwrap_or(Value::Null),
                ])
            })
            .collect();
        to_cbor(&Value::Array(vec![int(FORMAT_VERSION), Value::Array(entries)]))
    }

    pub fn decode(b: &[u8]) -> Result<Self> {
        let v = from_cbor(b)?;
        let f = arr(&v).context("tree")?;
        check_version(f, "tree")?;
        if f.len() != 2 {
            bail!("tree must have 2 fields");
        }
        let mut entries = Vec::new();
        for e in arr(&f[1])? {
            let g = arr(e)?;
            if g.len() != 6 {
                bail!("tree entry must have 6 fields");
            }
            entries.push(TreeEntry {
                name: bytes_of(&g[0])?.clone(),
                kind: EntryKind::from_u64(u64_of(&g[1])?)?,
                mode: u64_of(&g[2])? as u32,
                size: u64_of(&g[3])?,
                target: bytes_of(&g[4])?.clone(),
                mtime_ns: if g[5].is_null() { None } else { Some(i64_of(&g[5])?) },
            });
        }
        if !entries.windows(2).all(|w| w[0].name < w[1].name) {
            bail!("tree entries are not strictly sorted");
        }
        Ok(Tree { entries })
    }

    pub fn id(&self) -> ObjectId {
        ObjectId::for_object(Kind::Tree, &self.encode())
    }
}

// ---------- Commit ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuthorKind {
    Human = 0,
    Agent = 1,
    Device = 2,
    System = 3,
}

impl AuthorKind {
    fn from_u64(n: u64) -> Result<Self> {
        Ok(match n {
            0 => AuthorKind::Human,
            1 => AuthorKind::Agent,
            2 => AuthorKind::Device,
            3 => AuthorKind::System,
            _ => bail!("unknown author kind {n}"),
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            AuthorKind::Human => "human",
            AuthorKind::Agent => "agent",
            AuthorKind::Device => "device",
            AuthorKind::System => "system",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Author {
    pub kind: AuthorKind,
    pub id: String,
    pub name: String,
    pub version: Option<String>,
}

impl Author {
    pub fn human(name: impl Into<String>) -> Self {
        let name = name.into();
        Author { kind: AuthorKind::Human, id: name.clone(), name, version: None }
    }

    pub fn system() -> Self {
        Author { kind: AuthorKind::System, id: "ledger".into(), name: "ledger".into(), version: None }
    }

    pub fn agent(name: impl Into<String>) -> Self {
        let name = name.into();
        Author { kind: AuthorKind::Agent, id: name.clone(), name, version: None }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Commit {
    pub tree: [u8; 32],
    pub parents: Vec<[u8; 32]>,
    pub author: Author,
    pub session: Option<u64>,
    /// RFC 3339 timestamp.
    pub time: String,
    pub message: String,
    /// Sorted key/value pairs (e.g. agent command, restore source).
    pub meta: Vec<(String, String)>,
}

impl Commit {
    pub fn tree_id(&self) -> ObjectId {
        ObjectId::new(Kind::Tree, self.tree)
    }

    pub fn parent_ids(&self) -> Vec<ObjectId> {
        self.parents.iter().map(|h| ObjectId::new(Kind::Commit, *h)).collect()
    }

    pub fn meta_get(&self, key: &str) -> Option<&str> {
        self.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut meta = self.meta.clone();
        meta.sort();
        to_cbor(&Value::Array(vec![
            int(FORMAT_VERSION),
            Value::Bytes(self.tree.to_vec()),
            Value::Array(self.parents.iter().map(|p| Value::Bytes(p.to_vec())).collect()),
            Value::Array(vec![
                int(self.author.kind as u64),
                Value::Text(self.author.id.clone()),
                Value::Text(self.author.name.clone()),
                self.author.version.clone().map(Value::Text).unwrap_or(Value::Null),
            ]),
            self.session.map(int).unwrap_or(Value::Null),
            Value::Text(self.time.clone()),
            Value::Text(self.message.clone()),
            Value::Array(
                meta.into_iter()
                    .map(|(k, v)| Value::Array(vec![Value::Text(k), Value::Text(v)]))
                    .collect(),
            ),
            Value::Null, // signature slot (§4.4), unused in v1
        ]))
    }

    pub fn decode(b: &[u8]) -> Result<Self> {
        let v = from_cbor(b)?;
        let f = arr(&v).context("commit")?;
        check_version(f, "commit")?;
        if f.len() != 9 {
            bail!("commit must have 9 fields");
        }
        let a = arr(&f[3])?;
        if a.len() != 4 {
            bail!("author must have 4 fields");
        }
        let meta = arr(&f[7])?
            .iter()
            .map(|p| {
                let kv = arr(p)?;
                if kv.len() != 2 {
                    bail!("meta pair must have 2 fields");
                }
                Ok((text_of(&kv[0])?, text_of(&kv[1])?))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Commit {
            tree: hash_of(&f[1])?,
            parents: arr(&f[2])?.iter().map(hash_of).collect::<Result<_>>()?,
            author: Author {
                kind: AuthorKind::from_u64(u64_of(&a[0])?)?,
                id: text_of(&a[1])?,
                name: text_of(&a[2])?,
                version: opt_text(&a[3])?,
            },
            session: if f[4].is_null() { None } else { Some(u64_of(&f[4])?) },
            time: text_of(&f[5])?,
            message: text_of(&f[6])?,
            meta,
        })
    }

    pub fn id(&self) -> ObjectId {
        ObjectId::for_object(Kind::Commit, &self.encode())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tree() -> Tree {
        Tree {
            entries: vec![
                TreeEntry {
                    name: b"a.txt".to_vec(),
                    kind: EntryKind::File,
                    mode: 0o644,
                    size: 5,
                    target: vec![7; 32],
                    mtime_ns: Some(1_700_000_000_000_000_000),
                },
                TreeEntry {
                    name: b"link".to_vec(),
                    kind: EntryKind::Symlink,
                    mode: 0o777,
                    size: 0,
                    target: b"a.txt".to_vec(),
                    mtime_ns: None,
                },
            ],
        }
    }

    #[test]
    fn tree_roundtrip_and_determinism() {
        let t = sample_tree();
        let enc = t.encode();
        assert_eq!(Tree::decode(&enc).unwrap(), t);
        assert_eq!(t.encode(), enc);
    }

    #[test]
    fn manifest_roundtrip() {
        let m = Manifest {
            size: 10,
            profile: "doc".into(),
            chunks: vec![ChunkRef { hash: [1; 32], len: 4 }, ChunkRef { hash: [2; 32], len: 6 }],
            children: vec![],
        };
        assert_eq!(Manifest::decode(&m.encode()).unwrap(), m);
    }

    #[test]
    fn commit_roundtrip_meta_sorted() {
        let c = Commit {
            tree: [9; 32],
            parents: vec![[8; 32]],
            author: Author::agent("claude"),
            session: Some(3),
            time: "2026-11-28T12:00:00Z".into(),
            message: "hello".into(),
            meta: vec![("z".into(), "1".into()), ("a".into(), "2".into())],
        };
        let d = Commit::decode(&c.encode()).unwrap();
        assert_eq!(d.meta[0].0, "a");
        // Same logical commit with meta in a different order has the same ID.
        let mut c2 = c.clone();
        c2.meta.reverse();
        assert_eq!(c.id(), c2.id());
    }

    #[test]
    fn rejects_unknown_version() {
        let bad = to_cbor(&Value::Array(vec![int(99), Value::Array(vec![])]));
        assert!(Tree::decode(&bad).is_err());
    }

    #[test]
    fn rejects_unsorted_tree() {
        let mut t = sample_tree();
        t.entries.reverse();
        let entries: Vec<Value> = t
            .entries
            .iter()
            .map(|e| {
                Value::Array(vec![
                    Value::Bytes(e.name.clone()),
                    int(e.kind as u64),
                    int(e.mode as u64),
                    int(e.size),
                    Value::Bytes(e.target.clone()),
                    Value::Null,
                ])
            })
            .collect();
        let enc = to_cbor(&Value::Array(vec![int(1), Value::Array(entries)]));
        assert!(Tree::decode(&enc).is_err());
    }
}
