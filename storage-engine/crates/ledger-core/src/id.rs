//! Object identifiers (ARCHITECTURE.md §3.1).
//!
//! * Chunks: `BLAKE3(plaintext)`, with no domain prefix, so a chunk ID is the
//!   standard BLAKE3 root and Bao outboards can verify byte ranges against it.
//! * Structured objects (manifest, tree, commit): `BLAKE3(kind_byte ‖ cbor)`.
//!
//! * Encrypted repositories (specs/formats.md §10): the same computations in
//!   BLAKE3 *keyed* mode under the repository's `id_key`, so equal content in
//!   two repositories has unrelated IDs and IDs reveal nothing without the key.
//!   Chunks still have no domain prefix: the keyed root is what keyed Bao
//!   outboards verify against.
//!
//! Text form: `<prefix>_<base32-lowercase, no padding>`, e.g. `k_…` for commits.

use anyhow::{anyhow, bail, Result};
use data_encoding::{BASE32_NOPAD, HEXLOWER};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Kind {
    Chunk = 1,
    Manifest = 2,
    Tree = 3,
    Commit = 4,
}

impl Kind {
    pub fn prefix(self) -> char {
        match self {
            Kind::Chunk => 'c',
            Kind::Manifest => 'm',
            Kind::Tree => 't',
            Kind::Commit => 'k',
        }
    }

    pub fn from_prefix(c: char) -> Option<Kind> {
        Some(match c {
            'c' => Kind::Chunk,
            'm' => Kind::Manifest,
            't' => Kind::Tree,
            'k' => Kind::Commit,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ObjectId {
    kind: Kind,
    hash: [u8; 32],
}

impl ObjectId {
    pub fn new(kind: Kind, hash: [u8; 32]) -> Self {
        Self { kind, hash }
    }

    /// ID of a data chunk: plain BLAKE3 of the plaintext (Bao-compatible).
    pub fn for_chunk(plaintext: &[u8]) -> Self {
        Self::new(Kind::Chunk, *blake3::hash(plaintext).as_bytes())
    }

    /// ID of a structured object: BLAKE3 of the kind byte followed by its encoding.
    pub fn for_object(kind: Kind, encoded: &[u8]) -> Self {
        Self::for_object_keyed(None, kind, encoded)
    }

    /// Chunk ID in a repository with ID key `key` (keyed BLAKE3 of the
    /// plaintext), or the plain [`Self::for_chunk`] ID if `key` is None.
    pub fn for_chunk_keyed(key: Option<&[u8; 32]>, plaintext: &[u8]) -> Self {
        match key {
            None => Self::for_chunk(plaintext),
            Some(k) => Self::new(Kind::Chunk, *blake3::keyed_hash(k, plaintext).as_bytes()),
        }
    }

    /// Structured-object ID, keyed by `key` when the repository is encrypted.
    pub fn for_object_keyed(key: Option<&[u8; 32]>, kind: Kind, encoded: &[u8]) -> Self {
        assert!(kind != Kind::Chunk, "chunks use for_chunk");
        let mut h = match key {
            None => blake3::Hasher::new(),
            Some(k) => blake3::Hasher::new_keyed(k),
        };
        h.update(&[kind as u8]);
        h.update(encoded);
        Self::new(kind, *h.finalize().as_bytes())
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    pub fn hash(&self) -> &[u8; 32] {
        &self.hash
    }

    pub fn hex(&self) -> String {
        HEXLOWER.encode(&self.hash)
    }

    /// Short human form: prefix plus the first 12 base32 characters.
    pub fn short(&self) -> String {
        let s = self.to_string();
        s[..14].to_string()
    }

    pub fn parse(s: &str) -> Result<Self> {
        let mut chars = s.chars();
        let prefix = chars.next().ok_or_else(|| anyhow!("empty object id"))?;
        let kind = Kind::from_prefix(prefix).ok_or_else(|| anyhow!("unknown id prefix in {s:?}"))?;
        if chars.next() != Some('_') {
            bail!("malformed object id {s:?}");
        }
        let body = s[2..].to_ascii_uppercase();
        let bytes = BASE32_NOPAD
            .decode(body.as_bytes())
            .map_err(|e| anyhow!("malformed object id {s:?}: {e}"))?;
        let hash: [u8; 32] = bytes
            .try_into()
            .map_err(|_| anyhow!("object id {s:?} is not 32 bytes"))?;
        Ok(Self::new(kind, hash))
    }
}

impl fmt::Display for ObjectId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let body = BASE32_NOPAD.encode(&self.hash).to_ascii_lowercase();
        write!(f, "{}_{}", self.kind.prefix(), body)
    }
}

impl fmt::Debug for ObjectId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.short())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_id_is_plain_blake3() {
        let id = ObjectId::for_chunk(b"hello");
        assert_eq!(id.hash(), blake3::hash(b"hello").as_bytes());
    }

    #[test]
    fn roundtrip_text_form() {
        let id = ObjectId::for_object(Kind::Commit, b"x");
        let s = id.to_string();
        assert!(s.starts_with("k_"));
        assert_eq!(s.len(), 2 + 52);
        assert_eq!(ObjectId::parse(&s).unwrap(), id);
    }

    #[test]
    fn domain_separation() {
        let a = ObjectId::for_object(Kind::Tree, b"same");
        let b = ObjectId::for_object(Kind::Commit, b"same");
        assert_ne!(a.hash(), b.hash());
    }

    /// Test vectors pinned in specs/formats.md. If these change, the format changed.
    #[test]
    fn test_vectors() {
        assert_eq!(
            ObjectId::for_chunk(b"").hex(),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            ObjectId::for_object(Kind::Tree, b"").hex(),
            HEXLOWER.encode(blake3::hash(&[3u8]).as_bytes())
        );
    }
}
