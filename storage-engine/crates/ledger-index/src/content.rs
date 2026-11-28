//! Reading file content for indexing and snippets.
//!
//! SRCH-6 / PLAT-2: every byte the index sees comes from the object store
//! by manifest id, verified against its chunk hashes. Nothing here takes a
//! path in the working folder, so indexing can never open (and so never
//! hydrate) a cloud placeholder file, and never sees a file that changed
//! after it was snapshotted.

use anyhow::{bail, Result};
use ledger_core::id::{Kind, ObjectId};
use ledger_core::objects::Manifest;
use ledger_core::store::ObjectStore;

fn manifest(store: &ObjectStore, id: &ObjectId) -> Result<Manifest> {
    Manifest::decode(&store.get_object(id)?)
}

/// The whole file, verified chunk by chunk.
pub fn read_all(store: &ObjectStore, id: &ObjectId) -> Result<Vec<u8>> {
    let m = manifest(store, id)?;
    let mut out = Vec::with_capacity(m.size as usize);
    read_into(store, &m, &mut out)?;
    if out.len() as u64 != m.size {
        bail!("manifest {id}: content length {} != recorded size {}", out.len(), m.size);
    }
    Ok(out)
}

fn read_into(store: &ObjectStore, m: &Manifest, out: &mut Vec<u8>) -> Result<()> {
    for c in &m.chunks {
        let data = store.get_chunk(&ObjectId::new(Kind::Chunk, c.hash))?;
        if data.len() as u64 != c.len {
            bail!("chunk length mismatch");
        }
        out.extend_from_slice(&data);
    }
    for c in &m.children {
        read_into(store, &manifest(store, &ObjectId::new(Kind::Manifest, c.hash))?, out)?;
    }
    Ok(())
}

/// Bytes `[start, start+len)` of the file (clamped to its size), reading
/// only the chunks that cover the range. Verified via outboards.
pub fn read_range(store: &ObjectStore, id: &ObjectId, start: u64, len: u64) -> Result<Vec<u8>> {
    let m = manifest(store, id)?;
    let start = start.min(m.size);
    let len = len.min(m.size - start);
    let mut out = Vec::with_capacity(len as usize);
    range_into(store, &m, start, len, &mut out)?;
    Ok(out)
}

fn range_into(store: &ObjectStore, m: &Manifest, mut at: u64, mut left: u64, out: &mut Vec<u8>) -> Result<()> {
    let children = !m.children.is_empty();
    let mut pos = 0u64;
    for r in if children { &m.children } else { &m.chunks } {
        if left == 0 {
            break;
        }
        if at < pos + r.len {
            let (s, n) = (at - pos, (pos + r.len - at).min(left));
            if children {
                range_into(store, &manifest(store, &ObjectId::new(Kind::Manifest, r.hash))?, s, n, out)?;
            } else {
                out.extend_from_slice(&store.get_chunk_range_verified(&ObjectId::new(Kind::Chunk, r.hash), s, n)?);
            }
            at += n;
            left -= n;
        }
        pos += r.len;
    }
    Ok(())
}
