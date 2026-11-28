//! Bao outboards: verified range reads of large chunks (ARCHITECTURE.md §3.1).
//!
//! A chunk ID is the standard BLAKE3 root of the plaintext. BLAKE3 is a binary
//! Merkle tree over 1 KiB chunks; an *outboard* stores the interior nodes of
//! that tree so any byte range can be checked against the root without
//! hashing the rest of the chunk.
//!
//! **Implementation choice.** This uses `blake3::hazmat` (in the `blake3` we
//! already depend on) rather than the `bao` or `bao-tree` crates:
//! * `bao` (the original crate) only supports 1 KiB granularity, which costs
//!   about 6% of the chunk size (§17 q7).
//! * `bao-tree` supports chunk groups, but brings its own I/O traits,
//!   range-set types and (for async) tokio, for something that is ~150 lines
//!   here and has to fit our `Backend` range reads anyway.
//! * `hazmat` exposes exactly the primitives needed (subtree chaining values
//!   at an input offset, parent merges, root finalization), also supports the
//!   keyed mode encrypted repositories will need (§9), and keeps the hashing
//!   code in one crate. The root it produces is checked against
//!   `blake3::hash` in the tests below, and the outboard body was checked
//!   byte-for-byte against `bao-tree` 0.17 (`PreOrderMemOutboard`, block
//!   size 4) for lengths from 0 to 16 MiB; `tests/format_vectors.rs` pins it.
//!
//! **Granularity.** Leaves are 16 KiB *groups* (16 BLAKE3 chunks), the §17 q7
//! lean: one 64-byte parent node per 16 KiB, i.e. 0.39% of the chunk size
//! (64 KiB for a 16 MiB chunk). Verification works on whole groups, so a range
//! read hashes at most 2 × 16 KiB more than it returns.
//!
//! **Keyed mode** (encrypted repositories, specs/formats.md §11.5): chunk IDs
//! are keyed BLAKE3 roots, so every function here takes an optional ID key.
//! Keyed BLAKE3 is the same tree with the key as IV, so the outboard shape is
//! identical; only the chaining values differ. `ObjectStore` additionally
//! encrypts the node bytes at rest (they are keyed CVs of plaintext groups and
//! would reveal which 16 KiB groups two chunks share).
//!
//! **Layout** (specs/formats.md §9): a 16-byte header, then the parent nodes
//! in pre-order, each `left_cv ‖ right_cv` (64 bytes). The body is the same as
//! a `bao-tree` pre-order outboard with block size 4 (16 KiB groups).

use anyhow::{bail, Result};
use blake3::hazmat::{left_subtree_len, merge_subtrees_non_root, merge_subtrees_root, ChainingValue, HasherExt, Mode};
use std::collections::BTreeMap;

pub const MAGIC: &[u8; 4] = b"LGO1";
pub const VERSION: u8 = 1;
pub const HEADER_LEN: usize = 16;
/// Leaves are 2^GROUP_LOG BLAKE3 chunks (16 KiB). The only value v1 writes or reads.
pub const GROUP_LOG: u8 = 4;
pub const GROUP_LEN: u64 = (blake3::CHUNK_LEN as u64) << GROUP_LOG;
/// Bytes per parent node: left and right chaining values.
pub const NODE_LEN: usize = 64;

/// Number of groups (leaves) in `len` bytes; an empty chunk has one empty leaf.
fn groups(len: u64) -> u64 {
    len.div_ceil(GROUP_LEN).max(1)
}

/// Byte offset of parent node `idx` in the outboard.
pub fn node_offset(idx: usize) -> u64 {
    (HEADER_LEN + idx * NODE_LEN) as u64
}

/// Total outboard size for a chunk of `raw_len` bytes.
pub fn outboard_len(raw_len: u64) -> u64 {
    node_offset((groups(raw_len) - 1) as usize)
}

/// The BLAKE3 ID key, if any (None: standard hash mode).
type Key<'a> = Option<&'a [u8; 32]>;

fn hasher(key: Key) -> blake3::Hasher {
    match key {
        None => blake3::Hasher::new(),
        Some(k) => blake3::Hasher::new_keyed(k),
    }
}

fn mode(key: Key<'_>) -> Mode<'_> {
    match key {
        None => Mode::Hash,
        Some(k) => Mode::KeyedHash(k),
    }
}

fn root_hash(key: Key, data: &[u8]) -> [u8; 32] {
    *hasher(key).update(data).finalize().as_bytes()
}

/// Chaining value of a non-root subtree starting at `offset`.
fn subtree_cv(key: Key, offset: u64, data: &[u8]) -> ChainingValue {
    let mut h = hasher(key);
    h.set_input_offset(offset);
    h.update(data);
    h.finalize_non_root()
}

fn merge(key: Key, l: &ChainingValue, r: &ChainingValue, is_root: bool) -> [u8; 32] {
    if is_root {
        *merge_subtrees_root(l, r, mode(key)).as_bytes()
    } else {
        merge_subtrees_non_root(l, r, mode(key))
    }
}

fn split_node(node: &[u8]) -> (ChainingValue, ChainingValue) {
    (node[..32].try_into().unwrap(), node[32..].try_into().unwrap())
}

/// Compute the outboard of `data`. Returns the BLAKE3 root (equal to
/// `blake3::hash(data)`) and the outboard bytes.
pub fn build(data: &[u8]) -> ([u8; 32], Vec<u8>) {
    build_keyed(None, data)
}

/// [`build`] in keyed mode: the root is `blake3::keyed_hash(key, data)`.
pub fn build_keyed(key: Option<&[u8; 32]>, data: &[u8]) -> ([u8; 32], Vec<u8>) {
    let mut out = vec![0u8; outboard_len(data.len() as u64) as usize];
    out[..4].copy_from_slice(MAGIC);
    out[4] = VERSION;
    out[5] = GROUP_LOG;
    out[8..16].copy_from_slice(&(data.len() as u64).to_le_bytes());
    if data.len() as u64 <= GROUP_LEN {
        return (root_hash(key, data), out);
    }
    let root = build_node(key, data, 0, 0, true, &mut out);
    (root, out)
}

/// Fill in the subtree `data` (at input `offset`, pre-order index `idx`) and
/// return its chaining value, or the root hash if `is_root`.
fn build_node(key: Key, data: &[u8], offset: u64, idx: usize, is_root: bool, out: &mut [u8]) -> [u8; 32] {
    let len = data.len() as u64;
    if len <= GROUP_LEN {
        return subtree_cv(key, offset, data);
    }
    let left_len = left_subtree_len(len);
    let (ld, rd) = data.split_at(left_len as usize);
    let l = build_node(key, ld, offset, idx + 1, false, out);
    let r = build_node(key, rd, offset + left_len, idx + groups(left_len) as usize, false, out);
    let at = node_offset(idx) as usize;
    out[at..at + 32].copy_from_slice(&l);
    out[at + 32..at + NODE_LEN].copy_from_slice(&r);
    merge(key, &l, &r, is_root)
}

/// Parse an outboard header and return the chunk length it describes.
pub fn parse_header(b: &[u8]) -> Result<u64> {
    if b.len() < HEADER_LEN || &b[..4] != MAGIC {
        bail!("bad outboard magic");
    }
    if b[4] != VERSION {
        bail!("outboard version {} not supported", b[4]);
    }
    if b[5] != GROUP_LOG || b[6..8] != [0, 0] {
        bail!("outboard group size 2^{} KiB not supported", b[5]);
    }
    let raw_len = u64::from_le_bytes(b[8..16].try_into()?);
    if raw_len > crate::frame::MAX_RAW_LEN {
        bail!("outboard claims a {raw_len}-byte chunk, over the limit");
    }
    Ok(raw_len)
}

/// Round `[start, end)` out to group boundaries (clamped to `raw_len`).
pub fn group_range(raw_len: u64, start: u64, end: u64) -> (u64, u64) {
    (start / GROUP_LEN * GROUP_LEN, end.div_ceil(GROUP_LEN).saturating_mul(GROUP_LEN).min(raw_len))
}

fn overlaps(off: u64, len: u64, range: (u64, u64)) -> bool {
    off < range.1 && range.0 < off + len
}

/// Pre-order indices (ascending) of the parent nodes needed to verify the
/// group-aligned range `[start, end)` of a chunk of `raw_len` bytes.
pub fn needed_nodes(raw_len: u64, start: u64, end: u64) -> Vec<usize> {
    fn walk(off: u64, len: u64, idx: usize, range: (u64, u64), out: &mut Vec<usize>) {
        if len <= GROUP_LEN {
            return;
        }
        out.push(idx);
        let left = left_subtree_len(len);
        if overlaps(off, left, range) {
            walk(off, left, idx + 1, range, out);
        }
        if overlaps(off + left, len - left, range) {
            walk(off + left, len - left, idx + groups(left) as usize, range, out);
        }
    }
    let mut out = Vec::new();
    // Over-long claims come only from corrupt headers; with no nodes the
    // verification fails instead of overflowing the tree arithmetic.
    if raw_len <= crate::frame::MAX_RAW_LEN {
        walk(0, raw_len, 0, (start, end), &mut out);
    }
    out
}

/// Verify `data`, the plaintext of the group-aligned range starting at
/// `start`, against `root` using the parent nodes from [`needed_nodes`].
///
/// The tree shape comes from `raw_len`. A wrong `raw_len` cannot make forged
/// bytes pass: every leaf is hashed at its input offset and every node is
/// checked against its parent, up to the root.
pub fn verify_range(root: &[u8; 32], raw_len: u64, nodes: &BTreeMap<usize, [u8; NODE_LEN]>, start: u64, data: &[u8]) -> Result<()> {
    verify_range_keyed(None, root, raw_len, nodes, start, data)
}

/// [`verify_range`] against a keyed BLAKE3 root.
pub fn verify_range_keyed(
    key: Option<&[u8; 32]>,
    root: &[u8; 32],
    raw_len: u64,
    nodes: &BTreeMap<usize, [u8; NODE_LEN]>,
    start: u64,
    data: &[u8],
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    if raw_len > crate::frame::MAX_RAW_LEN {
        bail!("chunk length {raw_len} over the limit");
    }
    let range = (start, start + data.len() as u64);
    if group_range(raw_len, range.0, range.1) != range {
        bail!("range {}..{} is not group-aligned", range.0, range.1);
    }
    verify_node(root, true, 0, raw_len, 0, &Ctx { key, nodes, start, data })
}

struct Ctx<'a> {
    key: Key<'a>,
    nodes: &'a BTreeMap<usize, [u8; NODE_LEN]>,
    start: u64,
    data: &'a [u8],
}

fn verify_node(expected: &[u8; 32], is_root: bool, off: u64, len: u64, idx: usize, cx: &Ctx) -> Result<()> {
    if len <= GROUP_LEN {
        let leaf = &cx.data[(off - cx.start) as usize..(off + len - cx.start) as usize];
        let got = if is_root { root_hash(cx.key, leaf) } else { subtree_cv(cx.key, off, leaf) };
        if got != *expected {
            bail!("integrity error: bytes {off}..{} do not match the chunk hash", off + len);
        }
        return Ok(());
    }
    let Some(node) = cx.nodes.get(&idx) else { bail!("outboard node {idx} missing") };
    let (l, r) = split_node(node);
    if merge(cx.key, &l, &r, is_root) != *expected {
        bail!("integrity error: outboard node {idx} does not match the chunk hash");
    }
    let range = (cx.start, cx.start + cx.data.len() as u64);
    let left = left_subtree_len(len);
    if overlaps(off, left, range) {
        verify_node(&l, false, off, left, idx + 1, cx)?;
    }
    if overlaps(off + left, len - left, range) {
        verify_node(&r, false, off + left, len - left, idx + groups(left) as usize, cx)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize) -> Vec<u8> {
        let mut d = vec![0u8; n];
        blake3::Hasher::new().update(b"outboard").finalize_xof().fill(&mut d);
        d
    }

    fn nodes_of(ob: &[u8], idxs: &[usize]) -> BTreeMap<usize, [u8; NODE_LEN]> {
        idxs.iter()
            .map(|&i| (i, ob[node_offset(i) as usize..node_offset(i) as usize + NODE_LEN].try_into().unwrap()))
            .collect()
    }

    fn check(d: &[u8], ob: &[u8], root: &[u8; 32], start: u64, end: u64) -> Result<()> {
        let (gs, ge) = group_range(d.len() as u64, start, end);
        let nodes = nodes_of(ob, &needed_nodes(d.len() as u64, gs, ge));
        verify_range(root, d.len() as u64, &nodes, gs, &d[gs as usize..ge as usize])
    }

    #[test]
    fn root_matches_blake3_for_many_lengths() {
        let g = GROUP_LEN as usize;
        for n in [0, 1, 1024, g - 1, g, g + 1, 2 * g, 3 * g + 5, 1 << 20, (1 << 20) + 1, 5_000_000] {
            let d = data(n);
            let (root, ob) = build(&d);
            assert_eq!(root, *blake3::hash(&d).as_bytes(), "len {n}");
            assert_eq!(ob.len() as u64, outboard_len(n as u64));
            assert_eq!(parse_header(&ob).unwrap(), n as u64);
        }
    }

    #[test]
    fn keyed_root_matches_keyed_blake3_and_verifies_ranges() {
        let key = [9u8; 32];
        let g = GROUP_LEN as usize;
        for n in [0, 5, g, g + 1, 3 * g + 5, 1 << 20] {
            let d = data(n);
            let (root, ob) = build_keyed(Some(&key), &d);
            assert_eq!(root, *blake3::keyed_hash(&key, &d).as_bytes(), "len {n}");
            // Same tree shape as unkeyed, different nodes.
            let (plain_root, plain_ob) = build(&d);
            assert_eq!(ob.len(), plain_ob.len());
            assert_ne!(root, plain_root);
            if n > g {
                assert_ne!(ob, plain_ob);
            }
        }
        let d = data(1_000_000);
        let (root, ob) = build_keyed(Some(&key), &d);
        let (gs, ge) = group_range(d.len() as u64, 300_000, 300_100);
        let nodes = nodes_of(&ob, &needed_nodes(d.len() as u64, gs, ge));
        let slice = &d[gs as usize..ge as usize];
        verify_range_keyed(Some(&key), &root, d.len() as u64, &nodes, gs, slice).unwrap();
        // Wrong key, or the unkeyed mode, fails.
        assert!(verify_range_keyed(Some(&[8u8; 32]), &root, d.len() as u64, &nodes, gs, slice).is_err());
        assert!(verify_range(&root, d.len() as u64, &nodes, gs, slice).is_err());
    }

    #[test]
    fn overhead_at_16k_groups() {
        // 16 MiB chunk (the large-profile maximum): 1023 nodes = 64 KiB = 0.39%.
        let n = 16u64 << 20;
        assert_eq!(outboard_len(n), 16 + 1023 * 64);
        assert!((outboard_len(n) as f64 / n as f64) < 0.004);
    }

    #[test]
    fn verifies_ranges_and_reads_few_nodes() {
        let d = data(3_000_001);
        let (root, ob) = build(&d);
        for (s, e) in [(0, 1), (16_383, 16_385), (1_000_000, 1_064_000), (2_999_000, 3_000_001), (0, 3_000_001)] {
            check(&d, &ob, &root, s, e).unwrap();
        }
        // A single group needs only the nodes on its path to the root.
        let path = needed_nodes(d.len() as u64, 1 << 20, (1 << 20) + GROUP_LEN);
        assert!(path.len() <= 8, "{path:?}");
        assert!(path.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn tampering_is_detected() {
        let d = data(1 << 20);
        let (root, ob) = build(&d);
        let mut bad = d.clone();
        bad[500_000] ^= 1;
        assert!(check(&bad, &ob, &root, 499_000, 501_000).is_err());
        // Other groups are unaffected.
        check(&bad, &ob, &root, 0, 1000).unwrap();
        // Any node on the path breaks verification.
        for idx in needed_nodes(d.len() as u64, 0, GROUP_LEN) {
            let mut ob2 = ob.clone();
            ob2[node_offset(idx) as usize + 7] ^= 1;
            assert!(check(&d, &ob2, &root, 0, 100).is_err(), "node {idx}");
        }
    }
}
