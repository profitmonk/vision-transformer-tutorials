//! Exhaustive small-input enumeration for the header decoders (ROB-1,
//! ROB-2). Complements the Kani harnesses in `src/kani_proofs.rs` (which
//! prove the arithmetic for all inputs but time out on the byte-level
//! parsers, see `formal/README.md`). These are tests, not proofs: they cover
//! every input in the enumerated families below, nothing else.

use ledger_core::frame::{self, MAX_RAW_LEN};
use ledger_core::outboard::{self, GROUP_LEN};
use ledger_core::store::parse_pack_index;

/// Every byte string of length 0, 1 and 2, then every truncation of `full`.
fn short_and_truncated(full: &[u8], mut f: impl FnMut(&[u8])) {
    f(&[]);
    for a in 0..=255u8 {
        f(&[a]);
        for b in 0..=255u8 {
            f(&[a, b]);
        }
    }
    for n in 0..=full.len() {
        f(&full[..n]);
    }
}

const U32S: [u32; 4] = [0, 1, 256 * 1024, u32::MAX];
const U64S: [u64; 5] = [0, 1, MAX_RAW_LEN, MAX_RAW_LEN + 1, u64::MAX];

/// Pipelines: every 0-, 1- and 2-byte CBOR string, plus the valid ones and
/// near-misses.
fn pipelines() -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = vec![vec![]];
    for a in 0..=255u8 {
        v.push(vec![a]);
    }
    for a in [0x81u8, 0x82, 0x9f, 0xa0] {
        for b in 0..=255u8 {
            v.push(vec![a, b]);
        }
    }
    // [["zstd", 3]], [["bg", 4], ["zstd", 19]], [["zstd", 99]], [["bg", 0]]
    v.push(vec![0x81, 0x82, 0x64, b'z', b's', b't', b'd', 0x03]);
    v.push(vec![0x82, 0x82, 0x62, b'b', b'g', 0x04, 0x82, 0x64, b'z', b's', b't', b'd', 0x13]);
    v.push(vec![0x81, 0x82, 0x64, b'z', b's', b't', b'd', 0x18, 0x63]);
    v.push(vec![0x81, 0x82, 0x62, b'b', b'g', 0x00]);
    v.push(vec![0x81, 0x82, 0x63, b'x', b'o', b'r', 0x41, 0x00]);
    v
}

fn header(flags: u8, frame_size: u32, raw_len: u64, pipe: &[u8], pipe_len: u16, count: u32, frames: usize) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(frame::MAGIC);
    b.push(frame::VERSION);
    b.push(flags);
    b.extend_from_slice(&[0, 0]);
    b.extend_from_slice(&frame_size.to_le_bytes());
    b.extend_from_slice(&raw_len.to_le_bytes());
    b.extend_from_slice(&pipe_len.to_le_bytes());
    b.extend_from_slice(pipe);
    b.extend_from_slice(&count.to_le_bytes());
    for i in 0..frames {
        b.extend_from_slice(&(i as u64 * 7).to_le_bytes());
        b.extend_from_slice(&7u32.to_le_bytes());
    }
    b
}

fn check_frame_header(b: &[u8]) {
    if let Ok(h) = frame::parse_header(b) {
        assert!(h.frames.len() * 12 <= b.len());
        assert!(h.raw_len <= MAX_RAW_LEN);
        assert!(h.data_offset <= b.len());
    }
    let _ = frame::peek_header(b);
    let _ = frame::header_len(b);
}

#[test]
fn frame_header_decoders_on_enumerated_inputs() {
    let full = header(0, 256 * 1024, 300_000, &[0x80], 1, 2, 2);
    short_and_truncated(&full, check_frame_header);
    let pipes = pipelines();
    for pipe in &pipes {
        for pipe_len in [pipe.len() as u16, u16::MAX] {
            for &frame_size in &U32S {
                for &raw_len in &U64S {
                    for &count in &[0u32, 2, u32::MAX] {
                        for flags in [0u8, 1] {
                            let b = header(flags, frame_size, raw_len, pipe, pipe_len, count, 2);
                            check_frame_header(&b);
                            check_frame_header(&b[..b.len() - 1]);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn outboard_header_on_enumerated_inputs() {
    let mut full = Vec::from(&outboard::MAGIC[..]);
    full.extend_from_slice(&[outboard::VERSION, outboard::GROUP_LOG, 0, 0]);
    full.extend_from_slice(&5u64.to_le_bytes());
    short_and_truncated(&full, |b| {
        let _ = outboard::parse_header(b);
    });
    for v in 0..=255u8 {
        for g in 0..=255u8 {
            for &raw in &U64S {
                let mut b = full.clone();
                b[4] = v;
                b[5] = g;
                b[8..16].copy_from_slice(&raw.to_le_bytes());
                if let Ok(n) = outboard::parse_header(&b) {
                    assert!(n <= MAX_RAW_LEN);
                }
            }
        }
    }
}

#[test]
fn outboard_node_arithmetic_on_enumerated_ranges() {
    let edges = |n: u64| [0, 1, n / 2, n.saturating_sub(1), n, n + 1, u64::MAX];
    for groups in 0..=40u64 {
        for raw_len in [groups * GROUP_LEN, (groups * GROUP_LEN).saturating_sub(1), groups * GROUP_LEN + 1] {
            let parents = raw_len.div_ceil(GROUP_LEN).max(1) - 1;
            for start in edges(raw_len) {
                for end in edges(raw_len) {
                    let (lo, hi) = outboard::group_range(raw_len, start, end);
                    assert!(lo <= start && hi <= raw_len);
                    let nodes = outboard::needed_nodes(raw_len, lo, hi);
                    assert!(nodes.windows(2).all(|w| w[0] < w[1]));
                    assert!(nodes.iter().all(|&n| (n as u64) < parents));
                }
            }
        }
    }
    for raw_len in [MAX_RAW_LEN, MAX_RAW_LEN + 1, u64::MAX] {
        let _ = outboard::needed_nodes(raw_len, 0, raw_len);
    }
}

/// Footer whose checksum matches `index`, so parsing reaches the entries.
fn footer_for(index: &[u8], index_offset: u64) -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(&index_offset.to_le_bytes());
    f.extend_from_slice(&(index.len() as u32).to_le_bytes());
    f.extend_from_slice(blake3::hash(index).as_bytes());
    f.extend_from_slice(b"LGPE");
    f
}

#[test]
fn pack_index_on_enumerated_inputs() {
    let mut entry = vec![1u8];
    entry.extend_from_slice(&[7; 32]);
    entry.extend_from_slice(&8u64.to_le_bytes());
    entry.extend_from_slice(&10u32.to_le_bytes());
    for count in [0u32, 1, 2, 3, u32::MAX / 45 + 1, u32::MAX] {
        for n in 0..=3usize {
            let mut index = count.to_le_bytes().to_vec();
            for _ in 0..n {
                index.extend_from_slice(&entry);
            }
            for cut in 0..=index.len() {
                let idx = &index[..cut];
                if let Ok(e) = parse_pack_index(&footer_for(idx, 8), idx) {
                    assert_eq!(4 + e.len() * 45, idx.len());
                }
            }
            for kind in 0..=255u8 {
                let mut idx = index.clone();
                if idx.len() > 4 {
                    idx[4] = kind;
                }
                let _ = parse_pack_index(&footer_for(&idx, 8), &idx);
            }
        }
    }
    let footer = footer_for(&[], 8);
    short_and_truncated(&footer, |f| {
        let _ = parse_pack_index(f, &[]);
    });
}
