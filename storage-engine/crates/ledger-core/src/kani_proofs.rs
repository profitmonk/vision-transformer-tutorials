//! Bounded proofs (Kani) for the decoders of stored bytes: ROB-1 (no panic,
//! no arithmetic overflow, no out-of-bounds index on any input) and ROB-2
//! (allocation bounded by the input, length claims capped).
//!
//! Run: `cargo kani -p ledger-core` (see `formal/README.md`). Each harness
//! states its input bound. Kani checks every harness for panics, arithmetic
//! overflow, out-of-bounds accesses and failed assertions, for *all* inputs
//! within the bound. Inputs are bounded only where a loop or recursion
//! needs it; the arithmetic harnesses cover the full `u64` range.
//!
//! Not covered: zstd (C library) decompression and BLAKE3 hashing (Kani
//! cannot reason about the former, and the latter is irrelevant to
//! panics); those paths are covered by the fuzz-style tests in
//! `tests/decoders.rs` and by Miri.

use crate::frame::{self, MAX_RAW_LEN};
use crate::outboard::{self, GROUP_LEN};
use crate::store;

/// Error values capture a backtrace depending on an environment variable;
/// symbolically that explodes, and it is irrelevant to the decoders, so the
/// harnesses that reach error paths stub it out (`cargo kani -Z stubbing`).
fn no_backtrace() -> std::backtrace::Backtrace {
    std::backtrace::Backtrace::disabled()
}

/// Likewise, formatting an error message (integers, Unicode escaping) is
/// expensive symbolically and cannot affect the decoder's control flow: the
/// message is only ever displayed. The stub keeps the error, drops the text.
fn plain_error(_: core::fmt::Arguments) -> anyhow::Error {
    anyhow::Error::msg("")
}

/// Any byte string of at most `N` bytes.
fn bytes<const N: usize>() -> ([u8; N], usize) {
    let buf: [u8; N] = kani::any();
    let len: usize = kani::any_where(|l: &usize| *l <= N);
    (buf, len)
}

/// frame::parse_header on every input of up to 40 bytes.
#[kani::proof]
#[kani::unwind(42)]
#[kani::stub(std::backtrace::Backtrace::capture, no_backtrace)]
#[kani::stub(anyhow::__private::format_err, plain_error)]
fn frame_parse_header_any_short_input() {
    let (buf, len) = bytes::<40>();
    let b = &buf[..len];
    if let Ok(h) = frame::parse_header(b) {
        // ROB-2: the frame table is allocated only for entries actually present.
        assert!(h.frames.len() * 12 <= b.len());
        assert!(h.raw_len <= MAX_RAW_LEN);
        assert!(h.data_offset <= b.len());
    }
}

/// frame::parse_header with a well-formed fixed prefix, so the symbolic bytes
/// are spent on the claims a hostile writer controls: frame size, raw length,
/// the pipeline (CBOR, up to 12 bytes) and the frame table (up to 2 entries).
#[kani::proof]
#[kani::unwind(40)]
#[kani::stub(std::backtrace::Backtrace::capture, no_backtrace)]
#[kani::stub(anyhow::__private::format_err, plain_error)]
fn frame_parse_header_hostile_claims() {
    const PIPE: usize = 12;
    let mut b = [0u8; 22 + PIPE + 4 + 24];
    b[..4].copy_from_slice(frame::MAGIC);
    b[4] = frame::VERSION;
    let frame_size: u32 = kani::any();
    let raw_len: u64 = kani::any();
    b[8..12].copy_from_slice(&frame_size.to_le_bytes());
    b[12..20].copy_from_slice(&raw_len.to_le_bytes());
    let pipe_len: u16 = kani::any_where(|n: &u16| *n as usize <= PIPE);
    b[20..22].copy_from_slice(&pipe_len.to_le_bytes());
    let rest: [u8; PIPE + 4 + 24] = kani::any();
    b[22..].copy_from_slice(&rest);
    let len: usize = kani::any_where(|l: &usize| *l <= b.len());
    let b = &b[..len];
    if let Ok(h) = frame::parse_header(b) {
        assert!(h.frames.len() * 12 <= b.len());
        assert!(h.raw_len <= MAX_RAW_LEN);
        assert!(h.raw_len == 0 || h.frame_size > 0);
    }
    let _ = frame::peek_header(b);
}

/// frame::header_len on every prefix of up to 32 bytes: no overflow in
/// `22 + pipe_len + 4 + count * 12` for any claimed lengths.
#[kani::proof]
#[kani::unwind(34)]
#[kani::stub(std::backtrace::Backtrace::capture, no_backtrace)]
#[kani::stub(anyhow::__private::format_err, plain_error)]
fn frame_header_len_any_prefix() {
    let (buf, len) = bytes::<32>();
    let _ = frame::header_len(&buf[..len]);
}

/// store::parse_pack_entries (the part of parse_pack_index after the
/// checksum) on every index of up to 2 entries plus slack.
#[kani::proof]
#[kani::unwind(100)]
#[kani::stub(std::backtrace::Backtrace::capture, no_backtrace)]
#[kani::stub(anyhow::__private::format_err, plain_error)]
fn pack_index_entries_any_input() {
    let (buf, len) = bytes::<{ 4 + 45 * 2 + 3 }>();
    let b = &buf[..len];
    if let Ok(entries) = store::parse_pack_entries(b) {
        assert_eq!(4 + entries.len() * 45, b.len());
    }
}

/// store::parse_pack_index's footer checks on any footer, with an empty index
/// (the checksum comparison is the only BLAKE3 call).
#[kani::proof]
#[kani::unwind(52)]
#[kani::stub(std::backtrace::Backtrace::capture, no_backtrace)]
#[kani::stub(anyhow::__private::format_err, plain_error)]
fn pack_footer_any_input() {
    let (buf, len) = bytes::<50>();
    let _ = store::parse_pack_index(&buf[..len], &[]);
}

/// outboard::parse_header on every input of up to 24 bytes.
#[kani::proof]
#[kani::unwind(26)]
#[kani::stub(std::backtrace::Backtrace::capture, no_backtrace)]
#[kani::stub(anyhow::__private::format_err, plain_error)]
fn outboard_parse_header_any_input() {
    let (buf, len) = bytes::<24>();
    if let Ok(raw_len) = outboard::parse_header(&buf[..len]) {
        assert!(raw_len <= MAX_RAW_LEN);
    }
}

/// outboard::group_range for every u64 triple: no overflow, the result is
/// group-aligned at the start and never extends past raw_len.
#[kani::proof]
fn outboard_group_range_all_u64() {
    let (raw_len, start, end): (u64, u64, u64) = (kani::any(), kani::any(), kani::any());
    let (lo, hi) = outboard::group_range(raw_len, start, end);
    assert!(lo <= start && lo % GROUP_LEN == 0);
    assert!(hi <= raw_len);
}

/// One step of the outboard tree walk (needed_nodes, verify_range, build) for
/// every subtree a chunk of at most MAX_RAW_LEN bytes can have: the split is
/// strictly inside the subtree and no offset or index computation overflows.
/// Together with the bounded harness below this covers the arithmetic of the
/// recursion at every depth.
#[kani::proof]
fn outboard_tree_step_all_sizes() {
    let off: u64 = kani::any();
    let len: u64 = kani::any();
    kani::assume(len > GROUP_LEN && len <= MAX_RAW_LEN && off <= MAX_RAW_LEN - len);
    let left = blake3::hazmat::left_subtree_len(len);
    assert!(left > 0 && left < len && left % GROUP_LEN == 0);
    let right_off = off + left;
    assert!(right_off + (len - left) == off + len);
    // Pre-order index arithmetic: idx < groups(raw_len) <= 2^22.
    let idx: usize = kani::any_where(|i: &usize| *i < (1 << 22));
    let next = idx + left.div_ceil(GROUP_LEN) as usize;
    assert!(outboard::node_offset(next) < u64::MAX / 2);
}

/// outboard::needed_nodes for every chunk of up to 6 groups and every range:
/// node indices are ascending and name parent nodes that exist in the
/// outboard (so the reads they drive stay inside it).
#[kani::proof]
#[kani::unwind(8)]
fn outboard_needed_nodes_small_trees() {
    let raw_len: u64 = kani::any_where(|n: &u64| *n <= 6 * GROUP_LEN);
    let (start, end): (u64, u64) = (kani::any(), kani::any());
    let nodes = outboard::needed_nodes(raw_len, start, end);
    let parents = raw_len.div_ceil(GROUP_LEN).max(1) - 1;
    let mut prev: Option<usize> = None;
    for &n in &nodes {
        assert!((n as u64) < parents);
        assert!(prev.is_none_or(|p| p < n));
        prev = Some(n);
    }
    assert!(outboard::node_offset(nodes.last().copied().unwrap_or(0)) <= outboard::outboard_len(raw_len.max(1)));
}

/// needed_nodes on an over-long claim returns no nodes instead of walking.
#[kani::proof]
#[kani::unwind(2)]
fn outboard_needed_nodes_rejects_overlong_claims() {
    let raw_len: u64 = kani::any_where(|n: &u64| *n > MAX_RAW_LEN);
    assert!(outboard::needed_nodes(raw_len, kani::any(), kani::any()).is_empty());
}
