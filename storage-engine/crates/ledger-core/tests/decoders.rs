//! Fuzz-style robustness tests for every decoder of untrusted bytes.
//!
//! Stored objects and pack files come from disk (or, later, from remote
//! storage) and may be corrupt or hostile. Decoders must return errors: never
//! panic, and never allocate memory based on a length the input merely claims.
//! The second property is enforced by a global allocator that refuses any
//! single allocation above [`ALLOC_LIMIT`]; a refused allocation aborts the
//! test binary, which makes such bugs impossible to miss.

mod common;

use common::Rng;
use ledger_core::frame::{self, Stage};
use ledger_core::objects::{Author, ChunkRef, Commit, EntryKind, Manifest, Tree, TreeEntry};
use ledger_core::store::{parse_pack_index, ObjectStore};
use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// No decoder in these tests legitimately needs more than this at once.
const ALLOC_LIMIT: usize = 256 << 20;

struct Guard;

unsafe impl GlobalAlloc for Guard {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if l.size() > ALLOC_LIMIT {
            return std::ptr::null_mut();
        }
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if l.size() > ALLOC_LIMIT {
            return std::ptr::null_mut();
        }
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        if new > ALLOC_LIMIT {
            return std::ptr::null_mut();
        }
        System.realloc(p, l, new)
    }
}

#[global_allocator]
static GUARD: Guard = Guard;

/// Run `f` on `input`; a panic fails the test with the offending input.
fn no_panic(what: &str, input: &[u8], f: impl FnOnce(&[u8])) {
    if catch_unwind(AssertUnwindSafe(|| f(input))).is_err() {
        let hex: String = input.iter().take(256).map(|b| format!("{b:02x}")).collect();
        panic!("{what} panicked on {} input bytes: {hex}", input.len());
    }
}

fn all_frame_decoders(b: &[u8]) {
    let _ = frame::parse_header(b);
    let _ = frame::decode_chunk(b);
    let _ = frame::decode_range(b, 0, 1);
    let _ = frame::decode_range(b, 1 << 20, 7);
    let _ = frame::decode_range(b, u64::MAX - 1, 1);
    let _ = frame::decode_range(b, 3, u64::MAX);
}

fn all_object_decoders(b: &[u8]) {
    let _ = Manifest::decode(b);
    let _ = Tree::decode(b);
    let _ = Commit::decode(b);
}

/// Random mutations of a valid input: bit flips, overwrites with extreme
/// values, truncation, extension.
fn mutate(rng: &mut Rng, valid: &[u8]) -> Vec<u8> {
    let mut b = valid.to_vec();
    for _ in 0..1 + rng.below(4) {
        if b.is_empty() {
            b.push(0);
        }
        match rng.below(6) {
            0 => {
                let i = rng.below(b.len());
                b[i] ^= 1 << rng.below(8);
            }
            1 => {
                let i = rng.below(b.len());
                b[i] = *rng.pick(&[0x00, 0xff, 0x7f, 0x80, 0x1b, 0x9f, 0xbf]);
            }
            2 => {
                // Overwrite 1–8 bytes with an extreme integer (length claims).
                let v = if rng.chance(50) {
                    *rng.pick(&[u64::MAX, u64::MAX / 2, 1 << 32, u32::MAX as u64, 0, 1 << 40])
                } else {
                    rng.next_u64()
                };
                let n = 1 + rng.below(8);
                let i = rng.below(b.len());
                for (k, byte) in v.to_le_bytes().iter().take(n).enumerate() {
                    if let Some(x) = b.get_mut(i + k) {
                        *x = *byte;
                    }
                }
            }
            3 => b.truncate(rng.below(b.len() + 1)),
            4 => {
                let n = rng.below(64);
                b.extend(rng.bytes(n))
            }
            _ => {
                let i = rng.below(b.len());
                b.insert(i, rng.next_u64() as u8);
            }
        }
    }
    b
}

fn valid_chunks() -> Vec<Vec<u8>> {
    let text: Vec<u8> = (0..700_000).map(|i| b"the quick brown fox "[i % 20]).collect();
    vec![
        frame::encode_chunk(b"hello", &[Stage::Zstd(3)], None).unwrap(),
        frame::encode_chunk(&text[..5000], &[Stage::Zstd(3)], None).unwrap(),
        frame::encode_chunk(&text, &[Stage::ByteGroup(2), Stage::Zstd(3)], Some(frame::LARGE_FRAME_SIZE)).unwrap(),
        frame::encode_chunk(&text[..3000], &[Stage::ByteGroup(3)], Some(1000)).unwrap(),
        frame::encode_chunk(&[], &[], None).unwrap(),
    ]
}

fn valid_objects() -> Vec<Vec<u8>> {
    let m = Manifest {
        size: 10,
        profile: "doc".into(),
        chunks: vec![ChunkRef { hash: [1; 32], len: 4 }, ChunkRef { hash: [2; 32], len: 6 }],
        children: vec![],
    };
    let t = Tree {
        entries: vec![
            TreeEntry { name: b"a".to_vec(), kind: EntryKind::File, mode: 0o644, size: 5, target: vec![7; 32], mtime_ns: Some(-5) },
            TreeEntry { name: b"b".to_vec(), kind: EntryKind::Symlink, mode: 0o777, size: 0, target: b"a".to_vec(), mtime_ns: None },
        ],
    };
    let c = Commit {
        tree: [9; 32],
        parents: vec![[8; 32]],
        author: Author::agent("bot"),
        session: Some(3),
        time: "2026-11-28T12:00:00Z".into(),
        message: "hello".into(),
        meta: vec![("k".into(), "v".into())],
    };
    vec![m.encode(), t.encode(), c.encode()]
}

#[test]
fn frame_decoders_survive_random_and_mutated_input() {
    let mut rng = Rng::new(1);
    for _ in 0..3000 {
        let n = rng.below(200);
        let mut b = rng.bytes(n);
        if rng.chance(50) && b.len() >= 5 {
            b[..4].copy_from_slice(frame::MAGIC);
            b[4] = frame::VERSION;
        }
        no_panic("frame decoder (random)", &b, all_frame_decoders);
    }
    let valid = valid_chunks();
    for _ in 0..4000 {
        let base = rng.pick(&valid).clone();
        let b = mutate(&mut rng, &base);
        no_panic("frame decoder (mutated)", &b, all_frame_decoders);
    }
}

/// Hand-built headers with hostile length fields.
#[test]
fn frame_header_length_claims_are_checked() {
    fn header(frame_size: u32, raw_len: u64, pipe: &[u8], count: u32, table: &[(u64, u32)], data: &[u8]) -> Vec<u8> {
        let mut b = frame::MAGIC.to_vec();
        b.extend([frame::VERSION, 0, 0, 0]);
        b.extend(frame_size.to_le_bytes());
        b.extend(raw_len.to_le_bytes());
        b.extend((pipe.len() as u16).to_le_bytes());
        b.extend(pipe);
        b.extend(count.to_le_bytes());
        for (o, l) in table {
            b.extend(o.to_le_bytes());
            b.extend(l.to_le_bytes());
        }
        b.extend(data);
        b
    }
    let empty_pipe = [0x80u8]; // CBOR []
    let zstd_pipe = {
        let enc = frame::encode_chunk(&[b'a'; 4096], &[Stage::Zstd(3)], None).unwrap();
        let h = frame::parse_header(&enc).unwrap();
        assert_eq!(h.stages, vec![Stage::Zstd(3)]);
        enc[22..h.data_offset - 4 - 12].to_vec()
    };
    let tiny_zstd = zstd::bulk::compress(b"abc", 3).unwrap();
    let cases = [
        // frame_size 0 with data: division by zero in range reads.
        header(0, 3, &empty_pipe, 3, &[(0, 1), (1, 1), (2, 1)], b"abc"),
        // A frame count of 4 billion: the table must not be preallocated.
        header(1, u32::MAX as u64, &empty_pipe, u32::MAX, &[], b""),
        // Offsets that overflow when added to the data offset.
        header(3, 3, &empty_pipe, 1, &[(u64::MAX - 2, 3)], b"abc"),
        header(3, 3, &empty_pipe, 1, &[(u64::MAX, u32::MAX)], b"abc"),
        // Huge raw_len and frame_size claims backed by three bytes of zstd.
        header(u32::MAX, u32::MAX as u64, &zstd_pipe, 1, &[(0, tiny_zstd.len() as u32)], &tiny_zstd),
        header(u32::MAX, u64::MAX, &zstd_pipe, 2, &[], b""),
        // Raw frame whose stored length disagrees with its plaintext length.
        header(1 << 30, 1 << 30, &empty_pipe, 1, &[(0, 3)], b"abc"),
    ];
    for b in &cases {
        no_panic("hostile header", b, |b| {
            all_frame_decoders(b);
            assert!(frame::decode_chunk(b).is_err());
        });
    }
}

#[test]
fn object_decoders_survive_random_and_mutated_input() {
    let mut rng = Rng::new(2);
    for _ in 0..3000 {
        let n = rng.below(120);
        let b = rng.bytes(n);
        no_panic("object decoder (random)", &b, all_object_decoders);
    }
    let valid = valid_objects();
    for _ in 0..6000 {
        let base = rng.pick(&valid).clone();
        let b = mutate(&mut rng, &base);
        no_panic("object decoder (mutated)", &b, all_object_decoders);
    }
    // CBOR headers claiming enormous arrays, byte strings and nesting.
    let hostile: Vec<Vec<u8>> = vec![
        vec![0x9b, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],             // array of 2^64-1
        vec![0x82, 0x01, 0x9b, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00], // tree with 2^44 entries
        vec![0x5b, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00],             // 2^44-byte string
        vec![0x7b, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],             // huge text
        vec![0x81; 100_000],                                                   // deep nesting
        vec![0x9f; 100_000],                                                   // deep indefinite nesting
    ];
    for b in &hostile {
        no_panic("object decoder (hostile CBOR)", b, all_object_decoders);
    }
}

fn valid_pack() -> (tempfile::TempDir, Vec<u8>) {
    let dir = tempfile::tempdir().unwrap();
    {
        let s = ObjectStore::local(dir.path()).unwrap();
        for i in 0..20 {
            s.put_chunk(format!("object {i}").as_bytes(), &[], None).unwrap();
        }
        s.sync().unwrap();
    }
    let pack = fs::read_dir(dir.path().join("packs")).unwrap().next().unwrap().unwrap().path();
    let bytes = fs::read(&pack).unwrap();
    fs::remove_file(pack).unwrap();
    (dir, bytes)
}

#[test]
fn pack_index_parser_survives_mutated_input() {
    let (_dir, pack) = valid_pack();
    let n = pack.len();
    let footer = &pack[n - 48..];
    let off = u64::from_le_bytes(footer[..8].try_into().unwrap()) as usize;
    let index = &pack[off..n - 48];
    let mut rng = Rng::new(3);
    for _ in 0..3000 {
        let f = mutate(&mut rng, footer);
        let i = mutate(&mut rng, index);
        no_panic("parse_pack_index", &[f.as_slice(), &i].concat(), |_| {
            let _ = parse_pack_index(&f, &i);
            let _ = parse_pack_index(&f, index);
            let _ = parse_pack_index(footer, &i);
        });
    }
}

/// Damaged or hostile pack files on disk: opening the store reports them and
/// carries on; reading an object never panics or over-allocates.
#[test]
fn hostile_pack_files_are_reported_not_fatal() {
    let (dir, pack) = valid_pack();
    let n = pack.len();
    let index_offset = u64::from_le_bytes(pack[n - 48..n - 40].try_into().unwrap()) as usize;
    let mut rng = Rng::new(4);
    let packs = dir.path().join("packs");

    // A pack whose (correctly checksummed) index points past its data.
    let mut forged = pack[..index_offset].to_vec();
    let count = 1u32;
    let mut index = count.to_le_bytes().to_vec();
    index.push(1);
    index.extend([0u8; 32]);
    index.extend((index_offset as u64 - 3).to_le_bytes());
    index.extend(u32::MAX.to_le_bytes());
    forged.extend(&index);
    forged.extend((index_offset as u64).to_le_bytes());
    forged.extend((index.len() as u32).to_le_bytes());
    forged.extend(blake3::hash(&index).as_bytes());
    forged.extend(b"LGPE");
    let mut footer_overflow = pack.clone();
    footer_overflow[n - 48..n - 40].copy_from_slice(&u64::MAX.to_le_bytes());

    let mut cases = vec![forged, footer_overflow, pack[..n / 2].to_vec(), vec![], b"LGP1".to_vec()];
    for _ in 0..300 {
        cases.push(mutate(&mut rng, &pack));
    }
    for (i, bytes) in cases.iter().enumerate() {
        fs::write(packs.join(format!("{i:064x}.pack")), bytes).unwrap();
    }
    no_panic("ObjectStore::local over hostile packs", b"", |_| {
        let s = ObjectStore::local(dir.path()).unwrap();
        for p in s.packs() {
            for (id, _, _) in &p.entries {
                if id.kind() == ledger_core::Kind::Chunk {
                    let _ = s.get_chunk(id);
                    let _ = s.get_chunk_range(id, 0, 1);
                } else {
                    let _ = s.get_object(id);
                }
            }
        }
        assert!(!s.load_errors().is_empty());
    });
}

// ----- delta frames and Bao outboards (added after both features merged) -----

use ledger_core::{outboard, ObjectId};
use std::collections::BTreeMap;

#[test]
fn delta_frames_survive_random_and_mutated_input() {
    let mut rng = Rng::new(0xde17a);
    let base: Vec<u8> = (0..600_000u32).map(|i| (i.wrapping_mul(31) >> 3) as u8).collect();
    let mut target = base.clone();
    for i in (0..target.len()).step_by(997) {
        target[i] ^= 0x5a;
    }
    let base_id = ObjectId::for_chunk(&base);
    let valid = vec![
        frame::encode_delta_chunk(&target, &base_id, &base, &[Stage::ByteGroup(2), Stage::Zstd(3)], None).unwrap(),
        frame::encode_delta_chunk(&target, &base_id, &base, &[Stage::ByteGroup(2), Stage::Zstd(3)], Some(frame::LARGE_FRAME_SIZE)).unwrap(),
    ];
    for v in &valid {
        assert_eq!(frame::decode_delta_chunk(v, &base).unwrap(), target);
        // Plain decoders must refuse delta chunks rather than mis-decode them.
        assert!(frame::decode_chunk(v).is_err());
        for _ in 0..400 {
            let m = mutate(&mut rng, v);
            no_panic("decode_delta_chunk", &m, |b| {
                let _ = frame::decode_delta_chunk(b, &base);
                let _ = frame::decode_delta_chunk(b, &base[..base.len() / 3]);
                let _ = frame::decode_delta_chunk(b, &[]);
                let _ = frame::peek_header(b);
            });
        }
    }
}

#[test]
fn outboard_parsing_and_verification_never_panic() {
    let mut rng = Rng::new(0x0b0a);
    let data: Vec<u8> = (0..300_000u32).map(|i| (i % 253) as u8).collect();
    let (root, ob) = outboard::build(&data);
    let n = data.len() as u64;
    for _ in 0..500 {
        let m = mutate(&mut rng, &ob);
        no_panic("outboard::parse_header", &m, |b| {
            let _ = outboard::parse_header(b);
        });
        // Verify random ranges against nodes taken from the mutated outboard.
        let start = rng.below(n as usize) as u64;
        let end = (start + 1 + rng.below(70_000) as u64).min(n);
        let (gs, ge) = outboard::group_range(n, start, end);
        let mut nodes = BTreeMap::new();
        for idx in outboard::needed_nodes(n, gs, ge) {
            let at = outboard::node_offset(idx) as usize;
            if let Some(slice) = m.get(at..at + outboard::NODE_LEN) {
                nodes.insert(idx, slice.try_into().unwrap());
            }
        }
        let ok = catch_unwind(AssertUnwindSafe(|| {
            outboard::verify_range(&root, n, &nodes, gs, &data[gs as usize..ge as usize]).is_ok()
        }))
        .expect("verify_range panicked");
        // A mutated outboard may still verify only if the nodes it needed are intact.
        if ok {
            for (idx, node) in &nodes {
                let at = outboard::node_offset(*idx) as usize;
                assert_eq!(&ob[at..at + outboard::NODE_LEN], node.as_slice(), "accepted a tampered node");
            }
        }
    }
    // Hostile length claims (raw_len comes from an untrusted chunk header):
    // node lists for a small range stay small and never panic, however large
    // the claimed chunk. (A whole-range request is legitimately proportional
    // to the bytes requested, so it isn't tested here.)
    for raw_len in [0u64, 1, 2, n + 1, 1 << 40, 1 << 62, u64::MAX] {
        for start in [0u64, raw_len / 2, raw_len.saturating_sub(1)] {
            let end = start.saturating_add(70_000).min(raw_len);
            let nodes = catch_unwind(|| outboard::needed_nodes(raw_len, start, end)).expect("needed_nodes panicked");
            assert!(nodes.len() <= 2 * 64 + 16, "{} nodes for a 70 KB range of a {raw_len}-byte chunk", nodes.len());
        }
    }
}
