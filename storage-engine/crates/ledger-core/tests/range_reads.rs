//! Verified range reads with Bao outboards (ARCHITECTURE.md §3.1).

use ledger_core::frame::{parse_header, Stage, LARGE_FRAME_SIZE};
use ledger_core::gc::{gc, GcOptions};
use ledger_core::objects::{Author, EntryKind};
use ledger_core::outboard;
use ledger_core::repo::{Repo, SnapshotOptions};
use ledger_core::store::{object_key, outboard_key, parse_object_key, parse_outboard_key, ObjectStore};
use ledger_core::{verify, Kind, ObjectId};
use std::fs;
use std::path::Path;
use std::time::Duration;

fn noise(seed: &str, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    blake3::Hasher::new().update(seed.as_bytes()).finalize_xof().fill(&mut v);
    v
}

/// Half random, half text: compressible frames and raw frames in one file.
fn mixed(seed: &str, n: usize) -> Vec<u8> {
    let mut v = noise(seed, n);
    for (i, b) in v.iter_mut().enumerate().filter(|(i, _)| (i / 300_000) % 2 == 1) {
        *b = b"frame of a log line\n"[i % 20];
    }
    v
}

/// Deterministic xorshift, so failures reproduce.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn flip(path: &Path, at: usize) {
    let mut b = fs::read(path).unwrap();
    b[at] ^= 0x40;
    fs::write(path, b).unwrap();
}

/// Absolute file offset of plaintext byte `pos` in a raw (no-pipeline) loose chunk.
fn stored_offset(store_dir: &Path, id: &ObjectId, pos: u64) -> usize {
    let raw = fs::read(store_dir.join(object_key(id))).unwrap();
    let h = parse_header(&raw).unwrap();
    assert!(h.stages.is_empty());
    let f = (pos / h.frame_size as u64) as usize;
    h.data_offset + h.frames[f].0 as usize + (pos % h.frame_size as u64) as usize
}

#[test]
fn large_chunks_get_outboards_and_verified_ranges_match() {
    let dir = tempfile::tempdir().unwrap();
    let s = ObjectStore::local(dir.path()).unwrap();
    let data = mixed("a", 5_000_000);
    let id = s.put_chunk(&data, &[Stage::Zstd(3)], Some(LARGE_FRAME_SIZE)).unwrap().id;
    // Single-frame and doc-profile chunks don't get one.
    let small = s.put_chunk(&noise("b", 200_000), &[], Some(LARGE_FRAME_SIZE)).unwrap().id;
    let doc = s.put_chunk(&noise("c", 2_000_000), &[], None).unwrap().id;
    s.sync().unwrap();

    let obs = s.outboards().unwrap();
    assert_eq!(obs.len(), 1);
    assert_eq!(obs[0].0, id);
    assert_eq!(obs[0].1.size, outboard::outboard_len(data.len() as u64));
    // Outboards and objects never show up in each other's listings.
    assert!(s.loose().unwrap().iter().all(|(id, l)| parse_outboard_key(&l.key).is_none() && id.kind() == Kind::Chunk));
    assert_eq!(parse_object_key(&outboard_key(&id)), None);
    assert_eq!(parse_outboard_key(&object_key(&id)), None);
    assert_eq!(parse_outboard_key(&outboard_key(&id)), Some(id));

    for (start, len) in [(0, 1), (16_383, 2), (262_143, 2), (1_000_000, 65_536), (4_999_999, 1), (0, 5_000_000), (7, 0)] {
        let want = &data[start as usize..(start + len) as usize];
        assert_eq!(s.get_chunk_range_verified(&id, start, len).unwrap(), want, "{start}+{len}");
        assert_eq!(s.get_chunk_range(&id, start, len).unwrap(), want, "{start}+{len}");
    }
    assert!(s.get_chunk_range_verified(&id, 4_999_999, 2).is_err());
    assert_eq!(s.get_chunk_range_verified(&small, 10, 100).unwrap(), &noise("b", 200_000)[10..110]);
    assert_eq!(s.get_chunk_range_verified(&doc, 10, 100).unwrap(), &noise("c", 2_000_000)[10..110]);
}

#[test]
fn packed_and_pending_multi_frame_chunks_verify() {
    let dir = tempfile::tempdir().unwrap();
    let s = ObjectStore::local(dir.path()).unwrap();
    let data: Vec<u8> = (0..3_000_000u32).map(|i| b"compressible "[i as usize % 13]).collect();
    let id = s.put_chunk(&data, &[Stage::Zstd(3)], Some(LARGE_FRAME_SIZE)).unwrap().id;
    assert!(s.loose().unwrap().is_empty(), "compressed below 1 MiB, so packed");
    // Still in the in-memory pack.
    assert_eq!(s.get_chunk_range_verified(&id, 1_234_567, 70_000).unwrap(), &data[1_234_567..1_304_567]);
    s.sync().unwrap();
    assert_eq!(s.packs().len(), 1);
    assert_eq!(s.get_chunk_range_verified(&id, 2_900_000, 100_000).unwrap(), &data[2_900_000..]);
}

#[test]
fn tampered_frame_fails_only_the_ranges_it_covers() {
    let dir = tempfile::tempdir().unwrap();
    let data = noise("t", 4_000_000);
    let id = {
        let s = ObjectStore::local(dir.path()).unwrap();
        let id = s.put_chunk(&data, &[], Some(LARGE_FRAME_SIZE)).unwrap().id;
        s.sync().unwrap();
        id
    };
    flip(&dir.path().join(object_key(&id)), stored_offset(dir.path(), &id, 2_000_000));
    let s = ObjectStore::local(dir.path()).unwrap();
    // The unverified read silently returns the wrong byte.
    assert_ne!(s.get_chunk_range(&id, 2_000_000, 1).unwrap(), &data[2_000_000..2_000_001]);
    let err = s.get_chunk_range_verified(&id, 1_999_990, 20).unwrap_err();
    assert!(format!("{err:#}").contains("integrity"), "{err:#}");
    // Same 16 KiB group, not overlapping the byte: still caught.
    assert!(s.get_chunk_range_verified(&id, 1_998_900, 10).is_err());
    // Other groups of the same frame and other frames are fine.
    assert_eq!(s.get_chunk_range_verified(&id, 2_050_000, 50).unwrap(), &data[2_050_000..2_050_050]);
    assert_eq!(s.get_chunk_range_verified(&id, 10, 50).unwrap(), &data[10..60]);
}

#[test]
fn tampered_outboard_fails() {
    let dir = tempfile::tempdir().unwrap();
    let data = noise("o", 3_000_000);
    let id = {
        let s = ObjectStore::local(dir.path()).unwrap();
        let id = s.put_chunk(&data, &[], Some(LARGE_FRAME_SIZE)).unwrap().id;
        s.sync().unwrap();
        id
    };
    let ob_path = dir.path().join(outboard_key(&id));
    let pristine = fs::read(&ob_path).unwrap();
    let range = (1_500_000u64, 1000u64);
    let (gs, ge) = outboard::group_range(data.len() as u64, range.0, range.0 + range.1);
    let path = outboard::needed_nodes(data.len() as u64, gs, ge);
    // Every node on the path, the length in the header, and the magic.
    let mut spots: Vec<usize> = path.iter().map(|&n| outboard::node_offset(n) as usize + 40).collect();
    spots.extend([9, 0]);
    for at in spots {
        flip(&ob_path, at);
        let s = ObjectStore::local(dir.path()).unwrap();
        assert!(s.get_chunk_range_verified(&id, range.0, range.1).is_err(), "byte {at}");
        drop(s);
        fs::write(&ob_path, &pristine).unwrap();
    }
    // A node off the path doesn't affect this read, but `verify_chunk` sees it.
    let off_path = (0..).find(|n| !path.contains(n)).unwrap();
    flip(&ob_path, outboard::node_offset(off_path) as usize);
    let s = ObjectStore::local(dir.path()).unwrap();
    assert_eq!(s.get_chunk_range_verified(&id, range.0, range.1).unwrap(), &data[1_500_000..1_501_000]);
    assert!(format!("{:#}", s.verify_chunk(&id).unwrap_err()).contains("outboard"));
}

#[test]
fn missing_outboard_falls_back_to_full_verification() {
    let dir = tempfile::tempdir().unwrap();
    let data = noise("m", 3_000_000);
    let id = {
        let s = ObjectStore::local(dir.path()).unwrap();
        let id = s.put_chunk(&data, &[], Some(LARGE_FRAME_SIZE)).unwrap().id;
        s.sync().unwrap();
        s.delete_outboard(&id).unwrap();
        id
    };
    let s = ObjectStore::local(dir.path()).unwrap();
    assert_eq!(s.get_chunk_range_verified(&id, 100, 100).unwrap(), &data[100..200]);
    drop(s);
    // Tampering far from the range is still caught, because the whole chunk is hashed.
    flip(&dir.path().join(object_key(&id)), stored_offset(dir.path(), &id, 2_900_000));
    let s = ObjectStore::local(dir.path()).unwrap();
    assert!(s.get_chunk_range_verified(&id, 100, 100).is_err());
}

fn snap(repo: &mut Repo, msg: &str) {
    repo.snapshot(&SnapshotOptions::new(msg, Author::human("test"))).unwrap();
}

#[test]
fn random_file_ranges_match_the_original() {
    let dir = tempfile::tempdir().unwrap();
    // ~40 MiB, large profile (by extension), several CDC chunks of up to 16 MiB.
    let data = mixed("file", 40 << 20);
    fs::write(dir.path().join("episode.mcap"), &data).unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    snap(&mut repo, "one");
    let head = repo.head().unwrap().unwrap();
    let rel = Path::new("episode.mcap");
    let e = repo.lookup(&repo.read_commit(&head).unwrap().tree_id(), rel).unwrap().unwrap();
    assert_eq!(e.kind, EntryKind::File);
    let chunks = repo.manifest_chunks(&e.object_id().unwrap()).unwrap();
    assert!(chunks.len() >= 4, "{} chunks", chunks.len());
    assert_eq!(repo.store.outboards().unwrap().len(), chunks.len());

    let n = data.len() as u64;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for i in 0..300 {
        let len = match i % 3 {
            0 => rng.below(64 * 1024) + 1,
            1 => rng.below(20 << 20) + 1, // spans chunk boundaries
            _ => rng.below(100),
        };
        let off = rng.below(n - len + 1);
        let got = repo.read_file_range(&head, rel, off, len).unwrap();
        assert!(got == data[off as usize..(off + len) as usize], "offset {off} len {len}");
    }
    assert_eq!(repo.read_file_range(&head, rel, n - 1, 1).unwrap(), &data[data.len() - 1..]);
    assert!(repo.read_file_range(&head, rel, n - 1, 2).is_err());
    assert!(repo.read_file_range(&head, Path::new("nope"), 0, 1).is_err());

    let v = verify::verify(&repo).unwrap();
    assert_eq!(v.outboards, chunks.len());
    assert_eq!(v.outboards_missing, 0);
}

#[test]
fn gc_keeps_live_outboards_and_removes_dead_ones() {
    let dir = tempfile::tempdir().unwrap();
    let f = dir.path().join("weights.safetensors");
    fs::write(&f, noise("v1", 6_000_000)).unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    snap(&mut repo, "v1");
    let old: Vec<ObjectId> = repo.store.outboards().unwrap().into_iter().map(|(id, _)| id).collect();
    assert!(!old.is_empty());
    fs::write(&f, noise("v2", 6_000_000)).unwrap();
    snap(&mut repo, "v2");
    let all = repo.store.outboards().unwrap().len();
    assert!(all > old.len());

    let opts = GcOptions { keep_days: Some(0.0), keep_min: 1, grace: Duration::ZERO, ..Default::default() };
    let dry = gc(&mut repo, &GcOptions { dry_run: true, ..opts.clone() }).unwrap();
    assert_eq!(dry.outboards_deleted, old.len());
    assert_eq!(repo.store.outboards().unwrap().len(), all, "dry run deleted outboards");

    let r = gc(&mut repo, &opts).unwrap();
    assert_eq!(r.outboards_deleted, old.len());
    let left: Vec<ObjectId> = repo.store.outboards().unwrap().into_iter().map(|(id, _)| id).collect();
    assert_eq!(left.len(), all - old.len());
    assert!(left.iter().all(|id| !old.contains(id)));
    // Every remaining outboard belongs to a live chunk, and reads still verify.
    let head = repo.head().unwrap().unwrap();
    assert_eq!(
        repo.read_file_range(&head, Path::new("weights.safetensors"), 3_000_000, 10).unwrap(),
        &noise("v2", 6_000_000)[3_000_000..3_000_010]
    );
    let v = verify::verify(&repo).unwrap();
    assert_eq!((v.outboards, v.unreachable), (left.len(), 0));
}

#[test]
fn verify_detects_a_corrupt_outboard() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("clip.mp4"), noise("clip", 3_000_000)).unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    snap(&mut repo, "one");
    let (id, _) = repo.store.outboards().unwrap().remove(0);
    drop(repo);
    let ob = dir.path().join(".ledger/objects").join(outboard_key(&id));
    flip(&ob, fs::metadata(&ob).unwrap().len() as usize - 1);
    let repo = Repo::open(dir.path()).unwrap();
    let err = verify::verify(&repo).unwrap_err();
    assert!(format!("{err:#}").contains("outboard"), "{err:#}");
}
