//! Delta transform for fine-tuned checkpoints (ARCHITECTURE.md §5.4):
//! tensor-profile chunking, base selection, restore, GC and verify.

use ledger_core::gc::{gc, GcOptions};
use ledger_core::objects::Author;
use ledger_core::repo::{Repo, SnapshotOptions};
use ledger_core::restore::{restore, RestoreOptions};
use ledger_core::store::MAX_DELTA_DEPTH;
use ledger_core::{verify, Kind, ObjectId, Snapshot};
use std::fs;
use std::path::Path;
use std::time::Duration;

/// Deterministic xorshift64* generator with Box–Muller normals.
struct Rng(u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }

    fn normal(&mut self, sd: f32) -> f32 {
        let (u, v) = (self.next_f32(), self.next_f32());
        sd * (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}

fn bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

fn f32_of(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// bf16 weights ~ normal(0, 0.02), like `bench/gen.py large`.
fn base_weights(n: usize, seed: u64) -> Vec<u16> {
    let mut rng = Rng(seed);
    (0..n).map(|_| bf16(rng.normal(0.02))).collect()
}

/// Every weight nudged by normal(0, 0.0005), like `bench/gen.py finetune`.
fn finetune(w: &[u16], seed: u64) -> Vec<u16> {
    let mut rng = Rng(seed);
    w.iter().map(|&b| bf16(f32_of(b) + rng.normal(0.0005))).collect()
}

/// A safetensors-like file: u64 LE header length, JSON header padded to a
/// multiple of 8 (as real writers do), then the tensor data.
fn safetensors(w: &[u16], note: &str) -> Vec<u8> {
    let n = w.len();
    let mut header =
        format!(r#"{{"w":{{"dtype":"BF16","shape":[{n}],"data_offsets":[0,{}]}},"__metadata__":{{"note":"{note}"}}}}"#, 2 * n);
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend(w.iter().flat_map(|x| x.to_le_bytes()));
    out
}

/// 6 MiB of weights: one header chunk and two data chunks (4 MiB + 2 MiB).
const WEIGHTS: usize = 3 * 1024 * 1024;

fn snap(repo: &mut Repo, msg: &str) -> Snapshot {
    let s = repo.snapshot(&SnapshotOptions::new(msg, Author::human("test"))).unwrap();
    assert!(s.skipped.is_empty(), "{:?}", s.skipped);
    s
}

fn content(repo: &Repo, commit: &ObjectId, rel: &str) -> Vec<u8> {
    let tree = repo.read_commit(commit).unwrap().tree_id();
    let e = repo.lookup(&tree, Path::new(rel)).unwrap().unwrap();
    let mut out = Vec::new();
    repo.write_file_content(&e.object_id().unwrap(), &mut out).unwrap();
    out
}

fn chunks_of(repo: &Repo, commit: &ObjectId, rel: &str) -> Vec<ObjectId> {
    let tree = repo.read_commit(commit).unwrap().tree_id();
    let m = repo.lookup(&tree, Path::new(rel)).unwrap().unwrap().object_id().unwrap();
    assert_eq!(repo.read_manifest(&m).unwrap().profile, "tensor");
    repo.manifest_chunks(&m).unwrap().iter().map(|c| ObjectId::new(Kind::Chunk, c.hash)).collect()
}

/// Bytes stored for `data` with no base available: what delta has to beat.
fn stored_alone(rel: &str, data: &[u8]) -> u64 {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join(rel), data).unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    let s = snap(&mut repo, "alone");
    assert_eq!(s.stats.chunks_delta, 0);
    s.stats.stored_bytes_new
}

#[test]
fn finetune_of_same_path_is_stored_as_delta_and_survives_gc() {
    let dir = tempfile::tempdir().unwrap();
    let w = base_weights(WEIGHTS, 1);
    let base = safetensors(&w, "base");
    // A longer header: data chunks only line up because chunking is anchored
    // at the start of the tensor data, not at absolute file offsets.
    let tuned = safetensors(&finetune(&w, 2), "fine-tuned on receipts for 3 epochs");
    assert_ne!(base.len(), tuned.len());
    fs::write(dir.path().join("model.safetensors"), &base).unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    let c1 = snap(&mut repo, "base").commit.unwrap();

    fs::write(dir.path().join("model.safetensors"), &tuned).unwrap();
    let s2 = snap(&mut repo, "fine-tune");
    let c2 = s2.commit.unwrap();
    assert_eq!(s2.stats.chunks_delta, 2, "{:?}", s2.stats);
    let alone = stored_alone("model.safetensors", &tuned);
    assert!(
        s2.stats.stored_bytes_new * 100 < alone * 80,
        "delta {} vs alone {alone}: expected at least 20% smaller",
        s2.stats.stored_bytes_new
    );
    let tuned_chunks = chunks_of(&repo, &c2, "model.safetensors");
    let base_chunks = chunks_of(&repo, &c1, "model.safetensors");
    assert_eq!(repo.store.peek_chunk(&tuned_chunks[1]).unwrap().1, Some(base_chunks[1]));
    assert_eq!(content(&repo, &c2, "model.safetensors"), tuned);
    assert_eq!(content(&repo, &c1, "model.safetensors"), base);

    // Prune the base commit: its chunks stay, because the deltas need them.
    let r = gc(&mut repo, &GcOptions { keep_days: Some(0.0), keep_min: 1, grace: Duration::ZERO, ..Default::default() })
        .unwrap();
    assert_eq!(r.commits_pruned, 1);
    assert!(r.bytes_freed > 0, "the base's header chunk should have gone");
    assert!(repo.store.has(&base_chunks[1]).unwrap());
    assert!(!repo.store.has(&base_chunks[0]).unwrap());
    let v = verify::verify(&repo).unwrap();
    assert_eq!(v.unreachable, 0);
    assert_eq!(v.chunks, 5, "3 fine-tune chunks + 2 delta bases");

    // Restore through the delta chain, byte for byte, after reopening.
    drop(repo);
    fs::write(dir.path().join("model.safetensors"), b"wrecked").unwrap();
    let mut repo = Repo::open(dir.path()).unwrap();
    restore(&mut repo, &RestoreOptions { target: c2, paths: vec![], message: None, session: None }).unwrap();
    assert_eq!(fs::read(dir.path().join("model.safetensors")).unwrap(), tuned);
}

#[test]
fn same_size_tensor_file_is_used_as_base() {
    let w = base_weights(WEIGHTS, 3);
    let base = safetensors(&w, "base");
    let tuned = safetensors(&finetune(&w, 4), "tune");
    assert_eq!(base.len(), tuned.len());

    // The base is in the parent commit, under another name.
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("base.safetensors"), &base).unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    snap(&mut repo, "base");
    fs::create_dir(dir.path().join("runs")).unwrap();
    fs::write(dir.path().join("runs/tuned.safetensors"), &tuned).unwrap();
    let s = snap(&mut repo, "tuned");
    assert_eq!(s.stats.chunks_delta, 2, "{:?}", s.stats);
    assert_eq!(content(&repo, &s.commit.unwrap(), "runs/tuned.safetensors"), tuned);

    // Both arrive in the same snapshot: the second (in path order) waits for
    // the first and deltas against it.
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.safetensors"), &base).unwrap();
    fs::write(dir.path().join("b.safetensors"), &tuned).unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    let s = snap(&mut repo, "both");
    let c = s.commit.unwrap();
    assert_eq!(s.stats.chunks_delta, 2, "{:?}", s.stats);
    let (a, b) = (chunks_of(&repo, &c, "a.safetensors"), chunks_of(&repo, &c, "b.safetensors"));
    assert_eq!(repo.store.peek_chunk(&b[1]).unwrap().1, Some(a[1]));
    assert_eq!(content(&repo, &c, "b.safetensors"), tuned);
    assert_eq!(verify::verify(&repo).unwrap().unreachable, 0);
}

#[test]
fn unrelated_tensor_file_is_not_stored_as_delta() {
    let a = safetensors(&base_weights(WEIGHTS, 5), "x");
    let b = safetensors(&base_weights(WEIGHTS, 6), "x");
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.safetensors"), &a).unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    snap(&mut repo, "a");
    fs::write(dir.path().join("b.safetensors"), &b).unwrap();
    let s = snap(&mut repo, "b");
    // Same size, so `a` is tried as a base, but XOR against it doesn't pay.
    assert_eq!(s.stats.chunks_delta, 0, "{:?}", s.stats);
    assert_eq!(content(&repo, &s.commit.unwrap(), "b.safetensors"), b);
}

#[test]
fn delta_chains_are_capped() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ckpt.bin");
    // 1.5 MiB: a single chunk, big enough to be stored as a delta.
    let mut w = base_weights(768 * 1024, 7);
    fs::write(&path, w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    let mut versions = vec![(snap(&mut repo, "v0").commit.unwrap(), fs::read(&path).unwrap())];
    // Each version fine-tunes the previous one, so each one's base is the one before.
    for v in 1..=MAX_DELTA_DEPTH + 2 {
        w = finetune(&w, 100 + v as u64);
        fs::write(&path, w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        versions.push((snap(&mut repo, &format!("v{v}")).commit.unwrap(), fs::read(&path).unwrap()));
    }
    let depths: Vec<usize> = versions
        .iter()
        .map(|(c, _)| repo.store.delta_depth(&chunks_of(&repo, c, "ckpt.bin")[0]).unwrap())
        .collect();
    // v5's base would be at depth 4, so v5 is stored whole and v6 starts a new chain.
    assert_eq!(depths, vec![0, 1, 2, 3, 4, 0, 1]);
    for (c, data) in &versions {
        assert_eq!(&content(&repo, c, "ckpt.bin"), data);
    }
    assert_eq!(verify::verify(&repo).unwrap().unreachable, 0);
}

#[test]
fn delta_chunk_shared_by_a_non_tensor_file_keeps_its_base() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = |w: &[u16]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let w = base_weights(768 * 1024, 8);
    let tuned = bytes(&finetune(&w, 9));
    fs::write(dir.path().join("w.pt"), bytes(&w)).unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    snap(&mut repo, "base");
    fs::write(dir.path().join("w.pt"), &tuned).unwrap();
    assert_eq!(snap(&mut repo, "tuned").stats.chunks_delta, 1);
    // Renamed to a `large`-profile name, the file is cut into one chunk with
    // the same bytes, so it reuses the stored delta chunk. Then GC prunes the
    // commits that held the base file.
    fs::rename(dir.path().join("w.pt"), dir.path().join("w.tar")).unwrap();
    let c = snap(&mut repo, "renamed").commit.unwrap();
    let tree = repo.read_commit(&c).unwrap().tree_id();
    let m = repo.lookup(&tree, Path::new("w.tar")).unwrap().unwrap().object_id().unwrap();
    assert_eq!(repo.read_manifest(&m).unwrap().profile, "large");
    let chunk = ObjectId::new(Kind::Chunk, repo.manifest_chunks(&m).unwrap()[0].hash);
    assert!(repo.store.peek_chunk(&chunk).unwrap().1.is_some(), "expected the copy to share the delta chunk");

    let r = gc(&mut repo, &GcOptions { keep_days: Some(0.0), keep_min: 1, grace: Duration::ZERO, ..Default::default() })
        .unwrap();
    assert_eq!(r.commits_pruned, 2);
    assert_eq!(content(&repo, &c, "w.tar"), tuned);
    verify::verify(&repo).unwrap();
}

/// Delta compression and verified range reads together: ranges of a delta
/// chunk decode through the chain and still verify; delta chunks get outboards.
#[test]
fn verified_range_reads_on_delta_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let w = base_weights(WEIGHTS, 5);
    let base = safetensors(&w, "base");
    let tuned = safetensors(&finetune(&w, 6), "tuned");
    fs::write(dir.path().join("model.safetensors"), &base).unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    snap(&mut repo, "base");
    fs::write(dir.path().join("model.safetensors"), &tuned).unwrap();
    let s = snap(&mut repo, "fine-tune");
    assert!(s.stats.chunks_delta > 0, "{:?}", s.stats);
    let c = s.commit.unwrap();

    let rel = Path::new("model.safetensors");
    let n = tuned.len() as u64;
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..60 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let off = x % n;
        let len = (x >> 32) % 300_000 + 1;
        let len = len.min(n - off);
        let got = repo.read_file_range(&c, rel, off, len).unwrap();
        assert_eq!(got, &tuned[off as usize..(off + len) as usize], "offset {off} len {len}");
    }

    let r = verify::verify(&repo).unwrap();
    assert_eq!(r.outboards_missing, 0, "every multi-frame chunk, delta or not, has an outboard");
    assert!(r.outboards > 0);
}
