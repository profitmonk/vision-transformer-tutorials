//! Encryption at rest (REQUIREMENTS.md §12, specs/formats.md §10).

use ledger_core::crypto::{MasterKey, RepoKeys};
use ledger_core::frame::{self, Stage, LARGE_FRAME_SIZE};
use ledger_core::gc::{gc, GcOptions};
use ledger_core::keys::{KdfParams, Unlock};
use ledger_core::objects::Author;
use ledger_core::outboard;
use ledger_core::repo::{Repo, SnapshotOptions};
use ledger_core::restore::{restore, RestoreOptions};
use ledger_core::store::{object_key, outboard_key, ObjectStore};
use ledger_core::{verify, Kind, ObjectId};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

const PASS: &str = "correct horse battery staple";

fn noise(seed: &str, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    blake3::Hasher::new().update(seed.as_bytes()).finalize_xof().fill(&mut v);
    v
}

fn text(seed: &str, n: usize) -> Vec<u8> {
    let line = format!("{seed}: the quick brown fox jumps over the lazy dog\n");
    line.bytes().cycle().take(n).collect()
}

fn keys(b: u8) -> Arc<RepoKeys> {
    Arc::new(RepoKeys::derive(&MasterKey::from_bytes([b; 32])))
}

fn enc_store(dir: &Path, b: u8) -> ObjectStore {
    ObjectStore::local(dir).unwrap().with_keys(keys(b))
}

fn init(dir: &Path) -> Repo {
    Repo::init_encrypted(dir, PASS, KdfParams::insecure_for_tests()).unwrap().0
}

fn snap(repo: &mut Repo, msg: &str) -> ObjectId {
    let s = repo.snapshot(&SnapshotOptions::new(msg, Author::human("test"))).unwrap();
    assert!(s.skipped.is_empty(), "{:?}", s.skipped);
    s.commit.unwrap_or_else(|| repo.head().unwrap().unwrap())
}

fn content(repo: &Repo, commit: &ObjectId, rel: &str) -> Vec<u8> {
    let tree = repo.read_commit(commit).unwrap().tree_id();
    let e = repo.lookup(&tree, Path::new(rel)).unwrap().unwrap();
    let mut out = Vec::new();
    repo.write_file_content(&e.object_id().unwrap(), &mut out).unwrap();
    out
}

fn chunk_ids(repo: &Repo, commit: &ObjectId, rel: &str) -> Vec<ObjectId> {
    let tree = repo.read_commit(commit).unwrap().tree_id();
    let m = repo.lookup(&tree, Path::new(rel)).unwrap().unwrap().object_id().unwrap();
    repo.manifest_chunks(&m).unwrap().iter().map(|c| ObjectId::new(Kind::Chunk, c.hash)).collect()
}

/// Every file under `dir`, with its bytes.
fn all_files(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    walkdir::WalkDir::new(dir)
        .into_iter()
        .map(Result::unwrap)
        .filter(|e| e.file_type().is_file())
        .map(|e| (e.path().to_path_buf(), fs::read(e.path()).unwrap()))
        .collect()
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn encrypted_repository_roundtrip_and_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("docs/deep")).unwrap();
    fs::write(root.join("docs/deep/notes.txt"), text("notes", 50_000)).unwrap();
    fs::write(root.join("video.mp4"), noise("video", 3_000_000)).unwrap();
    fs::write(root.join("empty"), b"").unwrap();
    std::os::unix::fs::symlink("docs/deep/notes.txt", root.join("link")).unwrap();
    let mut repo = init(root);
    assert!(repo.is_encrypted());
    let c1 = snap(&mut repo, "one");
    fs::write(root.join("docs/deep/notes.txt"), text("changed", 70_000)).unwrap();
    let c2 = snap(&mut repo, "two");
    assert_eq!(content(&repo, &c1, "docs/deep/notes.txt"), text("notes", 50_000));
    assert_eq!(content(&repo, &c2, "video.mp4"), noise("video", 3_000_000));
    let v = verify::verify(&repo).unwrap();
    assert_eq!((v.commits, v.unreachable), (2, 0));
    assert!(v.outboards >= 1, "the large chunk has an encrypted outboard: {v:?}");
    drop(repo);

    // Reopen with the passphrase, then with the recovery key; restore.
    let mut repo = Repo::open_with_unlock(root, &Unlock::passphrase(PASS)).unwrap();
    fs::remove_dir_all(root.join("docs")).unwrap();
    restore(&mut repo, &RestoreOptions { target: c1, paths: vec![], message: None, session: None }).unwrap();
    assert_eq!(fs::read(root.join("docs/deep/notes.txt")).unwrap(), text("notes", 50_000));
    assert_eq!(fs::read_link(root.join("link")).unwrap(), Path::new("docs/deep/notes.txt"));
    assert_eq!(fs::read(root.join("video.mp4")).unwrap(), noise("video", 3_000_000));
}

#[test]
fn wrong_secrets_fail_cleanly_and_recovery_key_works() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.txt"), b"alpha").unwrap();
    let (mut repo, recovery) = Repo::init_encrypted(dir.path(), PASS, KdfParams::insecure_for_tests()).unwrap();
    let c = snap(&mut repo, "one");
    drop(repo);

    let err = format!("{:#}", Repo::open_with_unlock(dir.path(), &Unlock::passphrase("hunter2")).err().unwrap());
    assert!(err.contains("wrong passphrase"), "{err}");
    let other = Repo::init_encrypted(tempfile::tempdir().unwrap().path(), PASS, KdfParams::insecure_for_tests()).unwrap().1;
    let err = format!("{:#}", Repo::open_with_unlock(dir.path(), &Unlock::recovery_key(&other.display())).err().unwrap());
    assert!(err.contains("wrong recovery key"), "{err}");
    let err = format!("{:#}", Repo::open_with_unlock(dir.path(), &Unlock::recovery_key("nonsense")).err().unwrap());
    assert!(err.contains("malformed recovery key"), "{err}");

    // The recovery key unlocks, and can set a new passphrase.
    let unlock = Unlock::recovery_key(&recovery.display());
    let repo = Repo::open_with_unlock(dir.path(), &unlock).unwrap();
    assert_eq!(content(&repo, &c, "a.txt"), b"alpha");
    repo.change_passphrase(&unlock, "new passphrase", KdfParams::insecure_for_tests()).unwrap();
    drop(repo);
    assert!(Repo::open_with_unlock(dir.path(), &Unlock::passphrase(PASS)).is_err(), "old passphrase must stop working");
    let repo = Repo::open_with_unlock(dir.path(), &Unlock::passphrase("new passphrase")).unwrap();
    assert_eq!(content(&repo, &c, "a.txt"), b"alpha");
    drop(repo);
    assert!(Repo::open_with_unlock(dir.path(), &unlock).is_ok(), "the recovery key still works");

    // A store opened without keys refuses encrypted objects instead of misreading them.
    let plain = ObjectStore::local(&dir.path().join(".ledger/objects")).unwrap();
    let err = format!("{:#}", plain.get_object(&c).unwrap_err());
    assert!(err.contains("encrypted"), "{err}");
    // And a store with the wrong key fails authentication.
    let wrong = enc_store(&dir.path().join(".ledger/objects"), 7);
    assert!(wrong.get_object(&c).is_err());
}

#[test]
fn plain_format_with_a_key_file_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    drop(init(dir.path()));
    fs::write(dir.path().join(".ledger/FORMAT"), "1\n").unwrap();
    let err = format!("{:#}", Repo::open_with_unlock(dir.path(), &Unlock::passphrase(PASS)).err().unwrap());
    assert!(err.contains("key file"), "{err}");
}

#[test]
fn unencrypted_objects_are_rejected_in_an_encrypted_store() {
    let dir = tempfile::tempdir().unwrap();
    let plain = ObjectStore::local(dir.path()).unwrap();
    let id = plain.put_object(Kind::Tree, b"\x82\x01\x80").unwrap();
    plain.sync().unwrap();
    drop(plain);
    // Even with a matching (unkeyed) ID, a plaintext object fails closed.
    let s = enc_store(dir.path(), 1);
    let err = format!("{:#}", s.get_object(&id).unwrap_err());
    assert!(err.contains("unencrypted object"), "{err}");
}

#[test]
fn keyed_ids_differ_across_repositories_and_dedup_within_one() {
    let data = text("same", 10_000);
    let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let (sa, sb) = (enc_store(a.path(), 1), enc_store(b.path(), 2));
    let ia = sa.put_chunk(&data, &[Stage::Zstd(3)], None).unwrap();
    let ib = sb.put_chunk(&data, &[Stage::Zstd(3)], None).unwrap();
    assert_ne!(ia.id, ib.id);
    assert_ne!(ia.id, ObjectId::for_chunk(&data), "never the unkeyed hash");
    assert_eq!(ia.id.hash(), blake3::keyed_hash(sa.keys().unwrap().id_key(), &data).as_bytes());
    assert!(!sa.put_chunk(&data, &[Stage::Zstd(3)], None).unwrap().new, "dedup within a repository");
    assert_eq!(sa.get_chunk(&ia.id).unwrap(), data);
    // Structured objects too.
    let (oa, ob) = (sa.put_object(Kind::Commit, b"x").unwrap(), sb.put_object(Kind::Commit, b"x").unwrap());
    assert_ne!(oa, ob);
    assert_ne!(oa, ObjectId::for_object(Kind::Commit, b"x"));
    // Each store reads only its own objects.
    sa.sync().unwrap();
    let sa_wrong = enc_store(a.path(), 2);
    assert!(sa_wrong.get_chunk(&ia.id).is_err());

    // Whole repositories: the same folder content, unrelated IDs.
    let (ra, rb) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    for r in [&ra, &rb] {
        fs::write(r.path().join("f.txt"), &data).unwrap();
    }
    let (mut x, mut y) = (init(ra.path()), init(rb.path()));
    let (cx, cy) = (snap(&mut x, "s"), snap(&mut y, "s"));
    assert_ne!(chunk_ids(&x, &cx, "f.txt"), chunk_ids(&y, &cy, "f.txt"));
    let tx = x.read_commit(&cx).unwrap().tree_id();
    let ty = y.read_commit(&cy).unwrap().tree_id();
    assert_ne!(tx, ty);
}

/// Flip each byte of `range` in `path`, one at a time, and require `read`
/// to fail every time; the file is restored after each flip.
fn every_byte_is_authenticated(path: &Path, range: std::ops::Range<usize>, step: usize, read: impl Fn() -> bool) {
    let orig = fs::read(path).unwrap();
    assert!(read(), "reads before tampering");
    let mut checked = 0;
    for i in range.clone().step_by(step).chain([range.end - 1]) {
        let mut b = orig.clone();
        b[i] ^= 0x01;
        fs::write(path, &b).unwrap();
        assert!(!read(), "flipping byte {i} of {} went unnoticed", path.display());
        checked += 1;
    }
    fs::write(path, &orig).unwrap();
    assert!(read(), "reads after restoring");
    assert!(checked > 0);
}

#[test]
fn tampering_any_ciphertext_byte_fails() {
    let dir = tempfile::tempdir().unwrap();
    let s = enc_store(dir.path(), 1);
    // Packed: a structured object, a small chunk and a two-frame chunk. Every
    // byte of the small ones and of the multi-frame chunk's header and frame
    // table; a sample of its frame bytes.
    let obj = s.put_object(Kind::Tree, &text("tree", 300)).unwrap();
    let small = s.put_chunk(&text("small", 2_000), &[Stage::Zstd(3)], None).unwrap().id;
    let two = s.put_chunk(&noise("two", 300_000), &[], Some(LARGE_FRAME_SIZE)).unwrap().id;
    // Loose: a multi-frame chunk, sampled.
    let big_plain = noise("big", 1_500_000);
    let big = s.put_chunk(&big_plain, &[Stage::Zstd(3)], Some(LARGE_FRAME_SIZE)).unwrap().id;
    s.sync().unwrap();
    let pack = s.packs().pop().unwrap();
    let pack_path = dir.path().join(&pack.key);
    assert_eq!(pack.entries.len(), 3);
    for (id, off, len) in &pack.entries {
        let (off, len) = (*off as usize, *len as usize);
        let read = || if id.kind() == Kind::Chunk { s.get_chunk(id).is_ok() } else { s.get_object(id).is_ok() };
        if *id == two {
            let head = frame::parse_header_sealed(&s.get_raw(id).unwrap(), Some(&s.keys().unwrap().sealer(id))).unwrap();
            assert_eq!(head.frames.len(), 2);
            every_byte_is_authenticated(&pack_path, off..off + head.data_offset, 1, read);
            every_byte_is_authenticated(&pack_path, off + head.data_offset..off + len, 9_973, read);
        } else {
            every_byte_is_authenticated(&pack_path, off..off + len, 1, read);
        }
    }
    assert!(pack.entries.iter().any(|e| e.0 == obj) && pack.entries.iter().any(|e| e.0 == small));

    let loose = dir.path().join(object_key(&big));
    let raw = fs::read(&loose).unwrap();
    let h = frame::parse_header_sealed(&raw, Some(&s.keys().unwrap().sealer(&big))).unwrap();
    assert!(h.encrypted && h.frames.len() == 6);
    every_byte_is_authenticated(&loose, 0..h.data_offset, 11, || s.get_chunk(&big).is_ok());
    every_byte_is_authenticated(&loose, h.data_offset..raw.len(), 150_001, || s.get_chunk(&big).is_ok());
    // Range reads fail exactly for the tampered frame (frame-level AEAD).
    let f3 = h.data_offset + h.frames[3].0 as usize + 100;
    let mut b = raw.clone();
    b[f3] ^= 0x80;
    fs::write(&loose, &b).unwrap();
    let fs_ = LARGE_FRAME_SIZE as u64;
    assert!(s.get_chunk_range_verified(&big, 3 * fs_ + 10, 10).is_err());
    assert!(s.get_chunk_range(&big, 3 * fs_ + 10, 10).is_err(), "even unverified reads authenticate");
    assert_eq!(s.get_chunk_range_verified(&big, fs_, 1000).unwrap(), &big_plain[fs_ as usize..fs_ as usize + 1000]);
    fs::write(&loose, &raw).unwrap();

    // Swapping in another chunk's validly encrypted frame fails (the AAD
    // binds the object ID), and so does moving a frame within the chunk.
    let other = s.put_chunk(&noise("other", 1_500_000), &[Stage::Zstd(3)], Some(LARGE_FRAME_SIZE)).unwrap().id;
    s.sync().unwrap();
    let other_raw = fs::read(dir.path().join(object_key(&other))).unwrap();
    assert_eq!(other_raw.len(), raw.len(), "same layout");
    let span = |i: usize| h.data_offset + h.frames[i].0 as usize..h.data_offset + (h.frames[i].0 + h.frames[i].1 as u64) as usize;
    let mut swapped = raw.clone();
    swapped[span(2)].copy_from_slice(&other_raw[span(2)]);
    fs::write(&loose, &swapped).unwrap();
    assert!(s.get_chunk_range_verified(&big, 2 * fs_ + 5, 5).is_err());
    assert!(s.get_chunk_range_verified(&big, 5, 5).is_ok(), "other frames still read");
    let mut moved = raw.clone();
    moved[span(2)].copy_from_slice(&raw[span(1)]);
    fs::write(&loose, &moved).unwrap();
    assert!(s.get_chunk_range(&big, 2 * fs_ + 5, 5).is_err());
    fs::write(&loose, &raw).unwrap();

    // The outboard: tampering any node byte breaks verified range reads of the ranges it covers.
    let ob_path = dir.path().join(outboard_key(&big));
    every_byte_is_authenticated(&ob_path, 16..fs::metadata(&ob_path).unwrap().len() as usize, 397, || {
        s.verify_chunk(&big).is_ok()
    });
}

#[test]
fn no_plaintext_names_or_unkeyed_hashes_reach_the_store() {
    // Uncompressed content (an .mp4 is stored without zstd) so that, in the
    // unencrypted control, plaintext appears verbatim.
    let names = ["Quarterly-Secret-Plan", "zebra-dossier.mp4", "salary_table.mp4", "Projects-Confidential"];
    let make = |root: &Path| {
        fs::create_dir_all(root.join(names[0]).join(names[3])).unwrap();
        fs::write(root.join(names[0]).join(names[1]), noise("zebra", 400_000)).unwrap();
        fs::write(root.join(names[0]).join(names[3]).join(names[2]), noise("salary", 3_000_000)).unwrap();
        fs::write(root.join("readme.mp4"), b"THE LAUNCH CODES ARE 0000; DO NOT SHARE THIS PLAINTEXT".repeat(20)).unwrap();
    };
    // What must never be visible: names, content, unkeyed hashes of the
    // content (whole files are single chunks here, so these are also their
    // unencrypted chunk IDs).
    let needles = || {
        let mut n: Vec<(String, Vec<u8>)> = names.iter().map(|s| (format!("name {s}"), s.as_bytes().to_vec())).collect();
        n.push(("plaintext".into(), b"THE LAUNCH CODES".to_vec()));
        let readme = b"THE LAUNCH CODES ARE 0000; DO NOT SHARE THIS PLAINTEXT".repeat(20);
        for (rel, data) in [("readme", readme), ("zebra", noise("zebra", 400_000)), ("salary", noise("salary", 3_000_000))] {
            for at in [0, data.len() / 2, data.len() - 32] {
                n.push((format!("content of {rel} at {at}"), data[at..at + 32].to_vec()));
            }
            let h = blake3::hash(&data);
            n.push((format!("unkeyed hash of {rel}"), h.as_bytes().to_vec()));
            n.push((format!("unkeyed hex hash of {rel}"), h.to_hex().as_bytes().to_vec()));
        }
        n
    };

    // Control: an unencrypted repository leaks all of these (the scanner works).
    let plain_dir = tempfile::tempdir().unwrap();
    make(plain_dir.path());
    let mut plain = Repo::init(plain_dir.path()).unwrap();
    snap(&mut plain, "s");
    plain.store.sync().unwrap();
    let store: Vec<u8> = all_files(&plain_dir.path().join(".ledger/objects")).into_iter().flat_map(|(_, b)| b).collect();
    let found: Vec<String> = needles().into_iter().filter(|(_, n)| contains(&store, n)).map(|(w, _)| w).collect();
    assert!(found.iter().any(|w| w.starts_with("name")), "control: names are visible unencrypted: {found:?}");
    assert!(found.iter().any(|w| w.starts_with("unkeyed hash")), "control: {found:?}");
    assert!(found.iter().any(|w| w.starts_with("content")), "control: {found:?}");

    // Encrypted: none of them, anywhere in the store or the key file.
    let dir = tempfile::tempdir().unwrap();
    make(dir.path());
    let mut repo = init(dir.path());
    snap(&mut repo, "s");
    fs::write(dir.path().join("readme.mp4"), b"second version, still THE LAUNCH CODES ".repeat(30)).unwrap();
    snap(&mut repo, "t");
    repo.store.sync().unwrap();
    let mut files = all_files(&dir.path().join(".ledger/objects"));
    files.push((dir.path().join(".ledger/keys"), fs::read(dir.path().join(".ledger/keys")).unwrap()));
    assert!(files.len() >= 4, "packs, loose chunk, outboard, keys");
    for (what, needle) in needles() {
        for (path, bytes) in &files {
            assert!(!contains(bytes, &needle), "{what} found in {}", path.display());
        }
    }
    // Stored paths are keyed IDs and pack hashes only.
    for (path, _) in &files {
        let rel = path.strip_prefix(dir.path().join(".ledger")).unwrap().to_string_lossy().into_owned();
        assert!(!names.iter().any(|n| rel.contains(n)), "{rel}");
    }
}

#[test]
fn verified_range_reads_on_encrypted_large_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let s = enc_store(dir.path(), 1);
    let mut data = noise("range", 5_000_000);
    for (i, b) in data.iter_mut().enumerate().filter(|(i, _)| (i / 300_000) % 2 == 1) {
        *b = b"frame of a log line\n"[i % 20];
    }
    let id = s.put_chunk(&data, &[Stage::Zstd(3)], Some(LARGE_FRAME_SIZE)).unwrap().id;
    // In the pending pack and after sync.
    assert_eq!(s.get_chunk_range_verified(&id, 1_234_567, 70_000).unwrap(), &data[1_234_567..1_304_567]);
    s.sync().unwrap();
    // The stored outboard is encrypted: not the plaintext keyed outboard.
    let stored = fs::read(dir.path().join(outboard_key(&id))).unwrap();
    let (root, ob) = outboard::build_keyed(Some(s.keys().unwrap().id_key()), &data);
    assert_eq!(root, *id.hash());
    assert_eq!(stored.len(), ob.len());
    assert_eq!(stored[..16], ob[..16], "header stays clear");
    assert_ne!(stored[16..], ob[16..]);
    let mut x = 77u64;
    for _ in 0..200 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let start = x % data.len() as u64;
        let len = (x >> 20) % 300_000 % (data.len() as u64 - start);
        assert_eq!(s.get_chunk_range_verified(&id, start, len).unwrap(), &data[start as usize..(start + len) as usize]);
    }
    assert_eq!(s.verify_chunk(&id).unwrap(), (data.len() as u64, ledger_core::store::OutboardCheck::Consistent));
    // Through the repository, for a large-profile file.
    let rdir = tempfile::tempdir().unwrap();
    fs::write(rdir.path().join("clip.mp4"), &data).unwrap();
    let mut repo = init(rdir.path());
    let c = snap(&mut repo, "s");
    for (o, l) in [(0, 10), (4_999_990, 10), (262_100, 400)] {
        assert_eq!(repo.read_file_range(&c, Path::new("clip.mp4"), o, l).unwrap(), &data[o as usize..(o + l) as usize]);
    }
}

/// bf16-like data, and a "fine-tune" of it: every 16-bit value nudged a little.
fn weights(n: usize) -> (Vec<u8>, Vec<u8>) {
    let base = noise("weights", n);
    let tuned: Vec<u8> = base.iter().enumerate().map(|(i, b)| if i % 2 == 0 && i % 7 == 0 { b ^ 1 } else { *b }).collect();
    (base, tuned)
}

#[test]
fn delta_chunks_compose_with_encryption() {
    let dir = tempfile::tempdir().unwrap();
    let (base, tuned) = weights(9 * 1024 * 1024);
    fs::write(dir.path().join("model.bin"), &base).unwrap();
    let mut repo = init(dir.path());
    let c1 = snap(&mut repo, "base");
    fs::write(dir.path().join("model.bin"), &tuned).unwrap();
    let s = repo.snapshot(&SnapshotOptions::new("tuned", Author::human("t"))).unwrap();
    assert!(s.stats.chunks_delta >= 2, "{:?}", s.stats);
    let c2 = s.commit.unwrap();
    let (bc, tc) = (chunk_ids(&repo, &c1, "model.bin"), chunk_ids(&repo, &c2, "model.bin"));
    // The base is found by keyed ID, through the sealed pipeline.
    assert_eq!(repo.store.peek_chunk(&tc[1]).unwrap().1, Some(bc[1]));
    assert_eq!(repo.store.delta_depth(&tc[1]).unwrap(), 1);
    assert_eq!(content(&repo, &c2, "model.bin"), tuned);
    assert_eq!(repo.read_file_range(&c2, Path::new("model.bin"), 5_000_000, 100).unwrap(), &tuned[5_000_000..5_000_100]);
    // The delta relationship is not visible in the stored bytes: the pipeline is sealed.
    let raw = repo.store.get_raw(&tc[1]).unwrap();
    assert!(!contains(&raw, bc[1].hash()), "base ID must not appear in cleartext");
    assert!(frame::peek_header(&raw).is_err(), "unkeyed readers can't parse it");

    // GC keeps the base alive through the sealed pipeline; verify follows the chain.
    let r = gc(&mut repo, &GcOptions { keep_days: Some(0.0), keep_min: 1, grace: Duration::ZERO, ..Default::default() }).unwrap();
    assert_eq!(r.commits_pruned, 1);
    assert!(repo.store.has(&bc[1]).unwrap());
    assert_eq!(verify::verify(&repo).unwrap().unreachable, 0);
    drop(repo);
    fs::write(dir.path().join("model.bin"), b"wrecked").unwrap();
    let mut repo = Repo::open_with_unlock(dir.path(), &Unlock::passphrase(PASS)).unwrap();
    restore(&mut repo, &RestoreOptions { target: c2, paths: vec![], message: None, session: None }).unwrap();
    assert_eq!(fs::read(dir.path().join("model.bin")).unwrap(), tuned);
}

#[test]
fn gc_and_verify_on_an_encrypted_repository() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    for i in 0..30 {
        fs::write(root.join(format!("f{i}.txt")), text(&format!("file {i}"), 5_000 + i * 100)).unwrap();
    }
    fs::write(root.join("big.mp4"), noise("big", 2_000_000)).unwrap();
    let mut repo = init(root);
    snap(&mut repo, "one");
    for i in 0..30 {
        fs::write(root.join(format!("f{i}.txt")), text(&format!("v2 {i}"), 6_000)).unwrap();
    }
    fs::remove_file(root.join("big.mp4")).unwrap();
    let c2 = snap(&mut repo, "two");
    let r = gc(&mut repo, &GcOptions { keep_days: Some(0.0), keep_min: 1, grace: Duration::ZERO, compact_below: 0.9, ..Default::default() }).unwrap();
    assert_eq!(r.commits_pruned, 1);
    assert!(r.bytes_freed > 0 && r.outboards_deleted == 1 && r.loose_deleted >= 1, "{r:?}");
    let v = verify::verify(&repo).unwrap();
    assert_eq!((v.commits, v.unreachable), (1, 0));
    // Corruption is still detected by verify.
    drop(repo);
    let pack = all_files(&root.join(".ledger/objects/packs")).pop().unwrap().0;
    let mut b = fs::read(&pack).unwrap();
    b[20] ^= 1;
    fs::write(&pack, &b).unwrap();
    let repo = Repo::open_with_unlock(root, &Unlock::passphrase(PASS)).unwrap();
    assert!(verify::verify(&repo).is_err());
    let _ = c2;
}
