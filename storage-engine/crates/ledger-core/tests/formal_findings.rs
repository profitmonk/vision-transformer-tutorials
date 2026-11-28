//! Regression tests for bugs found by the protocol models in `formal/`
//! (see `formal/README.md`, "Findings"). Each test reproduces a model
//! counterexample against the real code.

use ledger_core::gc::{gc, GcOptions};
use ledger_core::objects::Author;
use ledger_core::repo::{Repo, SnapshotOptions};
use ledger_core::verify;
use std::fs;
use std::path::Path;
use std::time::{Duration, SystemTime};

fn snap(repo: &mut Repo, msg: &str) -> ledger_core::Snapshot {
    repo.snapshot(&SnapshotOptions::new(msg, Author::human("test"))).unwrap()
}

fn noise(seed: &str, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    blake3::Hasher::new().update(seed.as_bytes()).finalize_xof().fill(&mut v);
    v
}

/// formal/tla/Gc.tla, flag OrigCompaction (GC-1, DUR-5). Compaction writes
/// a pack's live entries in index order, and packs are named by the hash of
/// their bytes. Compacting a pack that a previous GC produced, and whose
/// entries are all still live, therefore rewrites the very same key: `put`
/// sees it exists, and GC then deletes the pack it just "wrote", losing
/// every object in it. Small packs fall under the live-share threshold
/// because the threshold counts the index and footer as garbage.
#[test]
fn recompacting_a_compacted_pack_keeps_its_objects() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.txt"), b"hello").unwrap();
    fs::write(dir.path().join("b.txt"), b"world").unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    snap(&mut repo, "one");
    fs::write(dir.path().join("b.txt"), b"world, again").unwrap();
    snap(&mut repo, "two");
    let opts = GcOptions { keep_days: Some(0.0), keep_min: 1, grace: Duration::ZERO, ..Default::default() };
    for _ in 0..3 {
        gc(&mut repo, &opts).unwrap();
    }
    drop(repo);
    let repo = Repo::open(dir.path()).unwrap();
    verify::verify(&repo).unwrap();
    assert_eq!(repo.read_file_range(&repo.head().unwrap().unwrap(), Path::new("a.txt"), 0, 5).unwrap(), b"hello");
}

/// Age every loose object (not packs) past the GC grace period.
fn age_loose_objects(objects: &Path) {
    let old = filetime::FileTime::from_system_time(SystemTime::now() - Duration::from_secs(3600));
    for e in walkdir::WalkDir::new(objects).into_iter().flatten() {
        let rel = e.path().strip_prefix(objects).unwrap();
        if e.file_type().is_file() && !rel.starts_with("packs") {
            filetime::set_file_mtime(e.path(), old).unwrap();
        }
    }
}

/// formal/tla/Gc.tla, flag OrigCache (DUR-2, then DUR-1). `ledger status`
/// records scan-cache entries for manifests no commit refers to. GC then
/// deletes their (old, loose) chunks but keeps the young pack holding the
/// manifest; the next snapshot trusts the cache because the manifest is
/// present, and commits a file whose chunks are gone.
#[test]
fn gc_never_leaves_the_scan_cache_pointing_at_deleted_chunks() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.txt"), b"first").unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    snap(&mut repo, "one");
    // A large file, seen only by a probe (`ledger status`): its chunks are
    // loose, its manifest is packed. Back-date the file so the probe caches it.
    let big = dir.path().join("model.bin");
    fs::write(&big, noise("big", 5_000_000)).unwrap();
    filetime::set_file_mtime(&big, filetime::FileTime::from_unix_time(1_600_000_000, 0)).unwrap();
    repo.snapshot(&SnapshotOptions::probe()).unwrap();
    drop(repo);
    // Time passes for the loose chunks only (e.g. they were stored earlier by
    // a snapshot that crashed, and the probe deduplicated against them).
    age_loose_objects(&dir.path().join(".ledger/objects"));
    let mut repo = Repo::open(dir.path()).unwrap();
    gc(&mut repo, &GcOptions::default()).unwrap();
    snap(&mut repo, "two");
    verify::verify(&repo).unwrap();
}

/// formal/tla/Gc.tla, flag OrigDryRun (GC-3). A dry run used to evaluate
/// the proposed horizon by writing it to the metadata store and writing the
/// old one back afterwards; a crash in between made the dry run's pruning
/// permanent. A dry run must not write the metadata at all: here it must
/// succeed while another connection holds the database's write lock.
#[test]
fn dry_run_gc_does_not_write_the_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    for i in 0..3 {
        fs::write(dir.path().join("f.txt"), format!("v{i}")).unwrap();
        snap(&mut repo, &format!("s{i}"));
    }
    let other = rusqlite::Connection::open(dir.path().join(".ledger/meta.db")).unwrap();
    other.execute_batch("BEGIN IMMEDIATE; INSERT INTO settings (key, value) VALUES ('probe', 'x');").unwrap();
    let opts = GcOptions { keep_days: Some(0.0), keep_min: 1, grace: Duration::ZERO, dry_run: true, ..Default::default() };
    let r = gc(&mut repo, &opts).unwrap();
    assert_eq!(r.commits_pruned, 2);
    other.execute_batch("ROLLBACK").unwrap();
    assert!(repo.horizon().unwrap().is_none());
    assert_eq!(repo.log(None, usize::MAX).unwrap().len(), 3);
}

/// Runs every TLA+ model and mutation check (`formal/check.sh`). Needs Java
/// and takes about ten minutes, so it is ignored by default:
/// `cargo test -p ledger-core --test formal_findings -- --ignored`.
#[test]
#[ignore]
fn tla_models_and_mutation_checks() {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../formal/check.sh");
    let status = std::process::Command::new("bash").arg(script).status().expect("running formal/check.sh");
    assert!(status.success(), "formal/check.sh reported a failure");
}
