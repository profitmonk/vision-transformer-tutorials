//! End-to-end: snapshot, diff, restore and sessions on real folders.

use ledger_core::diff::{diff_trees, summarize, ChangeKind};
use ledger_core::objects::Author;
use ledger_core::repo::{Repo, SnapshotOptions};
use ledger_core::restore::{restore, RestoreOptions};
use ledger_core::{session, verify};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

/// Recursively capture a folder (excluding .ledger) as path -> (kind, bytes, mode).
fn capture(root: &Path) -> BTreeMap<PathBuf, (char, Vec<u8>, u32)> {
    let mut m = BTreeMap::new();
    for e in walkdir::WalkDir::new(root).min_depth(1).into_iter().filter_entry(|e| e.file_name() != ".ledger") {
        let e = e.unwrap();
        let rel = e.path().strip_prefix(root).unwrap().to_path_buf();
        let md = fs::symlink_metadata(e.path()).unwrap();
        let mode = md.permissions().mode() & 0o7777;
        let v = if md.is_dir() {
            ('d', vec![], mode)
        } else if md.file_type().is_symlink() {
            ('l', fs::read_link(e.path()).unwrap().into_os_string().into_encoded_bytes(), 0)
        } else {
            ('f', fs::read(e.path()).unwrap(), mode)
        };
        m.insert(rel, v);
    }
    m
}

fn write(root: &Path, rel: &str, data: &[u8]) {
    let p = root.join(rel);
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    fs::write(p, data).unwrap();
}

fn noise(seed: &str, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    blake3::Hasher::new().update(seed.as_bytes()).finalize_xof().fill(&mut v);
    v
}

fn populate(root: &Path) {
    write(root, "README.md", b"# project\n");
    write(root, "docs/plan.md", &b"line of a plan\n".repeat(5000));
    write(root, "docs/notes/a.txt", b"alpha");
    write(root, "docs/notes/b.txt", b"beta");
    write(root, "data/blob.bin", &noise("blob", 3_000_000));
    write(root, "data/empty.txt", b"");
    for i in 0..30 {
        write(root, &format!("receipts/r{i:02}.txt"), format!("receipt {i}\n").as_bytes());
    }
    std::os::unix::fs::symlink("docs/plan.md", root.join("plan-link")).unwrap();
    fs::set_permissions(root.join("README.md"), fs::Permissions::from_mode(0o600)).unwrap();
}

fn snap(repo: &mut Repo, msg: &str) -> ledger_core::Snapshot {
    repo.snapshot(&SnapshotOptions::new(msg, Author::human("test"))).unwrap()
}

#[test]
fn snapshot_is_deterministic_and_incremental() {
    let dir = tempfile::tempdir().unwrap();
    populate(dir.path());
    let mut repo = Repo::init(dir.path()).unwrap();
    let s1 = snap(&mut repo, "one");
    assert!(s1.commit.is_some());
    assert!(s1.skipped.is_empty(), "{:?}", s1.skipped);
    assert_eq!(s1.stats.files, 36);

    // Unchanged folder: same tree, no new commit.
    let s2 = snap(&mut repo, "two");
    assert_eq!(s2.tree, s1.tree);
    assert!(s2.commit.is_none());
    assert_eq!(s2.stats.chunks_new, 0);

    // Edit one file: only it is new; big blob is deduped.
    write(dir.path(), "docs/notes/a.txt", b"alpha v2");
    let s3 = snap(&mut repo, "three");
    assert!(s3.commit.is_some());
    assert_eq!(s3.stats.chunks_new, 1);

    let r = verify::verify(&repo).unwrap();
    assert_eq!(r.commits, 2);
}

#[test]
fn appending_to_large_file_reuses_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let big = noise("big", 20 * 1024 * 1024);
    write(dir.path(), "video.mp4", &big);
    let mut repo = Repo::init(dir.path()).unwrap();
    let s1 = snap(&mut repo, "one");
    let mut more = big.clone();
    more.extend(noise("tail", 1024 * 1024));
    // Insert bytes near the start too: content-defined chunking keeps later chunks.
    more.splice(1000..1000, noise("insert", 4096));
    write(dir.path(), "video.mp4", &more);
    let s2 = snap(&mut repo, "two");
    assert!(s2.stats.chunks_reused >= s1.stats.chunks_new.saturating_sub(3), "{:?} vs {:?}", s2.stats, s1.stats);
    let c = repo.read_commit(&s2.commit.unwrap()).unwrap();
    let e = repo.lookup(&c.tree_id(), Path::new("video.mp4")).unwrap().unwrap();
    let mut out = Vec::new();
    repo.write_file_content(&e.object_id().unwrap(), &mut out).unwrap();
    assert_eq!(out, more);
}

#[test]
fn diff_reports_changes_renames_and_flags() {
    let dir = tempfile::tempdir().unwrap();
    populate(dir.path());
    let mut repo = Repo::init(dir.path()).unwrap();
    let a = snap(&mut repo, "a").tree;
    fs::remove_dir_all(dir.path().join("receipts")).unwrap();
    fs::rename(dir.path().join("docs/plan.md"), dir.path().join("docs/plan-final.md")).unwrap();
    write(dir.path(), "README.md", b"");
    write(dir.path(), "new.txt", b"new");
    let b = snap(&mut repo, "b").tree;
    let changes = diff_trees(&repo, Some(a), Some(b)).unwrap();
    let s = summarize(&changes, Some(36));
    assert_eq!(s.renamed, 1);
    assert_eq!(s.deleted, 30);
    assert_eq!(s.added, 1);
    assert!(s.flags.iter().any(|f| f.starts_with("bulk delete: 30 files")), "{:?}", s.flags);
    assert!(s.flags.iter().any(|f| f.contains("folder deleted: receipts/")), "{:?}", s.flags);
    assert!(s.flags.iter().any(|f| f.contains("file emptied: README.md")), "{:?}", s.flags);
    assert!(changes.iter().any(|c| c.kind == ChangeKind::Modified));
}

#[test]
fn restore_is_byte_identical_and_reversible() {
    let dir = tempfile::tempdir().unwrap();
    populate(dir.path());
    let original = capture(dir.path());
    let mut repo = Repo::init(dir.path()).unwrap();
    let c1 = snap(&mut repo, "good").commit.unwrap();

    // Wreck it.
    fs::remove_dir_all(dir.path().join("docs")).unwrap();
    fs::remove_file(dir.path().join("plan-link")).unwrap();
    write(dir.path(), "data/blob.bin", b"overwritten");
    write(dir.path(), "README.md", b"junk");
    fs::set_permissions(dir.path().join("README.md"), fs::Permissions::from_mode(0o644)).unwrap();
    write(dir.path(), "docs", b"a file where a folder was");
    write(dir.path(), "stray/new.txt", b"x");
    let wrecked = capture(dir.path());

    let out = restore(&mut repo, &RestoreOptions { target: c1, paths: vec![], message: None, session: None }).unwrap();
    assert!(out.verified);
    assert_eq!(capture(dir.path()), original);

    // Undo the restore: back to the wrecked state.
    let cp = out.checkpoint.unwrap();
    let out2 = restore(&mut repo, &RestoreOptions { target: cp, paths: vec![], message: None, session: None }).unwrap();
    assert!(out2.verified);
    assert_eq!(capture(dir.path()), wrecked);
    verify::verify(&repo).unwrap();
}

#[test]
fn restore_of_mode_and_mtime_change_verifies() {
    // Found on the Linux kernel v6.11 -> v6.12 checkout (testing/RESULTS.md): a
    // file whose mode and mtime changed but whose content did not was restored
    // with the old mode but the new mtime, so restore reported a false
    // "verification found differences".
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "script.sh", b"echo hi\n");
    let old = filetime::FileTime::from_unix_time(1_600_000_000, 0);
    filetime::set_file_mtime(dir.path().join("script.sh"), old).unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    let c1 = snap(&mut repo, "before").commit.unwrap();
    fs::set_permissions(dir.path().join("script.sh"), fs::Permissions::from_mode(0o755)).unwrap();
    filetime::set_file_mtime(dir.path().join("script.sh"), filetime::FileTime::from_unix_time(1_700_000_000, 0)).unwrap();
    snap(&mut repo, "chmod +x");
    let out = restore(&mut repo, &RestoreOptions { target: c1, paths: vec![], message: None, session: None }).unwrap();
    assert!(out.verified);
    let md = fs::metadata(dir.path().join("script.sh")).unwrap();
    assert_eq!(md.permissions().mode() & 0o7777, 0o644);
    assert_eq!(filetime::FileTime::from_last_modification_time(&md), old);
}

#[test]
fn partial_restore_touches_only_selected_paths() {
    let dir = tempfile::tempdir().unwrap();
    populate(dir.path());
    let mut repo = Repo::init(dir.path()).unwrap();
    let c1 = snap(&mut repo, "good").commit.unwrap();
    fs::remove_dir_all(dir.path().join("receipts")).unwrap();
    write(dir.path(), "README.md", b"keep this edit");
    restore(&mut repo, &RestoreOptions { target: c1, paths: vec!["receipts".into()], message: None, session: None }).unwrap();
    assert_eq!(fs::read(dir.path().join("receipts/r07.txt")).unwrap(), b"receipt 7\n");
    assert_eq!(fs::read(dir.path().join("README.md")).unwrap(), b"keep this edit");
}

#[test]
fn session_undo_after_rm_rf() {
    let dir = tempfile::tempdir().unwrap();
    populate(dir.path());
    let original = capture(dir.path());
    let mut repo = Repo::init(dir.path()).unwrap();
    let st = session::start(&mut repo, "tidy", "agent --tidy").unwrap();

    // The "agent" deletes everything and leaves one file.
    for e in fs::read_dir(dir.path()).unwrap() {
        let p = e.unwrap().path();
        if p.file_name().unwrap() != ".ledger" {
            let md = fs::symlink_metadata(&p).unwrap();
            if md.is_dir() { fs::remove_dir_all(&p).unwrap() } else { fs::remove_file(&p).unwrap() }
        }
    }
    write(dir.path(), "TIDY.md", b"I cleaned up!");

    let fin = session::finish(&mut repo, st.id, "agent").unwrap();
    let s = summarize(&fin.changes, Some(fin.files_before));
    assert_eq!(s.deleted, 36);
    assert!(s.flags[0].starts_with("bulk delete"));

    // A later human edit blocks a blind undo.
    write(dir.path(), "TIDY.md", b"human edit after the session");
    assert!(session::undo(&mut repo, st.id, vec![], false).is_err());
    write(dir.path(), "TIDY.md", b"I cleaned up!");

    let out = session::undo(&mut repo, st.id, vec![], false).unwrap();
    assert!(out.verified);
    assert_eq!(capture(dir.path()), original);
    let events = repo.meta.events().unwrap();
    assert!(events.iter().any(|e| e.kind == "session-end"));
    assert_eq!(repo.meta.verify_events().unwrap(), events.len());
}

#[test]
fn unreadable_file_is_kept_not_deleted() {
    if unsafe_is_root() {
        eprintln!("skipping: running as root, permissions are not enforced");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    populate(dir.path());
    let mut repo = Repo::init(dir.path()).unwrap();
    let a = snap(&mut repo, "a").tree;
    fs::set_permissions(dir.path().join("docs/notes/a.txt"), fs::Permissions::from_mode(0o000)).unwrap();
    write(dir.path(), "docs/notes/a.txt", b"");
    let s = repo.snapshot(&SnapshotOptions::probe()).unwrap();
    assert_eq!(s.skipped.len(), 1);
    let changes = diff_trees(&repo, Some(a), Some(s.tree)).unwrap();
    assert!(changes.iter().all(|c| c.kind != ChangeKind::Deleted));
}

/// Root ignores file permissions, so the unreadable-file test can't run as root.
fn unsafe_is_root() -> bool {
    use std::os::unix::fs::MetadataExt;
    let p = std::env::temp_dir().join(format!("ledger-uid-probe-{}", std::process::id()));
    fs::write(&p, b"").ok();
    let uid = fs::metadata(&p).map(|m| m.uid()).unwrap_or(1);
    fs::remove_file(&p).ok();
    uid == 0
}

// ---------- packfiles, GC, retention, checkpoints ----------

use ledger_core::gc::{gc, GcOptions};
use std::time::Duration;

fn gc_now(keep_days: Option<f64>, keep_min: usize) -> GcOptions {
    GcOptions { keep_days, keep_min, grace: Duration::ZERO, ..Default::default() }
}

#[test]
fn small_files_go_into_few_packs() {
    let dir = tempfile::tempdir().unwrap();
    for i in 0..3000 {
        write(dir.path(), &format!("d{}/f{i}.txt", i % 30), format!("file {i}\n").as_bytes());
    }
    let mut repo = Repo::init(dir.path()).unwrap();
    snap(&mut repo, "one");
    let st = verify::stats(&repo).unwrap();
    assert_eq!(st.loose_objects, 0);
    assert!(st.packs <= 2, "{} packs", st.packs);
    drop(repo);
    // Everything is readable after reopening (index rebuilt from pack files).
    let repo = Repo::open(dir.path()).unwrap();
    let r = verify::verify(&repo).unwrap();
    assert_eq!(r.manifests, 3000);
}

#[test]
fn gc_removes_garbage_and_keeps_everything_reachable() {
    let dir = tempfile::tempdir().unwrap();
    populate(dir.path());
    let mut repo = Repo::init(dir.path()).unwrap();
    snap(&mut repo, "one");
    // Probe snapshots write objects that no commit references.
    write(dir.path(), "scratch.bin", &noise("scratch", 3 * 1024 * 1024));
    repo.snapshot(&SnapshotOptions::probe()).unwrap();
    fs::remove_file(dir.path().join("scratch.bin")).unwrap();
    let before = verify::verify(&repo).unwrap();
    assert!(before.unreachable > 0);

    let dry = gc(&mut repo, &GcOptions { dry_run: true, ..gc_now(None, 10) }).unwrap();
    assert!(dry.bytes_freed > 0);
    assert!(verify::verify(&repo).unwrap().unreachable == before.unreachable, "dry run deleted something");

    let r = gc(&mut repo, &gc_now(None, 10)).unwrap();
    assert!(r.loose_deleted >= 1);
    let after = verify::verify(&repo).unwrap();
    assert_eq!(after.unreachable, 0);
    assert_eq!(after.commits, before.commits);
}

#[test]
fn retention_prunes_old_history_but_head_restores() {
    let dir = tempfile::tempdir().unwrap();
    populate(dir.path());
    let mut repo = Repo::init(dir.path()).unwrap();
    for i in 0..5 {
        write(dir.path(), "data/blob.bin", &noise(&format!("v{i}"), 2 * 1024 * 1024));
        snap(&mut repo, &format!("v{i}"));
    }
    let head = repo.head().unwrap().unwrap();
    let st_before = verify::stats(&repo).unwrap();
    // keep_days = 0 prunes everything except the newest keep_min snapshots.
    let r = gc(&mut repo, &gc_now(Some(0.0), 2)).unwrap();
    assert_eq!(r.commits_kept, 2);
    assert!(r.commits_pruned >= 3);
    assert_eq!(repo.log(None, 100).unwrap().len(), 2);
    assert!(repo.resolve("HEAD~5").is_err());
    let st_after = verify::stats(&repo).unwrap();
    assert!(st_after.stored_bytes < st_before.stored_bytes);
    verify::verify(&repo).unwrap();

    // Wreck and restore from what's left.
    let original = capture(dir.path());
    write(dir.path(), "data/blob.bin", b"x");
    restore(&mut repo, &RestoreOptions { target: head, paths: vec![], message: None, session: None }).unwrap();
    assert_eq!(capture(dir.path()), original);
}

#[test]
fn retention_never_prunes_an_open_session() {
    let dir = tempfile::tempdir().unwrap();
    populate(dir.path());
    let mut repo = Repo::init(dir.path()).unwrap();
    let st = session::start(&mut repo, "agent", "agent").unwrap();
    for i in 0..4 {
        write(dir.path(), "README.md", format!("v{i}").as_bytes());
        snap(&mut repo, "later");
    }
    session::finish(&mut repo, st.id, "agent").unwrap();
    gc(&mut repo, &gc_now(Some(0.0), 1)).unwrap();
    // The session is still under review, so its start must survive.
    assert!(repo.read_commit(&st.start).is_ok());
    assert!(repo.log(None, 100).unwrap().iter().any(|(id, _)| *id == st.start));

    // Once accepted, it can be pruned and is marked expired.
    session::accept(&mut repo, st.id).unwrap();
    let r = gc(&mut repo, &gc_now(Some(0.0), 1)).unwrap();
    assert_eq!(r.sessions_expired, 1);
    assert!(session::undo(&mut repo, st.id, vec![], true).is_err());
    verify::verify(&repo).unwrap();
}

#[test]
fn checkpoints_allow_rewinding_inside_a_session() {
    let dir = tempfile::tempdir().unwrap();
    populate(dir.path());
    let mut repo = Repo::init(dir.path()).unwrap();
    let st = session::start(&mut repo, "agent", "agent").unwrap();
    write(dir.path(), "step.txt", b"step 1");
    let c1 = session::checkpoint(&mut repo, st.id, "agent").unwrap().unwrap();
    assert!(session::checkpoint(&mut repo, st.id, "agent").unwrap().is_none(), "no change, no checkpoint");
    let after_step1 = capture(dir.path());
    write(dir.path(), "step.txt", b"step 2: broke things");
    fs::remove_dir_all(dir.path().join("docs")).unwrap();
    session::finish(&mut repo, st.id, "agent").unwrap();
    let commits = session::session_commits(&repo, st.id).unwrap();
    assert_eq!(commits.len(), 2);
    assert_eq!(commits[0].0, c1);
    // Rewind to the checkpoint, not all the way to the start.
    restore(&mut repo, &RestoreOptions { target: c1, paths: vec![], message: None, session: Some(st.id) }).unwrap();
    assert_eq!(capture(dir.path()), after_step1);
}

/// Real-data finding F1: a store write failure (disk full, I/O error) must
/// abort the snapshot, not be mistaken for an unreadable source file and
/// silently recorded as "unchanged".
#[test]
fn store_write_failure_aborts_snapshot_instead_of_skipping() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "a.txt", b"hello");
    let mut repo = Repo::init(dir.path()).unwrap();
    let c1 = snap(&mut repo, "one").commit.unwrap();

    // Occupy every loose-object shard name with a plain file, so creating any
    // loose object fails (ENOTDIR), even for root, like a full disk would.
    let objects = dir.path().join(".ledger/objects");
    let mut blockers = Vec::new();
    for b in 0..=255u8 {
        let p = objects.join(format!("{b:02x}"));
        if !p.exists() {
            fs::write(&p, b"").unwrap();
            blockers.push(p);
        }
    }
    write(dir.path(), "big.bin", &noise("big", 3 * 1024 * 1024)); // stored loose
    let err = repo.snapshot(&SnapshotOptions::new("two", Author::human("test"))).unwrap_err();
    assert!(format!("{err:#}").contains("object store"), "{err:#}");
    assert_eq!(repo.head().unwrap(), Some(c1), "a failed snapshot must not move the ref");

    for p in blockers {
        fs::remove_file(p).unwrap();
    }
    let s = snap(&mut repo, "two");
    assert!(s.commit.is_some());
    assert!(repo.lookup(&s.tree, Path::new("big.bin")).unwrap().is_some());
    verify::verify(&repo).unwrap();
}

// ---------- .ledgerignore ----------

#[test]
fn ledgerignore_excludes_paths_and_restore_never_touches_them() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "src/main.rs", b"fn main() {}");
    write(root, "target/debug/app", b"binary v1");
    write(root, "node_modules/x/index.js", b"module");
    write(root, "logs/keep.log", b"keep");
    write(root, "logs/drop.log", b"drop");
    write(root, ".ledgerignore", b"target/\nnode_modules/\n*.log\n!keep.log\n");
    let mut repo = Repo::init(root).unwrap();
    let s1 = snap(&mut repo, "one");
    let c1 = s1.commit.unwrap();
    for (p, kept) in [
        ("src/main.rs", true),
        ("logs/keep.log", true),
        (".ledgerignore", true),
        ("target/debug/app", false),
        ("node_modules/x/index.js", false),
        ("logs/drop.log", false),
    ] {
        assert_eq!(repo.lookup(&s1.tree, Path::new(p)).unwrap().is_some(), kept, "{p}");
    }
    assert!(s1.stats.ignored_by_rules >= 3);

    // Changes under ignored paths are invisible to snapshots...
    write(root, "target/debug/app", b"binary v2");
    assert!(snap(&mut repo, "build").commit.is_none());

    // ...and restore/undo never write or delete them, even when a snapshot
    // taken under older rules still contains them.
    write(root, "src/main.rs", b"broken");
    fs::write(root.join(".ledgerignore"), b"target/\nnode_modules/\n*.log\n!keep.log\nsrc/generated/\n").unwrap();
    write(root, "src/generated/gen.rs", b"generated");
    let out = restore(&mut repo, &RestoreOptions { target: c1, paths: vec![], message: None, session: None }).unwrap();
    assert!(out.verified);
    assert_eq!(fs::read(root.join("src/main.rs")).unwrap(), b"fn main() {}");
    assert_eq!(fs::read(root.join("target/debug/app")).unwrap(), b"binary v2");
    assert_eq!(fs::read(root.join("src/generated/gen.rs")).unwrap(), b"generated");
    assert_eq!(fs::read(root.join("logs/drop.log")).unwrap(), b"drop");
    // The rules file itself is restored like any file.
    assert_eq!(fs::read(root.join(".ledgerignore")).unwrap(), b"target/\nnode_modules/\n*.log\n!keep.log\n");
    verify::verify(&repo).unwrap();
}
