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
