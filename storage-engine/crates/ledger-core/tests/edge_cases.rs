//! Edge cases: awkward names, deep trees, special files, races, and restore
//! safety around symlinks.

mod common;

use common::{assert_same, capture};
use ledger_core::objects::Author;
use ledger_core::repo::{Repo, SnapshotOptions};
use ledger_core::restore::{restore, RestoreOptions};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;

fn snap(repo: &mut Repo, msg: &str) -> ledger_core::Snapshot {
    repo.snapshot(&SnapshotOptions::new(msg, Author::human("test"))).unwrap()
}

fn restore_to(repo: &mut Repo, target: ledger_core::ObjectId, paths: &[&str]) -> ledger_core::restore::RestoreOutcome {
    restore(
        repo,
        &RestoreOptions { target, paths: paths.iter().map(PathBuf::from).collect(), message: None, session: None },
    )
    .unwrap()
}

/// A partial restore must never write through a symlink that now sits where
/// the snapshot had a directory: that would put files outside the folder.
#[test]
fn partial_restore_does_not_write_through_symlinked_parent() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("folder");
    let outside = tmp.path().join("outside");
    fs::create_dir_all(root.join("docs")).unwrap();
    fs::create_dir_all(&outside).unwrap();
    fs::write(root.join("docs/plan.md"), b"the plan").unwrap();
    fs::write(outside.join("plan.md"), b"someone else's file").unwrap();
    let mut repo = Repo::init(&root).unwrap();
    let c1 = snap(&mut repo, "one").commit.unwrap();
    let before = capture(&root);

    // An agent replaces docs/ with a symlink to a folder outside.
    fs::remove_dir_all(root.join("docs")).unwrap();
    std::os::unix::fs::symlink(&outside, root.join("docs")).unwrap();
    snap(&mut repo, "two");

    let out = restore_to(&mut repo, c1, &["docs/plan.md"]);
    assert_eq!(fs::read(outside.join("plan.md")).unwrap(), b"someone else's file");
    assert!(out.verified);
    assert!(fs::symlink_metadata(root.join("docs")).unwrap().is_dir());
    assert_same(&before, &capture(&root), "after partial restore");
}

/// Partial restore of a path whose parent no longer exists recreates the
/// parent with its recorded mode, not the default.
#[test]
fn partial_restore_recreates_parent_with_its_mode() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("private/deeper")).unwrap();
    fs::write(root.join("private/deeper/key"), b"k").unwrap();
    fs::set_permissions(root.join("private"), fs::Permissions::from_mode(0o700)).unwrap();
    let mut repo = Repo::init(root).unwrap();
    let c1 = snap(&mut repo, "one").commit.unwrap();
    fs::remove_dir_all(root.join("private")).unwrap();
    snap(&mut repo, "two");
    assert!(restore_to(&mut repo, c1, &["private/deeper/key"]).verified);
    assert_eq!(fs::metadata(root.join("private")).unwrap().permissions().mode() & 0o7777, 0o700);
    assert_eq!(fs::read(root.join("private/deeper/key")).unwrap(), b"k");
}

/// chmod + touch on unchanged content: restore must put back both.
#[test]
fn restore_reverts_mode_and_mtime_together() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("f"), b"same").unwrap();
    filetime::set_file_mtime(root.join("f"), filetime::FileTime::from_unix_time(1_000_000_000, 5)).unwrap();
    let mut repo = Repo::init(root).unwrap();
    let c1 = snap(&mut repo, "one").commit.unwrap();
    let before = capture(root);
    fs::set_permissions(root.join("f"), fs::Permissions::from_mode(0o600)).unwrap();
    filetime::set_file_mtime(root.join("f"), filetime::FileTime::from_unix_time(1_500_000_000, 0)).unwrap();
    snap(&mut repo, "two");
    assert!(restore_to(&mut repo, c1, &[]).verified);
    assert_same(&before, &capture(root), "after restore");
}

/// A path that is neither in the snapshot nor in the folder is a mistake
/// (typo, wrong directory); saying "already matches" would hide it.
#[test]
fn restore_of_unknown_path_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a"), b"a").unwrap();
    let mut repo = Repo::init(dir.path()).unwrap();
    let c1 = snap(&mut repo, "one").commit.unwrap();
    let err = restore(
        &mut repo,
        &RestoreOptions { target: c1, paths: vec!["no/such/file".into()], message: None, session: None },
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("no/such/file"), "{err:#}");
}
