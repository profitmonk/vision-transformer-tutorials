//! Paths on the command line are relative to where ledger runs (like git),
//! and a path that matches nothing is an error rather than a silent no-op.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

fn ledger(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ledger")).arg("-C").arg(dir).args(args).output().unwrap()
}

fn ok(dir: &Path, args: &[&str]) -> String {
    let out = ledger(dir, args);
    assert!(out.status.success(), "ledger {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn restore_undo_and_cat_resolve_paths_like_a_shell() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("sub/deeper")).unwrap();
    fs::write(root.join("sub/a.txt"), b"a1").unwrap();
    fs::write(root.join("sub/deeper/b.txt"), b"b1").unwrap();
    fs::write(root.join("top.txt"), b"t1").unwrap();
    ok(root, &["init"]);
    for f in ["sub/a.txt", "sub/deeper/b.txt", "top.txt"] {
        fs::write(root.join(f), b"changed").unwrap();
    }
    ok(root, &["snapshot"]);

    // From a subdirectory: plain, ./ and ../ forms.
    let sub = root.join("sub");
    ok(&sub, &["restore", "HEAD~1", "a.txt"]);
    assert_eq!(fs::read(root.join("sub/a.txt")).unwrap(), b"a1");
    ok(&sub, &["restore", "HEAD~2", "./deeper/../deeper/b.txt"]);
    assert_eq!(fs::read(root.join("sub/deeper/b.txt")).unwrap(), b"b1");
    assert_eq!(ok(&sub, &["cat", "HEAD~3", "../top.txt"]), "t1");
    // Absolute paths inside the repository work too.
    ok(&sub, &["restore", "HEAD~3", root.join("top.txt").to_str().unwrap()]);
    assert_eq!(fs::read(root.join("top.txt")).unwrap(), b"t1");

    // Outside the repository, or matching nothing: an error, not "Already matches".
    let out = ledger(&sub, &["restore", "HEAD", "/etc/passwd"]);
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("outside the repository"));
    let out = ledger(&sub, &["restore", "HEAD", "no-such-file.txt"]);
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("sub/no-such-file.txt"));

    // A session undo from a subdirectory.
    let run = ledger(root, &["run", "--no-checkpoints", "--", "sh", "-c", "echo agent > sub/a.txt; echo agent > top.txt"]);
    assert!(run.status.success());
    ok(&sub, &["undo", "1", "a.txt"]);
    assert_eq!(fs::read(root.join("sub/a.txt")).unwrap(), b"a1");
    assert_eq!(fs::read(root.join("top.txt")).unwrap(), b"agent\n");
}
