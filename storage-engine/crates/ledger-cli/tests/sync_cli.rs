//! `ledger remote/push/fetch/pull/fast-forward/sync status` end to end, and
//! the PLAT-4 refusal to sync folders managed by another sync engine.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

fn ledger_env(dir: &Path, home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ledger")).env("HOME", home).arg("-C").arg(dir).args(args).output().unwrap()
}

fn ok(dir: &Path, home: &Path, args: &[&str]) -> String {
    let out = ledger_env(dir, home, args);
    assert!(out.status.success(), "ledger {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn fails(dir: &Path, home: &Path, args: &[&str]) -> String {
    let out = ledger_env(dir, home, args);
    assert!(!out.status.success(), "ledger {args:?} should fail: {}", String::from_utf8_lossy(&out.stdout));
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn push_fetch_pull_fast_forward() {
    let t = tempfile::tempdir().unwrap();
    let home = t.path().join("home");
    let (a, b) = (t.path().join("a"), t.path().join("b"));
    for d in [&home, &a, &b] {
        fs::create_dir_all(d).unwrap();
    }
    fs::create_dir_all(a.join("docs")).unwrap();
    fs::write(a.join("docs/readme.md"), "hello").unwrap();
    fs::write(a.join("big.mp4"), vec![7u8; 3 << 20]).unwrap();
    let url = format!("file://{}", t.path().join("bucket").display());

    ok(&a, &home, &["init"]);
    ok(&a, &home, &["remote", "add", "origin", &url]);
    assert!(ok(&a, &home, &["remote", "list"]).contains(&url));
    let out = ok(&a, &home, &["push"]);
    assert!(out.contains("Pushed"), "{out}");
    assert!(ok(&a, &home, &["push"]).contains("already at"));
    let st = ok(&a, &home, &["sync", "status"]);
    assert!(st.contains("operation\tpush origin") && st.contains("state\tfinished"), "{st}");

    ok(&b, &home, &["init"]);
    ok(&b, &home, &["remote", "add", "origin", &url]);
    let out = ok(&b, &home, &["pull", "origin"]);
    assert!(out.contains("Fetched remotes/origin/main") && out.contains("fast-forward"), "{out}");
    assert!(!b.join("docs").exists(), "pull must not touch the folder");
    let out = ok(&b, &home, &["fast-forward"]);
    assert!(out.contains("Verified"), "{out}");
    assert_eq!(fs::read_to_string(b.join("docs/readme.md")).unwrap(), "hello");
    assert!(ok(&b, &home, &["pull"]).contains("main matches"));

    // Both change; B pushes first; A is refused, then sees the divergence.
    fs::write(b.join("docs/readme.md"), "from b").unwrap();
    ok(&b, &home, &["snapshot", "-m", "b"]);
    ok(&b, &home, &["push"]);
    fs::write(a.join("docs/a.md"), "from a").unwrap();
    ok(&a, &home, &["snapshot", "-m", "a"]);
    let err = fails(&a, &home, &["push"]);
    assert!(err.contains("someone else pushed") && err.contains("nothing was overwritten"), "{err}");
    let out = ok(&a, &home, &["pull"]);
    assert!(out.contains("diverged"), "{out}");
    let err = fails(&a, &home, &["push"]);
    assert!(err.contains("diverged"), "{err}");
    // Taking the remote's files is an ordinary restore.
    ok(&a, &home, &["restore", "origin/main"]);
    assert_eq!(fs::read_to_string(a.join("docs/readme.md")).unwrap(), "from b");
    ok(&a, &home, &["verify"]);
}

#[test]
fn refuses_cloud_synced_folders_unless_overridden() {
    let t = tempfile::tempdir().unwrap();
    let home = t.path().join("home");
    let synced = home.join("Dropbox/project");
    let plain = t.path().join("plain");
    for d in [&synced, &plain] {
        fs::create_dir_all(d).unwrap();
    }
    fs::write(synced.join("f.txt"), "x").unwrap();
    fs::write(plain.join("f.txt"), "y").unwrap();
    let url = format!("file://{}", t.path().join("bucket").display());

    ok(&synced, &home, &["init"]);
    let err = fails(&synced, &home, &["remote", "add", "origin", &url]);
    assert!(err.contains("refusing to sync") && err.contains("Dropbox") && err.contains("--allow-cloud-folder"), "{err}");
    ok(&synced, &home, &["remote", "add", "origin", &url, "--allow-cloud-folder"]);
    ok(&synced, &home, &["push"]);

    // A remote directory inside a synced folder is refused too.
    ok(&plain, &home, &["init"]);
    let inside = format!("file://{}", home.join("Library/Mobile Documents/com~apple~CloudDocs/bucket").display());
    let err = fails(&plain, &home, &["remote", "add", "icloud", &inside]);
    assert!(err.contains("iCloud"), "{err}");
    // And a push from a folder that became synced after `remote add`.
    ok(&plain, &home, &["remote", "add", "origin", &url]);
    fs::write(t.path().join(".dropbox"), "").unwrap();
    let err = fails(&plain, &home, &["fetch"]);
    assert!(err.contains("refusing to sync"), "{err}");
    ok(&plain, &home, &["fetch", "--allow-cloud-folder"]);
}
