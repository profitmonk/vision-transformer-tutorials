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
    let inside = format!("file://{}", home.join("Google Drive/bucket").display());
    let err = fails(&plain, &home, &["remote", "add", "gdrive", &inside]);
    assert!(err.contains("Google Drive"), "{err}");
    ok(&plain, &home, &["remote", "add", "gdrive", &inside, "--allow-cloud-folder"]);
    ok(&plain, &home, &["push", "gdrive"]);
    ok(&plain, &home, &["fetch", "gdrive"]);
}

fn ledger_pass(dir: &Path, home: &Path, pass: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ledger"))
        .env("HOME", home)
        .env("LEDGER_PASSPHRASE", pass)
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .unwrap()
}

/// Encryption and sync together (added when the two features merged): a
/// second machine joins an encrypted repository through its remote with the
/// passphrase; the remote holds no plaintext; repositories with a different
/// key, or unencrypted ones, can't push to it or fetch from it.
#[test]
fn encrypted_repositories_sync_by_joining() {
    let t = tempfile::tempdir().unwrap();
    let home = t.path().join("home");
    let (a, b, c, d) = (t.path().join("a"), t.path().join("b"), t.path().join("c"), t.path().join("d"));
    for x in [&home, &a, &b, &c, &d] {
        fs::create_dir_all(x).unwrap();
    }
    fs::write(a.join("plan.txt"), "launch the falcon programme on tuesday").unwrap();
    fs::write(a.join("video.mp4"), vec![9u8; 3 << 20]).unwrap();
    let bucket = t.path().join("bucket");
    let url = format!("file://{}", bucket.display());
    let pass = "pass phrase for both machines";
    let run = |dir: &Path, p: &str, args: &[&str]| ledger_pass(dir, &home, p, args);
    let must = |o: Output, what: &str| {
        assert!(o.status.success(), "{what}: {}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        String::from_utf8_lossy(&o.stdout).into_owned()
    };

    must(run(&a, pass, &["init", "--encrypt"]), "init A");
    must(run(&a, pass, &["remote", "add", "origin", &url]), "remote add");
    must(run(&a, pass, &["push"]), "push A");

    // The remote holds only sealed objects plus the wrapped key file.
    for e in walkdir::WalkDir::new(&bucket).into_iter().flatten().filter(|e| e.file_type().is_file()) {
        let bytes = fs::read(e.path()).unwrap();
        assert!(!bytes.windows(7).any(|w| w == b"falcon "), "{} leaks content", e.path().display());
        assert!(!bytes.windows(8).any(|w| w == b"plan.txt"), "{} leaks a name", e.path().display());
    }

    // B joins with the passphrase and checks out exactly A's files.
    let out = must(run(&b, pass, &["init", "--join", &url]), "join B");
    assert!(out.contains("Joined") && out.contains("(encrypted)") && out.contains("Verified"), "{out}");
    assert_eq!(fs::read_to_string(b.join("plan.txt")).unwrap(), "launch the falcon programme on tuesday");

    // B pushes a change; A fetches and sees it.
    fs::write(b.join("plan.txt"), "postponed to friday").unwrap();
    must(run(&b, pass, &["snapshot", "-m", "from b"]), "snapshot B");
    must(run(&b, pass, &["push"]), "push B");
    must(run(&a, pass, &["pull"]), "pull A");
    must(run(&a, pass, &["fast-forward"]), "fast-forward A");
    assert_eq!(fs::read_to_string(a.join("plan.txt")).unwrap(), "postponed to friday");

    // A wrong passphrase can't join, and leaves nothing behind: a retry with
    // the right one works.
    assert!(!run(&c, "wrong", &["init", "--join", &url]).status.success());
    assert!(!c.join(".ledger").exists(), "a failed join must not leave a store behind");
    must(run(&c, pass, &["init", "--join", &url]), "join C after a wrong passphrase");

    // A different encrypted repository, or an unencrypted one, is refused.
    let e = t.path().join("e");
    fs::create_dir_all(&e).unwrap();
    must(run(&e, "another key", &["init", "--encrypt"]), "init E");
    must(run(&e, "another key", &["remote", "add", "origin", &url]), "remote add E");
    let err = String::from_utf8_lossy(&run(&e, "another key", &["push"]).stderr).into_owned();
    assert!(err.contains("different key"), "{err}");
    let err = String::from_utf8_lossy(&run(&e, "another key", &["fetch"]).stderr).into_owned();
    assert!(err.contains("different key"), "{err}");
    must(run(&d, "", &["init"]), "init D");
    must(run(&d, "", &["remote", "add", "origin", &url]), "remote add D");
    let err = String::from_utf8_lossy(&run(&d, "", &["push"]).stderr).into_owned();
    assert!(err.contains("encrypted repository") && err.contains("unencrypted"), "{err}");
}
