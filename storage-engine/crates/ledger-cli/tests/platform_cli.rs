//! `ledger init` in folders managed by cloud sync engines (PLAT-1), end to
//! end through the real detection. Uses a fake HOME, so the legacy
//! `~/Dropbox` and `~/OneDrive` locations apply on Linux too.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

fn ledger(home: &Path, dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ledger"))
        .env("HOME", home)
        .env_remove("XDG_DATA_HOME")
        .env_remove("LEDGER_DATA_DIR")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .unwrap()
}

fn ok(home: &Path, dir: &Path, args: &[&str]) -> (String, String) {
    let out = ledger(home, dir, args);
    let (o, e) = (String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned());
    assert!(out.status.success(), "ledger {args:?}: {e}");
    (o, e)
}

#[test]
fn init_in_a_synced_folder_keeps_the_store_outside() {
    let t = tempfile::tempdir().unwrap();
    let home = t.path().canonicalize().unwrap();
    let folder = home.join("Dropbox/Thesis");
    fs::create_dir_all(&folder).unwrap();
    fs::write(folder.join("draft.md"), b"draft").unwrap();

    let (out, _) = ok(&home, &folder, &["init"]);
    assert!(out.contains("synced by Dropbox"), "{out}");
    assert!(out.contains("outside it"), "{out}");
    let names: Vec<_> = fs::read_dir(&folder).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(names, vec!["draft.md"], "nothing added to the synced folder");
    let stores = home.join(".local/share/ledger/stores");
    assert_eq!(fs::read_dir(&stores).unwrap().count(), 1);

    fs::write(folder.join("draft.md"), b"draft 2").unwrap();
    let (st, _) = ok(&home, &folder, &["status"]);
    assert!(st.contains("M  draft.md"), "{st}");
    ok(&home, &folder, &["snapshot", "-m", "two"]);
    ok(&home, &folder, &["restore", "HEAD~1"]);
    assert_eq!(fs::read(folder.join("draft.md")).unwrap(), b"draft");
    let (stats, _) = ok(&home, &folder, &["stats"]);
    assert!(stats.contains("(outside the folder)"), "{stats}");
    ok(&home, &folder, &["verify"]);
}

#[test]
fn store_inside_override_warns_and_explicit_store_works() {
    let t = tempfile::tempdir().unwrap();
    let home = t.path().canonicalize().unwrap();
    let folder = home.join("OneDrive/Work");
    fs::create_dir_all(&folder).unwrap();
    let (_, err) = ok(&home, &folder, &["init", "--store-inside"]);
    assert!(err.contains("warning") && err.contains("OneDrive"), "{err}");
    assert!(folder.join(".ledger/MACHINE").is_file());

    // A store inside a synced folder is refused; elsewhere it is accepted.
    let other = home.join("OneDrive/Other");
    fs::create_dir_all(&other).unwrap();
    let bad = ledger(&home, &other, &["init", "--store", home.join("Dropbox/store").to_str().unwrap()]);
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("not synced"), "{}", String::from_utf8_lossy(&bad.stderr));
    let store = home.join("stores/other");
    ok(&home, &other, &["init", "--store", store.to_str().unwrap()]);
    assert!(store.join("meta.db").is_file() && !other.join(".ledger").exists());
}

#[test]
fn plain_folders_keep_the_in_folder_store() {
    let t = tempfile::tempdir().unwrap();
    let home = t.path().canonicalize().unwrap();
    let folder = home.join("code/app");
    fs::create_dir_all(&folder).unwrap();
    let (out, _) = ok(&home, &folder, &["init"]);
    assert!(!out.contains("synced"), "{out}");
    assert!(folder.join(".ledger/meta.db").is_file());
    assert!(folder.join(".ledger/.metadata_never_index").is_file());
}
