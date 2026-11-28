//! Platform safety (REQUIREMENTS §11): external stores, cloud placeholders,
//! filename collisions, extended attributes, conflict copies.
//!
//! macOS behaviour is simulated on Linux through the repository's
//! `PlatformPolicy` hooks: placeholders are files carrying a `user.` xattr,
//! and a case-insensitive, normalising filesystem is simulated by name rules.

use ledger_core::diff::diff_trees;
use ledger_core::location::{Registry, STORE_BINDING_FILE, STORE_MACHINE_FILE};
use ledger_core::objects::Author;
use ledger_core::platform::{self, Certainty, NameRules, Provider, SyncInfo};
use ledger_core::repo::{InitOptions, Repo, SnapshotOptions, StorePlacement};
use ledger_core::restore::{restore, RestoreOptions, RestoreRefusal};
use std::fs;
use std::path::{Path, PathBuf};

fn icloud(root: &Path) -> Option<Option<SyncInfo>> {
    Some(Some(SyncInfo { provider: Provider::ICloudDrive, certainty: Certainty::Synced, sync_root: root.to_path_buf() }))
}

fn snap(repo: &mut Repo, msg: &str) -> ledger_core::Snapshot {
    repo.snapshot(&SnapshotOptions::new(msg, Author::human("t"))).unwrap()
}

fn restore_to(repo: &mut Repo, target: ledger_core::ObjectId) -> anyhow::Result<ledger_core::restore::RestoreOutcome> {
    restore(repo, &RestoreOptions { target, paths: vec![], message: None, session: None })
}

fn names_in(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}

// ---------- PLAT-1: external store ----------

#[test]
fn synced_folder_gets_external_store_and_nothing_in_the_folder() {
    let t = tempfile::tempdir().unwrap();
    let (root, data) = (t.path().join("Mobile Documents/Novel"), t.path().join("data"));
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("ch1.md"), b"It was a dark night").unwrap();
    let opts = InitOptions { data_dir: Some(data.clone()), sync: icloud(&root), ..Default::default() };
    let (mut repo, report) = Repo::init_with(&root, &opts).unwrap();
    assert!(report.external);
    let store = repo.ledger_dir();
    assert!(store.starts_with(data.join("stores")), "{}", store.display());
    assert!(store.join(platform::SPOTLIGHT_NEVER_INDEX).is_file(), "PLAT-7 marker");
    assert!(store.join(STORE_BINDING_FILE).is_file() && store.join(STORE_MACHINE_FILE).is_file());
    let c1 = snap(&mut repo, "one").commit.unwrap();
    fs::write(root.join("ch1.md"), b"It was a bright day").unwrap();
    snap(&mut repo, "two");
    drop(repo);
    // Nothing Ledger-related was added to the synced folder.
    assert_eq!(names_in(&root), vec!["ch1.md"]);

    // Reopening from a subdirectory finds it through the registry.
    fs::create_dir_all(root.join("sub")).unwrap();
    let mut repo = Repo::open_with(&root.join("sub"), Some(&data)).unwrap();
    assert_eq!(repo.ledger_dir(), store);
    restore_to(&mut repo, c1).unwrap();
    assert_eq!(fs::read(root.join("ch1.md")).unwrap(), b"It was a dark night");
    // Restore staged its temp files in the external store, not the folder
    // (and removed `sub`, which the target snapshot doesn't have).
    assert_eq!(names_in(&root), vec!["ch1.md"]);
    drop(repo);
    // Without the registry the folder is not a repository at all.
    assert!(Repo::open_with(&root, Some(&t.path().join("other-data"))).is_err());
    // A second init is refused.
    assert!(Repo::init_with(&root, &opts).is_err());
}

/// The important case: two Macs protect the same iCloud folder. Simulated
/// by one folder and two per-machine data directories. Each machine gets
/// its own store and repository id; nothing in the shared folder ties them
/// together, so neither can open (or corrupt) the other's store.
#[test]
fn two_machines_sharing_one_synced_folder_never_share_a_store() {
    let t = tempfile::tempdir().unwrap();
    let root = t.path().join("CloudDocs/Shared");
    let (mac_a, mac_b) = (t.path().join("mac-a"), t.path().join("mac-b"));
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("plan.txt"), b"v1").unwrap();
    let init = |data: &Path| {
        let (mut r, _) =
            Repo::init_with(&root, &InitOptions { data_dir: Some(data.to_path_buf()), sync: icloud(&root), ..Default::default() }).unwrap();
        snap(&mut r, "initial");
        r.binding().unwrap().repo_id.clone()
    };
    let id_a = init(&mac_a);
    let id_b = init(&mac_b);
    assert_ne!(id_a, id_b);
    assert_eq!(names_in(&root), vec!["plan.txt"], "no pointer file to sync or fight over");

    // Mac B edits (as iCloud would deliver to A, the folder is the same).
    fs::write(root.join("plan.txt"), b"v2 from B").unwrap();
    let mut b = Repo::open_with(&root, Some(&mac_b)).unwrap();
    snap(&mut b, "B edit");
    let b_log = b.log(None, 10).unwrap().len();
    drop(b);
    // Mac A sees it as an ordinary change in its own history (L-2).
    let mut a = Repo::open_with(&root, Some(&mac_a)).unwrap();
    assert_eq!(a.binding().unwrap().repo_id, id_a);
    let s = snap(&mut a, "A sees B's edit");
    assert!(s.commit.is_some());
    // A restores; B's store is untouched by it.
    let first = a.log(None, 10).unwrap().last().unwrap().0;
    restore_to(&mut a, first).unwrap();
    drop(a);
    let b = Repo::open_with(&root, Some(&mac_b)).unwrap();
    assert_eq!(b.log(None, 10).unwrap().len(), b_log);

    // A store that reached the other machine anyway (e.g. copied through the
    // sync service) is refused there.
    let a_store = Registry::new(&mac_a).entries()[0].store.clone();
    assert!(Repo::attach(&root, &a_store, Some(&mac_b)).is_err());
}

#[test]
fn store_inside_a_synced_folder_is_refused_on_another_machine() {
    let t = tempfile::tempdir().unwrap();
    let root = t.path().join("Dropbox/proj");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("a"), b"a").unwrap();
    let (mac_a, mac_b) = (t.path().join("mac-a"), t.path().join("mac-b"));
    let opts = InitOptions { placement: StorePlacement::Inside, data_dir: Some(mac_a.clone()), sync: icloud(&root), encryption: None, join_keys: None };
    let (repo, report) = Repo::init_with(&root, &opts).unwrap();
    assert!(!report.external && !report.warnings.is_empty());
    assert_eq!(repo.ledger_dir(), root.join(".ledger"));
    drop(repo);
    Repo::open_with(&root, Some(&mac_a)).unwrap();
    let err = Repo::open_with(&root, Some(&mac_b)).err().unwrap();
    assert!(format!("{err:#}").contains("another computer"), "{err:#}");
}

#[test]
fn unsynced_folder_keeps_in_folder_store_and_old_repos_still_open() {
    let t = tempfile::tempdir().unwrap();
    let (root, data) = (t.path().join("code"), t.path().join("data"));
    fs::create_dir_all(&root).unwrap();
    let (repo, report) =
        Repo::init_with(&root, &InitOptions { data_dir: Some(data.clone()), sync: Some(None), ..Default::default() }).unwrap();
    assert!(!report.external && report.warnings.is_empty());
    assert_eq!(repo.ledger_dir(), root.join(".ledger"));
    assert!(!root.join(".ledger").join(STORE_MACHINE_FILE).exists(), "unsynced stores stay portable");
    drop(repo);
    // A repository made by Repo::init (the pre-PLAT-1 layout) opens normally,
    // with or without a registry, and gains the Spotlight marker.
    let old = t.path().join("old");
    fs::create_dir_all(&old).unwrap();
    drop(Repo::init(&old).unwrap());
    fs::remove_file(old.join(".ledger").join(platform::SPOTLIGHT_NEVER_INDEX)).unwrap();
    Repo::open_with(&old, Some(&data)).unwrap();
    Repo::open_with(&old, None).unwrap();
    assert!(old.join(".ledger").join(platform::SPOTLIGHT_NEVER_INDEX).exists());
}

#[test]
fn bad_external_store_locations_are_refused() {
    let t = tempfile::tempdir().unwrap();
    let (root, data) = (t.path().join("f"), t.path().join("data"));
    fs::create_dir_all(&root).unwrap();
    let ext = |d: PathBuf| InitOptions { placement: StorePlacement::External(Some(d)), data_dir: Some(data.clone()), sync: Some(None), encryption: None, join_keys: None };
    // Inside the folder (it would be snapshotted).
    assert!(Repo::init_with(&root, &ext(root.join("store"))).is_err());
    // Not empty.
    let full = t.path().join("full");
    fs::create_dir_all(&full).unwrap();
    fs::write(full.join("x"), b"").unwrap();
    assert!(Repo::init_with(&root, &ext(full)).is_err());
    assert!(fs::read_dir(&root).unwrap().next().is_none());
    // An explicit, empty location works.
    let (repo, _) = Repo::init_with(&root, &ext(t.path().join("mystore"))).unwrap();
    assert_eq!(repo.ledger_dir(), t.path().join("mystore").canonicalize().unwrap());
    drop(repo);
    // A folder with both an in-folder store and a registered one is ambiguous.
    drop(Repo::init(&root));
    assert!(fs::create_dir_all(root.join(".ledger")).is_ok());
    let err = Repo::open_with(&root, Some(&data)).err().unwrap();
    assert!(format!("{err:#}").contains("more than one"), "{err:#}");
}

#[test]
fn moved_folder_is_found_again_and_copied_folder_can_attach() {
    let t = tempfile::tempdir().unwrap();
    let (root, data) = (t.path().join("Mobile Documents/Old name"), t.path().join("data"));
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("f.txt"), b"1").unwrap();
    let (mut repo, _) =
        Repo::init_with(&root, &InitOptions { data_dir: Some(data.clone()), sync: icloud(&root), ..Default::default() }).unwrap();
    snap(&mut repo, "s");
    let id = repo.binding().unwrap().repo_id.clone();
    drop(repo);

    // Renamed (same volume): found by device + inode, registry updated.
    let moved = t.path().join("Mobile Documents/New name");
    fs::rename(&root, &moved).unwrap();
    let repo = Repo::open_with(&moved, Some(&data)).unwrap();
    assert_eq!(repo.binding().unwrap().repo_id, id);
    assert_eq!(Registry::new(&data).entries()[0].folder, moved.canonicalize().unwrap());
    let store = repo.ledger_dir();
    drop(repo);

    // Copied elsewhere (new inode): not found until attached explicitly.
    let copy = t.path().join("copy");
    fs::create_dir_all(&copy).unwrap();
    fs::write(copy.join("f.txt"), b"1").unwrap();
    fs::remove_dir_all(&moved).unwrap();
    assert!(Repo::open_with(&copy, Some(&data)).is_err());
    let mut repo = Repo::attach(&copy, &store, Some(&data)).unwrap();
    let before = repo.read_commit(&repo.head().unwrap().unwrap()).unwrap().tree_id();
    let after = snap(&mut repo, "after attach").tree;
    let changes = diff_trees(&repo, Some(before), Some(after)).unwrap();
    assert!(changes.iter().all(|c| c.kind == ledger_core::diff::ChangeKind::MtimeOnly), "same content: {changes:?}");
    drop(repo);
    assert_eq!(Repo::open_with(&copy, Some(&data)).unwrap().ledger_dir(), store);
}

// ---------- PLAT-2: cloud placeholders (simulated with an xattr) ----------

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use ledger_core::platform::PlaceholderRecord;
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    const MARK: &str = "user.test.dataless";

    fn set_xattr(p: &Path, name: &str, val: &[u8]) -> bool {
        let (cp, cn) = (CString::new(p.as_os_str().as_bytes()).unwrap(), CString::new(name).unwrap());
        unsafe { libc::setxattr(cp.as_ptr(), cn.as_ptr(), val.as_ptr().cast(), val.len(), 0) == 0 }
    }

    fn get_xattr(p: &Path, name: &str) -> Option<Vec<u8>> {
        let (cp, cn) = (CString::new(p.as_os_str().as_bytes()).unwrap(), CString::new(name).unwrap());
        let mut buf = vec![0u8; 256];
        let n = unsafe { libc::lgetxattr(cp.as_ptr(), cn.as_ptr(), buf.as_mut_ptr().cast(), buf.len()) };
        (n >= 0).then(|| buf[..n as usize].to_vec())
    }

    /// The simulated `SF_DATALESS`: an xattr read with lgetxattr, which never
    /// opens the file (just like reading `st_flags`).
    fn probe(p: &Path, _md: &fs::Metadata) -> bool {
        get_xattr(p, MARK).is_some()
    }

    fn evict(p: &Path) {
        // An evicted file keeps its size but its bytes are gone; reading it
        // here would return garbage, so a snapshot that read it would record
        // the garbage. Same length, so only reading can tell.
        let len = fs::metadata(p).map(|m| m.len()).unwrap_or(4);
        fs::write(p, vec![b'?'; len as usize]).unwrap();
        assert!(set_xattr(p, MARK, b"1"), "user xattrs unsupported here");
    }

    fn xattrs_supported(dir: &Path) -> bool {
        let p = dir.join(".xattr-probe");
        fs::write(&p, b"").unwrap();
        let ok = set_xattr(&p, "user.probe", b"1");
        fs::remove_file(&p).unwrap();
        ok
    }

    fn repo_with_probe(root: &Path) -> Repo {
        let mut r = Repo::init(root).unwrap();
        r.platform.placeholder_probe = probe;
        r
    }

    #[test]
    fn placeholders_are_never_read_and_never_recorded_as_deleted() {
        let t = tempfile::tempdir().unwrap();
        if !xattrs_supported(t.path()) {
            eprintln!("skipping: no user xattrs");
            return;
        }
        let root = t.path();
        fs::create_dir_all(root.join("docs")).unwrap();
        fs::write(root.join("docs/report.txt"), b"quarterly numbers").unwrap();
        fs::write(root.join("keep.txt"), b"keep").unwrap();
        let mut repo = repo_with_probe(root);
        let c1 = snap(&mut repo, "local").commit.unwrap();

        evict(&root.join("docs/report.txt"));
        fs::write(root.join("new-remote.txt"), b"????").unwrap();
        evict(&root.join("new-remote.txt"));
        let s = snap(&mut repo, "after eviction");
        assert!(s.skipped.is_empty());
        assert_eq!(
            s.placeholders,
            vec![
                (PathBuf::from("docs/report.txt"), PlaceholderRecord::PreviousVersion),
                (PathBuf::from("new-remote.txt"), PlaceholderRecord::NotRecorded),
            ]
        );
        // Nothing changed: the evicted file is its previous version (not
        // the '?' bytes, which only reading could have produced), it is not
        // deleted, and the never-downloaded file is simply not recorded.
        assert!(s.commit.is_none(), "eviction must not look like a change (PLAT-3)");
        let head = repo.head().unwrap().unwrap();
        assert_eq!(head, c1);
        let mut out = Vec::new();
        repo.write_file_content(&repo.lookup(&repo.read_commit(&head).unwrap().tree_id(), Path::new("docs/report.txt")).unwrap().unwrap().object_id().unwrap(), &mut out).unwrap();
        assert_eq!(out, b"quarterly numbers");
    }

    #[test]
    fn restore_refuses_to_touch_placeholders_unless_confirmed() {
        let t = tempfile::tempdir().unwrap();
        if !xattrs_supported(t.path()) {
            return;
        }
        let root = t.path();
        fs::create_dir_all(root.join("cloud")).unwrap();
        fs::write(root.join("a.txt"), b"a1").unwrap();
        fs::write(root.join("cloud/b.txt"), b"b1").unwrap();
        let mut repo = repo_with_probe(root);
        let c1 = snap(&mut repo, "1").commit.unwrap();
        fs::write(root.join("a.txt"), b"a2").unwrap();
        fs::write(root.join("cloud/b.txt"), b"b2").unwrap();
        snap(&mut repo, "2");
        evict(&root.join("a.txt"));
        // A file only the cloud has, inside a folder the target lacks.
        fs::create_dir_all(root.join("newdir")).unwrap();
        fs::write(root.join("newdir/remote.bin"), b"zz").unwrap();
        evict(&root.join("newdir/remote.bin"));

        let err = restore_to(&mut repo, c1).err().unwrap();
        let refusal = err.downcast_ref::<RestoreRefusal>().expect("a RestoreRefusal");
        let RestoreRefusal::Placeholders(p) = refusal else { panic!("{refusal}") };
        assert!(p.contains(&PathBuf::from("a.txt")), "{p:?}");
        // Nothing was written: b.txt (not a placeholder) is still b2.
        assert_eq!(fs::read(root.join("cloud/b.txt")).unwrap(), b"b2");
        assert!(root.join("newdir/remote.bin").exists());

        // Restoring only paths that don't involve placeholders works.
        restore(&mut repo, &RestoreOptions { target: c1, paths: vec!["cloud".into()], message: None, session: None }).unwrap();
        assert_eq!(fs::read(root.join("cloud/b.txt")).unwrap(), b"b1");

        // Explicit confirmation.
        repo.platform.allow_placeholder_overwrite = true;
        restore_to(&mut repo, c1).unwrap();
        assert_eq!(fs::read(root.join("a.txt")).unwrap(), b"a1");
    }

    #[test]
    fn deleting_a_folder_with_an_unrecorded_placeholder_is_refused() {
        let t = tempfile::tempdir().unwrap();
        if !xattrs_supported(t.path()) {
            return;
        }
        let root = t.path();
        fs::write(root.join("x.txt"), b"x").unwrap();
        let mut repo = repo_with_probe(root);
        let c1 = snap(&mut repo, "1").commit.unwrap();
        fs::create_dir_all(root.join("photos")).unwrap();
        fs::write(root.join("photos/local.jpg"), b"jpg").unwrap();
        snap(&mut repo, "2");
        fs::write(root.join("photos/from-iphone.heic"), b"heic").unwrap();
        evict(&root.join("photos/from-iphone.heic"));
        let err = restore_to(&mut repo, c1).err().unwrap();
        assert!(matches!(err.downcast_ref::<RestoreRefusal>(), Some(RestoreRefusal::Placeholders(_))), "{err:#}");
        assert!(root.join("photos/local.jpg").exists() && root.join("photos/from-iphone.heic").exists());
    }

    #[test]
    fn dataless_directories_are_not_entered() {
        let t = tempfile::tempdir().unwrap();
        if !xattrs_supported(t.path()) {
            return;
        }
        let root = t.path();
        fs::create_dir_all(root.join("album")).unwrap();
        fs::write(root.join("album/1.jpg"), b"one").unwrap();
        let mut repo = repo_with_probe(root);
        snap(&mut repo, "1");
        // The provider evicts the whole folder (simulated: its listing changes
        // and it carries the mark). A walk must not list it.
        fs::remove_file(root.join("album/1.jpg")).unwrap();
        assert!(set_xattr(&root.join("album"), MARK, b"1"));
        let s = snap(&mut repo, "2");
        assert!(s.commit.is_none(), "folder contents carried forward, not deleted");
        assert_eq!(s.placeholders, vec![(PathBuf::from("album"), PlaceholderRecord::PreviousVersion)]);
    }

    #[test]
    fn legacy_icloud_stubs_stand_for_the_evicted_file() {
        let t = tempfile::tempdir().unwrap();
        let root = t.path();
        fs::write(root.join("thesis.pages"), b"chapter one").unwrap();
        let mut repo = Repo::init(root).unwrap();
        repo.platform.legacy_icloud_stubs = true;
        snap(&mut repo, "1");
        fs::remove_file(root.join("thesis.pages")).unwrap();
        fs::write(root.join(".thesis.pages.icloud"), b"bplist00...").unwrap();
        let s = snap(&mut repo, "evicted (old iCloud)");
        assert!(s.commit.is_none(), "not a deletion, and the stub is not recorded");
        assert_eq!(s.placeholders, vec![(PathBuf::from("thesis.pages"), PlaceholderRecord::PreviousVersion)]);
    }

    // ---------- PLAT-9: extended attributes ----------

    #[test]
    fn restore_keeps_xattrs_on_files_it_does_not_rewrite() {
        let t = tempfile::tempdir().unwrap();
        if !xattrs_supported(t.path()) {
            return;
        }
        let root = t.path();
        for f in ["untouched.txt", "rewritten.txt", "chmod.txt", "touched.txt"] {
            fs::write(root.join(f), f.as_bytes()).unwrap();
        }
        let mut repo = Repo::init(root).unwrap();
        let c1 = snap(&mut repo, "1").commit.unwrap();
        for f in ["untouched.txt", "rewritten.txt", "chmod.txt", "touched.txt"] {
            assert!(set_xattr(&root.join(f), "user.finder.tag", b"Red"));
        }
        fs::write(root.join("rewritten.txt"), b"other content").unwrap();
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(root.join("chmod.txt"), fs::Permissions::from_mode(0o600)).unwrap();
        filetime::set_file_mtime(root.join("touched.txt"), filetime::FileTime::from_unix_time(1_000_000, 0)).unwrap();
        snap(&mut repo, "2");
        let out = restore_to(&mut repo, c1).unwrap();
        assert!(out.verified);
        for f in ["untouched.txt", "chmod.txt", "touched.txt"] {
            assert_eq!(get_xattr(&root.join(f), "user.finder.tag").as_deref(), Some(&b"Red"[..]), "{f}");
        }
        // Documented v1 limitation: a file whose content restore rewrites is
        // a new file and does not carry the old one's xattrs.
        assert_eq!(get_xattr(&root.join("rewritten.txt"), "user.finder.tag"), None);
        assert_eq!(fs::read(root.join("rewritten.txt")).unwrap(), b"rewritten.txt");
    }
}

// ---------- RES-10 / PLAT-8: name collisions ----------

/// Build a commit containing `names` (made on this case-sensitive Linux FS),
/// then empty the folder, as if restoring a Linux snapshot onto a Mac.
fn collision_repo(names: &[&str]) -> (tempfile::TempDir, Repo, ledger_core::ObjectId) {
    let t = tempfile::tempdir().unwrap();
    let root = t.path().to_path_buf();
    for n in names {
        fs::write(root.join(n), n.as_bytes()).unwrap();
    }
    fs::write(root.join("other.txt"), b"other").unwrap();
    let mut repo = Repo::init(&root).unwrap();
    let c = snap(&mut repo, "linux").commit.unwrap();
    for n in names {
        fs::remove_file(root.join(n)).unwrap();
    }
    fs::write(root.join("other.txt"), b"changed").unwrap();
    snap(&mut repo, "emptied");
    (t, repo, c)
}

#[test]
fn case_collisions_fail_before_any_write_on_a_case_insensitive_fs() {
    let (t, mut repo, c) = collision_repo(&["README", "readme", "Caf\u{e9}.txt", "Cafe\u{301}.txt"]);
    repo.platform.name_rules = Some(NameRules::MACOS);
    let err = restore_to(&mut repo, c).err().unwrap();
    let Some(RestoreRefusal::NameCollisions(list)) = err.downcast_ref::<RestoreRefusal>() else { panic!("{err:#}") };
    assert_eq!(list.len(), 2, "{list:?}");
    assert!(list.iter().any(|l| l.contains("README") && l.contains("readme")), "{list:?}");
    // Nothing was written, not even the unrelated file.
    assert_eq!(fs::read(t.path().join("other.txt")).unwrap(), b"changed");
    assert_eq!(names_in(t.path()), vec![".ledger", "other.txt"]);

    // Normalisation-only filesystem: only the é pair collides.
    repo.platform.name_rules = Some(NameRules { case_insensitive: false, normalization_insensitive: true });
    let err = restore_to(&mut repo, c).err().unwrap();
    let Some(RestoreRefusal::NameCollisions(list)) = err.downcast_ref::<RestoreRefusal>() else { panic!("{err:#}") };
    assert_eq!(list.len(), 1, "{list:?}");
}

#[test]
fn real_probe_on_linux_has_no_false_positives() {
    let (t, mut repo, c) = collision_repo(&["README", "readme", "Caf\u{e9}.txt", "Cafe\u{301}.txt"]);
    // No override: the destination filesystem is probed (ext4/tmpfs here).
    let out = restore_to(&mut repo, c).unwrap();
    assert!(out.verified);
    assert_eq!(names_in(t.path()).len(), 6);
    // The probe left nothing behind.
    assert!(fs::read_dir(repo.ledger_dir().join("tmp")).map(|d| d.count()).unwrap_or(0) == 0);
}

#[test]
fn case_only_rename_is_not_a_collision() {
    let t = tempfile::tempdir().unwrap();
    let root = t.path();
    fs::write(root.join("Notes.txt"), b"n").unwrap();
    let mut repo = Repo::init(root).unwrap();
    let c1 = snap(&mut repo, "1").commit.unwrap();
    fs::rename(root.join("Notes.txt"), root.join("notes.txt")).unwrap();
    snap(&mut repo, "2");
    repo.platform.name_rules = Some(NameRules::MACOS);
    restore_to(&mut repo, c1).unwrap();
    assert_eq!(names_in(root), vec![".ledger", "Notes.txt"]);
}

#[test]
fn partial_restore_colliding_with_an_existing_file_is_refused() {
    let t = tempfile::tempdir().unwrap();
    let root = t.path();
    fs::create_dir_all(root.join("d")).unwrap();
    fs::write(root.join("d/Report.md"), b"old").unwrap();
    let mut repo = Repo::init(root).unwrap();
    let c1 = snap(&mut repo, "1").commit.unwrap();
    fs::remove_file(root.join("d/Report.md")).unwrap();
    fs::write(root.join("d/report.md"), b"new").unwrap();
    snap(&mut repo, "2");
    repo.platform.name_rules = Some(NameRules::MACOS);
    // Restoring just d/Report.md would, on a Mac, overwrite d/report.md.
    let err = restore(&mut repo, &RestoreOptions { target: c1, paths: vec!["d/Report.md".into()], message: None, session: None })
        .err()
        .unwrap();
    assert!(matches!(err.downcast_ref::<RestoreRefusal>(), Some(RestoreRefusal::NameCollisions(_))), "{err:#}");
    assert_eq!(fs::read(root.join("d/report.md")).unwrap(), b"new");
}

// ---------- PLAT-5: conflict copies ----------

#[test]
fn conflict_copies_are_ordinary_files_with_an_informational_hint() {
    let t = tempfile::tempdir().unwrap();
    let root = t.path();
    fs::write(root.join("report.docx"), b"mine").unwrap();
    fs::write(root.join("Chapter 2.md"), b"a chapter, not a copy").unwrap();
    let mut repo = Repo::init(root).unwrap();
    let c1 = snap(&mut repo, "1");
    fs::write(root.join("report 2.docx"), b"theirs").unwrap();
    fs::write(root.join("budget (Ann's conflicted copy 2026-01-02).xlsx"), b"x").unwrap();
    fs::write(root.join("Chapter 3.md"), b"next chapter").unwrap();
    let c2 = snap(&mut repo, "2");
    let changes = diff_trees(&repo, Some(c1.tree), Some(c2.tree)).unwrap();
    // PLAT-5: reported as ordinary additions.
    assert_eq!(changes.len(), 3);
    let hints = platform::conflict_copy_hints(&repo, &c2.tree, &changes).unwrap();
    assert_eq!(hints.len(), 2, "{hints:?}");
    assert!(hints.iter().any(|h| h.starts_with("report 2.docx")));
    assert!(hints.iter().any(|h| h.starts_with("budget (Ann")));
    // Ledger did nothing to them.
    assert!(root.join("report 2.docx").exists());
}

/// Encryption and external stores together (added when the two features
/// merged): `ledger init --encrypt` in an iCloud folder puts an encrypted
/// store outside the folder, it reopens only with the passphrase, and
/// nothing readable lands in the folder or the store.
#[test]
fn encrypted_external_store_for_a_synced_folder() {
    use ledger_core::keys::{KdfParams, Unlock};
    use ledger_core::repo::EncryptOptions;
    let t = tempfile::tempdir().unwrap();
    let root = t.path().join("iCloud Drive/project");
    let data = t.path().join("data");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("secret-plan.txt"), b"launch the falcon programme on tuesday").unwrap();
    let opts = InitOptions {
        data_dir: Some(data.clone()),
        sync: icloud(&root),
        encryption: Some(EncryptOptions { passphrase: "pass phrase".into(), kdf: KdfParams::insecure_for_tests() }),
        ..Default::default()
    };
    let (mut repo, report) = Repo::init_with(&root, &opts).unwrap();
    assert!(report.external, "a synced folder gets an external store");
    assert!(report.recovery_key.is_some(), "an encrypted init returns a recovery key to show once");
    assert!(repo.is_encrypted());
    assert!(!root.join(".ledger").exists(), "nothing is added to the synced folder");
    let c = snap(&mut repo, "one").commit.unwrap();
    let store = repo.ledger_dir();
    drop(repo);

    // No plaintext name or content anywhere in the store.
    for e in walkdir::WalkDir::new(&store).into_iter().flatten().filter(|e| e.file_type().is_file()) {
        if e.file_name() == "meta.db" || e.file_name().to_string_lossy().starts_with("meta.db") {
            continue; // local metadata is plaintext by design (L-13)
        }
        let bytes = fs::read(e.path()).unwrap();
        for needle in [&b"falcon programme"[..], b"secret-plan"] {
            assert!(!bytes.windows(needle.len()).any(|w| w == needle), "{} leaks {:?}", e.path().display(), needle);
        }
    }

    assert!(Repo::open_in(&root, Some(&data), &Unlock::passphrase("wrong")).is_err());
    let repo = Repo::open_in(&root, Some(&data), &Unlock::passphrase("pass phrase")).unwrap();
    assert_eq!(repo.ledger_dir(), store);
    assert!(repo.read_commit(&c).is_ok());
    ledger_core::verify::verify(&repo).unwrap();
}
