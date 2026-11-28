//! Filesystem edge cases: awkward names, deep and huge trees, hard links,
//! sparse files, special files, symlink loops, nested repositories, and
//! files changing while a snapshot reads them.

mod common;

use common::{assert_same, capture, path_of};
use ledger_core::objects::{Author, EntryKind};
use ledger_core::repo::{Repo, SnapshotOptions};
use ledger_core::restore::{restore, RestoreOptions, RestoreOutcome};
use ledger_core::{session, verify, ObjectId, Snapshot};
use std::ffi::OsStr;
use std::fs;
use std::io::Write;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

fn snap(repo: &mut Repo, msg: &str) -> Snapshot {
    repo.snapshot(&SnapshotOptions::new(msg, Author::human("test"))).unwrap()
}

fn restore_to(repo: &mut Repo, target: ObjectId, paths: &[&str]) -> RestoreOutcome {
    restore(
        repo,
        &RestoreOptions { target, paths: paths.iter().map(PathBuf::from).collect(), message: None, session: None },
    )
    .unwrap()
}

fn mkfifo(p: &Path) -> bool {
    std::process::Command::new("mkfifo").arg(p).status().is_ok_and(|s| s.success())
}

/// Snapshot, wipe the folder, restore: the folder must come back exactly.
fn roundtrip(root: &Path) {
    let mut repo = Repo::init(root).unwrap();
    let s = snap(&mut repo, "before");
    assert!(s.skipped.is_empty(), "{:?}", s.skipped);
    let c1 = s.commit.unwrap();
    let before = capture(root);
    for e in fs::read_dir(root).unwrap() {
        let p = e.unwrap().path();
        if p.file_name() == Some(OsStr::new(".ledger")) {
            continue;
        }
        if fs::symlink_metadata(&p).unwrap().is_dir() {
            fs::remove_dir_all(&p).unwrap();
        } else {
            fs::remove_file(&p).unwrap();
        }
    }
    snap(&mut repo, "wiped");
    assert!(restore_to(&mut repo, c1, &[]).verified);
    assert_same(&before, &capture(root), "after restore");
}

#[test]
fn awkward_names_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let odd = vec![0xff, 0xfe, 0x80, b'z']; // not UTF-8
    let names: Vec<Vec<u8>> = vec![
        b"with space".to_vec(),
        b"new\nline".to_vec(),
        b"tab\tand\rcr".to_vec(),
        "ünïcødé 日本語 🦀".as_bytes().to_vec(),
        odd.clone(),
        vec![b'n'; 255],
        b"-rf".to_vec(),
        b"*?[".to_vec(),
        b"...".to_vec(),
    ];
    for (i, n) in names.iter().enumerate() {
        let d = root.join(OsStr::from_bytes(n));
        fs::create_dir(&d).unwrap();
        fs::write(d.join(OsStr::from_bytes(n)), format!("file {i}")).unwrap();
    }
    roundtrip(root);

    // Partial restore by a non-UTF-8 path works too.
    let mut repo = Repo::open(root).unwrap();
    let c = repo.head().unwrap().unwrap();
    let odd = path_of(&odd);
    fs::remove_dir_all(root.join(&odd)).unwrap();
    snap(&mut repo, "odd gone");
    let out = restore(&mut repo, &RestoreOptions { target: c, paths: vec![odd.clone()], message: None, session: None })
        .unwrap();
    assert!(out.verified && root.join(&odd).join(&odd).is_file());
}

#[test]
fn deep_nesting_500_levels() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut p = root.to_path_buf();
    for i in 0..500 {
        p.push("d");
        if i % 100 == 0 {
            fs::create_dir_all(&p).unwrap();
            fs::write(p.join(format!("f{i}")), b"x").unwrap();
        }
    }
    fs::create_dir_all(&p).unwrap();
    fs::write(p.join("bottom"), b"deepest").unwrap();
    roundtrip(root);
}

/// One directory with 200k entries (v1 trees are a single node).
#[test]
#[ignore = "slow: 200k files"]
fn huge_directory_200k_entries() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("big")).unwrap();
    for i in 0..200_000 {
        fs::write(root.join(format!("big/f{i:06}")), i.to_string()).unwrap();
    }
    let mut repo = Repo::init(root).unwrap();
    let t = Instant::now();
    let c1 = snap(&mut repo, "one").commit.unwrap();
    eprintln!("first snapshot of 200k entries: {:?}", t.elapsed());
    // Wait out the racy window so the scan cache can be trusted.
    std::thread::sleep(Duration::from_millis(2100));
    snap(&mut repo, "cache warm");
    let t = Instant::now();
    assert!(snap(&mut repo, "two").commit.is_none());
    eprintln!("unchanged re-snapshot: {:?}", t.elapsed());
    fs::remove_file(root.join("big/f123456")).unwrap();
    snap(&mut repo, "three");
    assert!(restore_to(&mut repo, c1, &["big/f123456"]).verified);
    assert_eq!(fs::read(root.join("big/f123456")).unwrap(), b"123456");
    verify::verify(&repo).unwrap();
}

/// Hard links are not tracked: each name is stored as an independent file,
/// and restore writes each one as a new file, so a restored pair no longer
/// shares an inode. Content is never lost, and restoring one name never
/// writes through to another.
#[test]
fn hardlinks_are_restored_as_independent_files() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("a"), b"original").unwrap();
    fs::hard_link(root.join("a"), root.join("b")).unwrap();
    let mut repo = Repo::init(root).unwrap();
    let c1 = snap(&mut repo, "one").commit.unwrap();
    let before = capture(root);
    // An in-place edit through one name changes both.
    fs::OpenOptions::new().write(true).open(root.join("a")).unwrap().write_all(b"CLOBBER!").unwrap();
    assert_eq!(fs::read(root.join("b")).unwrap(), b"CLOBBER!");
    snap(&mut repo, "two");
    assert!(restore_to(&mut repo, c1, &[]).verified);
    assert_same(&before, &capture(root), "after restore");
    assert_eq!(fs::metadata(root.join("a")).unwrap().nlink(), 1);

    // `a` is now a hard link to `c`; restoring `a` must not change `c`.
    fs::write(root.join("c"), b"other").unwrap();
    fs::remove_file(root.join("a")).unwrap();
    fs::hard_link(root.join("c"), root.join("a")).unwrap();
    snap(&mut repo, "three");
    assert!(restore_to(&mut repo, c1, &["a"]).verified);
    assert_eq!(fs::read(root.join("a")).unwrap(), b"original");
    assert_eq!(fs::read(root.join("c")).unwrap(), b"other");
}

/// Sparse files are stored by content; holes restore as written zeros.
#[test]
fn sparse_file_content_roundtrips() {
    use std::os::unix::fs::FileExt;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let f = fs::File::create(root.join("sparse.img")).unwrap();
    f.set_len(8 << 20).unwrap();
    f.write_at(b"middle", 3 << 20).unwrap();
    f.write_at(b"end", (8 << 20) - 3).unwrap();
    drop(f);
    roundtrip(root);
}

/// A log being appended to while snapshots run: every snapshot succeeds and
/// records a version that really existed (a prefix of the final file).
#[test]
fn file_appended_during_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    fs::write(root.join("log.txt"), b"start\n").unwrap();
    let mut repo = Repo::init(&root).unwrap();
    snap(&mut repo, "one");
    let stop = Arc::new(AtomicBool::new(false));
    let writer = {
        let (stop, path) = (stop.clone(), root.join("log.txt"));
        std::thread::spawn(move || {
            let mut f = fs::OpenOptions::new().append(true).open(path).unwrap();
            let mut i = 0u64;
            while !stop.load(Ordering::Relaxed) {
                writeln!(f, "line {i} {}", "x".repeat((i % 997) as usize)).unwrap();
                i += 1;
                // Throttled (~10 MB/s): an unthrottled writer fills the disk.
                if i.is_multiple_of(64) {
                    std::thread::sleep(Duration::from_millis(3));
                }
            }
        })
    };
    let mut recorded = Vec::new();
    let t = Instant::now();
    while t.elapsed() < Duration::from_millis(1500) {
        let s = snap(&mut repo, "during");
        let e = repo.lookup(&s.tree, Path::new("log.txt")).unwrap().unwrap();
        let mut content = Vec::new();
        repo.write_file_content(&e.object_id().unwrap(), &mut content).unwrap();
        assert_eq!(content.len() as u64, e.size, "entry size must match recorded content");
        recorded.push(content);
    }
    stop.store(true, Ordering::Relaxed);
    writer.join().unwrap();
    let fin = fs::read(root.join("log.txt")).unwrap();
    for r in &recorded {
        assert!(fin.starts_with(r), "recorded a version of log.txt that never existed");
    }
    verify::verify(&repo).unwrap();
}

/// Files appearing, vanishing and changing type while snapshots run. A
/// snapshot must finish (not block opening a FIFO, not read forever from a
/// symlink to /dev/zero), never fail, and never record content from outside
/// the folder.
#[test]
fn churn_during_snapshot_never_hangs_or_escapes() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    for i in 0..50 {
        fs::write(root.join(format!("f{i}")), format!("file {i}")).unwrap();
    }
    fs::write(root.join("swap"), b"regular").unwrap();
    drop(Repo::init(&root).unwrap());
    let stop = Arc::new(AtomicBool::new(false));
    let churner = {
        let (stop, root) = (stop.clone(), root.clone());
        std::thread::spawn(move || {
            let mut i = 0usize;
            while !stop.load(Ordering::Relaxed) {
                let f = root.join(format!("f{}", i % 50));
                let _ = fs::remove_file(&f);
                let _ = fs::write(&f, format!("file {i}"));
                let tmp = root.join("swap.tmp");
                let _ = fs::remove_file(&tmp);
                match i % 3 {
                    0 => {
                        mkfifo(&tmp);
                    }
                    1 => {
                        let _ = std::os::unix::fs::symlink("/dev/zero", &tmp);
                    }
                    _ => {
                        let _ = fs::write(&tmp, b"regular");
                    }
                }
                let _ = fs::rename(&tmp, root.join("swap"));
                i += 1;
            }
        })
    };
    let (tx, rx) = mpsc::channel();
    let snapper = {
        let root = root.clone();
        std::thread::spawn(move || {
            let mut repo = Repo::open(&root).unwrap();
            let t = Instant::now();
            while t.elapsed() < Duration::from_millis(1500) {
                let s = repo.snapshot(&SnapshotOptions::new("churn", Author::human("t")));
                tx.send(s.map(|s| s.tree).map_err(|e| format!("{e:#}"))).unwrap();
            }
        })
    };
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut trees = Vec::new();
    loop {
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(r) => trees.push(r.unwrap_or_else(|e| panic!("snapshot failed during churn: {e}"))),
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                stop.store(true, Ordering::Relaxed);
                panic!("snapshot hung during churn (after {} snapshots)", trees.len());
            }
        }
    }
    stop.store(true, Ordering::Relaxed);
    churner.join().unwrap();
    snapper.join().unwrap();
    let repo = Repo::open(&root).unwrap();
    for t in &trees {
        if let Some(e) = repo.lookup(t, Path::new("swap")).unwrap() {
            if e.kind == EntryKind::File {
                assert!(e.size <= 7, "swap recorded with {} bytes: read through a symlink", e.size);
            }
        }
    }
    verify::verify(&repo).unwrap();
}

#[test]
fn symlink_loops_inside_the_folder() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("d")).unwrap();
    std::os::unix::fs::symlink("b", root.join("a")).unwrap();
    std::os::unix::fs::symlink("a", root.join("b")).unwrap();
    std::os::unix::fs::symlink("self", root.join("self")).unwrap();
    std::os::unix::fs::symlink("..", root.join("d/up")).unwrap();
    std::os::unix::fs::symlink(root, root.join("d/root")).unwrap();
    fs::write(root.join("d/file"), b"f").unwrap();
    roundtrip(root);
}

/// A `.ledger` below the top level is ordinary data: a nested repository is
/// protected like everything else, so an agent deleting the subfolder can be
/// undone without losing the nested repository's history. Only the top-level
/// `.ledger` (this repository's own store) is excluded.
#[test]
fn nested_repository_is_protected_like_other_data() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("sub")).unwrap();
    fs::write(root.join("sub/notes.md"), b"nested notes").unwrap();
    {
        let mut nested = Repo::init(&root.join("sub")).unwrap();
        snap(&mut nested, "nested one");
        fs::write(root.join("sub/notes.md"), b"nested notes v2").unwrap();
        snap(&mut nested, "nested two");
    }
    let mut repo = Repo::init(root).unwrap();
    snap(&mut repo, "outer");
    let started = session::start(&mut repo, "agent", "rm -rf sub").unwrap();
    fs::remove_dir_all(root.join("sub")).unwrap();
    session::finish(&mut repo, started.id, "agent").unwrap();
    assert!(session::undo(&mut repo, started.id, vec![], false).unwrap().verified);
    drop(repo);

    let nested = Repo::open(&root.join("sub")).unwrap();
    assert_eq!(nested.root(), root.join("sub").canonicalize().unwrap());
    assert_eq!(nested.log(None, 10).unwrap().len(), 2);
    verify::verify(&nested).unwrap();
}

/// FIFOs and sockets are not recorded. Their presence must not block a
/// snapshot (opening a FIFO would hang) or a restore, and restore leaves them
/// alone.
#[test]
fn fifos_and_sockets_are_ignored_not_fatal() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("a.txt"), b"a").unwrap();
    assert!(mkfifo(&root.join("pipe")));
    let _sock = std::os::unix::net::UnixListener::bind(root.join("sock")).unwrap();
    let mut repo = Repo::init(root).unwrap();
    let s = snap(&mut repo, "one");
    let c1 = s.commit.unwrap();
    let names: Vec<String> = repo.read_tree(&s.tree).unwrap().entries.iter().map(|e| e.name_lossy()).collect();
    assert_eq!(names, ["a.txt"]);
    fs::write(root.join("a.txt"), b"changed").unwrap();
    snap(&mut repo, "two");
    assert!(restore_to(&mut repo, c1, &[]).verified);
    assert_eq!(fs::read(root.join("a.txt")).unwrap(), b"a");
    assert!(fs::symlink_metadata(root.join("pipe")).unwrap().file_type().is_fifo());
    assert!(fs::symlink_metadata(root.join("sock")).unwrap().file_type().is_socket());
}

/// mtimes beyond the i64-nanosecond range (after 2262, before 1677) cannot
/// be represented in v1 trees. Snapshot must not overflow; content restores,
/// and the mtime is clamped to the representable range, not wrapped.
#[test]
fn out_of_range_mtime_is_clamped_not_wrapped() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("future"), b"from the future").unwrap();
    fs::write(root.join("past"), b"from the past").unwrap();
    let year3000 = 32_503_680_000;
    filetime::set_file_mtime(root.join("future"), filetime::FileTime::from_unix_time(year3000, 0)).unwrap();
    filetime::set_file_mtime(root.join("past"), filetime::FileTime::from_unix_time(-year3000, 0)).unwrap();
    let mut repo = Repo::init(root).unwrap();
    let c1 = snap(&mut repo, "one").commit.unwrap();
    fs::write(root.join("future"), b"x").unwrap();
    fs::write(root.join("past"), b"y").unwrap();
    snap(&mut repo, "two");
    restore_to(&mut repo, c1, &[]);
    assert_eq!(fs::read(root.join("future")).unwrap(), b"from the future");
    assert_eq!(fs::read(root.join("past")).unwrap(), b"from the past");
    // ext4 itself clamps the far past (to 1901) but stores dates up to 2446,
    // so the future file is the one that exceeds the i64-ns range.
    let limit = i64::MAX / 1_000_000_000;
    assert!(fs::metadata(root.join("future")).unwrap().mtime() >= limit - 1);
}
