//! Process-level safety: signals during `ledger run`, concurrent ledger
//! processes, crashes (SIGKILL) mid-snapshot, torn pack files, and running
//! without root privileges. These drive the real `ledger` binary.

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

fn ledger(dir: &Path) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ledger"));
    c.arg("-C").arg(dir);
    c
}

fn ok(dir: &Path, args: &[&str]) -> String {
    let out = ledger(dir).args(args).output().unwrap();
    assert!(out.status.success(), "ledger {args:?} failed:\n{}{}", text(&out.stdout), text(&out.stderr));
    text(&out.stdout)
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn wait_timeout(child: &mut Child, limit: Duration) -> Option<std::process::ExitStatus> {
    let t = Instant::now();
    while t.elapsed() < limit {
        if let Some(s) = child.try_wait().unwrap() {
            return Some(s);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    None
}

fn output_of(child: Child) -> Output {
    child.wait_with_output().unwrap()
}

fn wait_for(cond: impl Fn() -> bool, limit: Duration) {
    let t = Instant::now();
    while !cond() {
        assert!(t.elapsed() < limit, "timed out waiting for condition");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn kill(pid: i32, sig: i32) {
    // SAFETY: kill(2) has no memory-safety preconditions.
    assert_eq!(unsafe { libc::kill(pid, sig) }, 0);
}

fn session_status(dir: &Path, id: u32) -> String {
    ok(dir, &["sessions"])
        .lines()
        .find(|l| l.split_whitespace().next() == Some(&id.to_string()))
        .and_then(|l| l.split_whitespace().nth(1).map(str::to_owned))
        .unwrap_or_default()
}

/// path -> content, for files only (enough to check restores here).
fn files(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut m = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p == root.join(".ledger") {
                continue;
            }
            let md = fs::symlink_metadata(&p).unwrap();
            if md.is_dir() {
                stack.push(p);
            } else if md.is_file() {
                m.insert(p.strip_prefix(root).unwrap().to_path_buf(), fs::read(&p).unwrap());
            }
        }
    }
    m
}

fn noise(seed: u64, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    let mut h = blake3::Hasher::new();
    h.update(&seed.to_le_bytes());
    h.finalize_xof().fill(&mut v);
    v
}

fn init(dir: &Path) {
    ok(dir, &["init"]);
}

// ---------- signals during `ledger run` ----------

/// Ctrl-C at a terminal sends SIGINT to the whole foreground process group.
/// The command should get it and stop; ledger should survive, take the end
/// snapshot and leave the session in review.
#[test]
fn ctrl_c_during_run_still_ends_the_session() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.txt"), b"a").unwrap();
    init(dir.path());
    let mut child = ledger(dir.path())
        .args(["run", "--no-checkpoints", "--", "sh", "-c", "echo agent > made-by-agent.txt; exec sleep 30"])
        .process_group(0)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let pid = child.id() as i32;
    wait_for(|| dir.path().join("made-by-agent.txt").exists(), Duration::from_secs(20));
    std::thread::sleep(Duration::from_millis(200)); // let `exec sleep` happen
    kill(-pid, libc::SIGINT);
    let status = wait_timeout(&mut child, Duration::from_secs(20)).expect("ledger did not exit after Ctrl-C");
    let out = output_of(child);
    assert_eq!(status.code(), Some(130), "exit code should be 128+SIGINT:\n{}", text(&out.stderr));
    assert!(text(&out.stdout).contains("made-by-agent.txt"), "review output missing:\n{}", text(&out.stdout));
    assert_eq!(session_status(dir.path(), 1), "review");
    assert!(ok(dir.path(), &["review", "1"]).contains("A  made-by-agent.txt"));
}

/// `kill <ledger pid>` (SIGTERM to ledger only) is forwarded to the command.
#[test]
fn sigterm_to_ledger_is_forwarded_and_session_ends() {
    let dir = tempfile::tempdir().unwrap();
    init(dir.path());
    let mut child = ledger(dir.path())
        .args(["run", "--no-checkpoints", "--", "sleep", "30"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_for(|| session_status(dir.path(), 1) == "running", Duration::from_secs(20));
    std::thread::sleep(Duration::from_millis(300)); // the command has been spawned
    kill(child.id() as i32, libc::SIGTERM);
    let status = wait_timeout(&mut child, Duration::from_secs(20)).expect("ledger did not exit after SIGTERM");
    assert_eq!(status.code(), Some(128 + libc::SIGTERM), "{}", text(&output_of(child).stderr));
    assert_eq!(session_status(dir.path(), 1), "review");
}

#[test]
fn run_with_missing_command_does_not_leave_session_running() {
    let dir = tempfile::tempdir().unwrap();
    init(dir.path());
    let out = ledger(dir.path()).args(["run", "--", "definitely-not-a-command-xyz"]).output().unwrap();
    assert!(!out.status.success());
    assert_eq!(session_status(dir.path(), 1), "review");
}

// ---------- concurrency ----------

/// While `ledger run` executes a long command, other ledger commands work
/// (the run loop releases the repository lock while the command runs).
#[test]
fn status_works_while_run_executes() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.txt"), b"a").unwrap();
    init(dir.path());
    let mut run = ledger(dir.path())
        .args(["run", "--", "sh", "-c", "echo changed > a.txt; exec sleep 5"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    wait_for(|| fs::read(dir.path().join("a.txt")).unwrap() == b"changed\n", Duration::from_secs(20));
    let t = Instant::now();
    let status = ok(dir.path(), &["status"]);
    assert!(status.contains("M  a.txt"), "{status}");
    assert_eq!(session_status(dir.path(), 1), "running");
    assert!(t.elapsed() < Duration::from_secs(4), "status waited for the run to finish");
    assert!(wait_timeout(&mut run, Duration::from_secs(30)).unwrap().success());
    assert_eq!(session_status(dir.path(), 1), "review");
}

/// A second ledger process waits for the lock instead of failing, and both
/// finish successfully.
#[test]
fn second_process_waits_for_the_lock() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.txt"), b"a").unwrap();
    init(dir.path());
    // Hold the repository lock from this process.
    let lock = fs::OpenOptions::new().write(true).open(dir.path().join(".ledger/lock")).unwrap();
    lock.lock().unwrap();
    fs::write(dir.path().join("a.txt"), b"b").unwrap();
    let mut waiting = ledger(dir.path())
        .args(["snapshot", "-m", "waited"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    std::thread::sleep(Duration::from_millis(700));
    assert!(waiting.try_wait().unwrap().is_none(), "snapshot did not wait for the lock");
    lock.unlock().unwrap();
    let status = wait_timeout(&mut waiting, Duration::from_secs(30)).unwrap();
    let out = output_of(waiting);
    assert!(status.success(), "{}", text(&out.stderr));
    assert!(text(&out.stderr).contains("waiting for another ledger process"));

    // Two real processes racing: both succeed, history stays consistent.
    for i in 0..20 {
        fs::write(dir.path().join(format!("f{i}")), noise(i, 200_000)).unwrap();
    }
    let a = ledger(dir.path()).args(["snapshot", "-m", "a"]).output();
    let b = ledger(dir.path()).args(["snapshot", "-m", "b"]).spawn().unwrap().wait().unwrap();
    assert!(a.unwrap().status.success() && b.success());
    let (p1, p2) = (ledger(dir.path()).args(["snapshot"]).spawn().unwrap(), ledger(dir.path()).args(["verify"]).spawn().unwrap());
    assert!(output_of(p1).status.success() && output_of(p2).status.success());
    ok(dir.path(), &["verify"]);
}

// ---------- crashes ----------

/// SIGKILL `ledger snapshot` at random points. Afterwards the repository
/// verifies, status and snapshot work, and every completed snapshot restores
/// byte for byte.
#[test]
fn sigkill_during_snapshot_leaves_repository_consistent() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    for i in 0..40 {
        fs::write(root.join(format!("small{i}.txt")), format!("small file {i}\n").repeat(200)).unwrap();
    }
    init(root);
    let mut history: Vec<(String, BTreeMap<PathBuf, Vec<u8>>)> = Vec::new();
    let mut seed = 7u64;
    let mut killed = 0;
    for round in 0..8u64 {
        // A fresh batch of data so every snapshot has real work to do.
        for i in 0..6 {
            fs::write(root.join(format!("big{round}_{i}.bin")), noise(round * 100 + i, 3_000_000)).unwrap();
        }
        fs::write(root.join(format!("small{round}.txt")), format!("edited in round {round}")).unwrap();
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let delay = Duration::from_millis(20 + (seed >> 33) % 600);
        let mut child = ledger(root).args(["snapshot", "-m", "may die"]).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        std::thread::sleep(delay);
        if child.try_wait().unwrap().is_none() {
            kill(child.id() as i32, libc::SIGKILL);
            killed += 1;
        }
        child.wait().unwrap();

        ok(root, &["verify"]);
        ok(root, &["status"]);
        // Recovery: the next snapshot completes and is restorable later.
        ok(root, &["snapshot", "-m", "after crash"]);
        let head = ok(root, &["log", "-n", "1"]).split_whitespace().next().unwrap().to_owned();
        history.push((head, files(root)));
    }
    assert!(killed > 0, "no snapshot was interrupted; increase the data size");
    for (commit, state) in history.iter().rev().take(3) {
        ok(root, &["restore", commit]);
        assert_eq!(&files(root), state, "restore of {commit} after crashes");
    }
    ok(root, &["verify"]);
}

fn newest_pack(root: &Path) -> PathBuf {
    let mut packs: Vec<(std::time::SystemTime, PathBuf)> = fs::read_dir(root.join(".ledger/objects/packs"))
        .unwrap()
        .map(|e| {
            let p = e.unwrap().path();
            (fs::metadata(&p).unwrap().modified().unwrap(), p)
        })
        .collect();
    packs.sort();
    packs.pop().unwrap().1
}

/// A torn write (power loss before fsync) leaves an unreferenced, truncated
/// pack: verify reports it but confirms every snapshot is intact, and
/// everything keeps working.
#[test]
fn torn_unreferenced_pack_is_reported_but_harmless() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("a.txt"), b"one").unwrap();
    init(root);
    let state = files(root);
    let pack = newest_pack(root);
    let bytes = fs::read(&pack).unwrap();
    fs::write(root.join(".ledger/objects/packs").join(format!("{:064x}.pack", 1)), &bytes[..bytes.len() / 2]).unwrap();
    let out = ledger(root).arg("verify").output().unwrap();
    let msg = text(&out.stderr);
    assert!(!out.status.success());
    assert!(msg.contains("damaged pack") && msg.contains("intact"), "{msg}");
    ok(root, &["status"]);
    fs::write(root.join("a.txt"), b"two").unwrap();
    ok(root, &["snapshot"]);
    ok(root, &["restore", "HEAD~1"]);
    assert_eq!(files(root), state);
}

/// The newest pack, holding the latest snapshot, is truncated. The damage is
/// reported, older snapshots stay readable and restorable by id, and new
/// snapshots still work (re-storing the lost content).
#[test]
fn truncated_newest_pack_degrades_gracefully() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("a.txt"), b"version one").unwrap();
    fs::write(root.join("keep.txt"), b"unchanged").unwrap();
    init(root);
    let old_state = files(root);
    let old = ok(root, &["log", "-n", "1"]).split_whitespace().next().unwrap().to_owned();
    let old_full = ok(root, &["show", &old]).lines().next().unwrap().split_whitespace().nth(1).unwrap().to_owned();
    std::thread::sleep(Duration::from_millis(1100)); // distinct pack mtimes
    fs::write(root.join("a.txt"), b"version two").unwrap();
    fs::write(root.join("new.txt"), b"new").unwrap();
    ok(root, &["snapshot", "-m", "two"]);
    let pack = newest_pack(root);
    let len = fs::metadata(&pack).unwrap().len();
    fs::OpenOptions::new().write(true).open(&pack).unwrap().set_len(len / 2).unwrap();

    let out = ledger(root).arg("verify").output().unwrap();
    assert!(!out.status.success());
    assert!(text(&out.stderr).contains("damaged pack"), "{}", text(&out.stderr));
    assert_eq!(ok(root, &["cat", &old_full, "a.txt"]), "version one");
    // New snapshots still work and re-store what the damaged pack held.
    fs::write(root.join("a.txt"), b"version three").unwrap();
    ok(root, &["snapshot", "-m", "three"]);
    let three = files(root);
    ok(root, &["restore", &old_full]);
    assert_eq!(files(root), old_state);
    ok(root, &["restore", "HEAD~1"]); // the restore commit's parent is "three"
    assert_eq!(files(root), three);
}

// ---------- unprivileged ----------

/// Run ledger as `nobody` (tests run as root, which ignores permissions).
fn as_nobody(dir: &Path, args: &[&str]) -> Option<Output> {
    let out = Command::new("setpriv")
        .args(["--reuid=65534", "--regid=65534", "--clear-groups", "--"])
        .arg(env!("CARGO_BIN_EXE_ledger"))
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()?;
    Some(out)
}

fn chown_nobody(p: &Path) {
    let c = std::ffi::CString::new(p.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: c is a valid NUL-terminated path.
    assert_eq!(unsafe { libc::lchown(c.as_ptr(), 65534, 65534) }, 0);
}

/// Unreadable files and directories (including a directory that can be
/// listed but not entered) are kept at their previous version, never
/// recorded as deleted, and a restore refuses rather than guessing.
#[test]
fn permission_denied_paths_are_kept_not_deleted() {
    // SAFETY: getuid has no preconditions.
    if unsafe { libc::getuid() } != 0 {
        eprintln!("skipping: needs root to set up a nobody-owned folder");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    fs::set_permissions(tmp.path(), fs::Permissions::from_mode(0o755)).unwrap();
    let root = tmp.path().join("folder");
    for d in ["locked", "listable"] {
        fs::create_dir_all(root.join(d)).unwrap();
        fs::write(root.join(d).join("secret.txt"), format!("in {d}")).unwrap();
    }
    fs::write(root.join("unreadable.txt"), b"private").unwrap();
    fs::write(root.join("open.txt"), b"open").unwrap();
    for e in walk(&root) {
        chown_nobody(&e);
    }
    let Some(out) = as_nobody(&root, &["init"]) else {
        eprintln!("skipping: setpriv not available");
        return;
    };
    assert!(out.status.success(), "{}", text(&out.stderr));
    for e in walk(&root.join(".ledger")) {
        chown_nobody(&e);
    }

    fs::set_permissions(root.join("locked"), fs::Permissions::from_mode(0o000)).unwrap();
    fs::set_permissions(root.join("listable"), fs::Permissions::from_mode(0o444)).unwrap(); // r, no x
    fs::set_permissions(root.join("unreadable.txt"), fs::Permissions::from_mode(0o000)).unwrap();
    fs::write(root.join("open.txt"), b"changed").unwrap();

    let snap = as_nobody(&root, &["snapshot", "-m", "with denied paths"]).unwrap();
    assert!(snap.status.success(), "{}", text(&snap.stderr));
    let shown = as_nobody(&root, &["show", "HEAD"]).unwrap();
    let shown = text(&shown.stdout);
    assert!(shown.contains("M  open.txt"), "{shown}");
    assert!(!shown.contains("D  "), "denied paths were recorded as deleted:\n{shown}");
    let restore = as_nobody(&root, &["restore", "HEAD~1"]).unwrap();
    assert!(!restore.status.success(), "restore should refuse while paths are unreadable");
    assert!(text(&restore.stderr).contains("could not be read"), "{}", text(&restore.stderr));

    for d in ["locked", "listable"] {
        fs::set_permissions(root.join(d), fs::Permissions::from_mode(0o755)).unwrap();
    }
}

fn walk(p: &Path) -> Vec<PathBuf> {
    let mut out = vec![p.to_path_buf()];
    if fs::symlink_metadata(p).unwrap().is_dir() {
        for e in fs::read_dir(p).unwrap() {
            out.extend(walk(&e.unwrap().path()));
        }
    }
    out
}
