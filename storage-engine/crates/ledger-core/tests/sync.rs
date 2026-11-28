//! Push / fetch between repositories through remotes (REQUIREMENTS.md §13).
//!
//! Every scenario runs against a `file://` remote, and also against an
//! S3-compatible server when `LEDGER_TEST_S3_BUCKET` is set (with
//! `AWS_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`), e.g. a
//! local `moto_server`; see `testing/s3-local.sh`.

mod common;

use anyhow::Result;
use common::{capture, Rng};
use ledger_core::gc::{gc, GcOptions};
use ledger_core::objects::Author;
use ledger_core::remote::{self, Remote, RemoteUrl};
use ledger_core::repo::{Repo, SnapshotOptions};
use ledger_core::restore::{restore, RestoreOptions};
use ledger_core::store::{parse_object_key, parse_pack_index, Backend, Listed};
use ledger_core::sync::{self, Diverged, SyncOptions, TransferFailed};
use ledger_core::transfer::RetryPolicy;
use ledger_core::{verify, ObjectId};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

// ----- fixtures -----

fn opts() -> SyncOptions {
    SyncOptions {
        jobs: 8,
        retry: RetryPolicy { attempts: 3, base: Duration::from_millis(5), max: Duration::from_millis(20) },
        ..Default::default()
    }
}

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// The remotes to test against: always a fresh `file://` directory, plus a
/// fresh S3 prefix when a test server is configured.
fn remotes(tmp: &Path) -> Vec<String> {
    let mut v = vec![format!("file://{}", tmp.join("bucket").display())];
    if let Ok(bucket) = std::env::var("LEDGER_TEST_S3_BUCKET") {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let unique = blake3::hash(format!("{}-{n}-{:?}", std::process::id(), std::time::SystemTime::now()).as_bytes()).to_hex();
        v.push(format!("s3://{bucket}/t-{}", &unique[..16]));
    }
    v
}

/// bf16-like weights (compressible, so byte grouping and deltas pay off).
fn weights(n: usize, seed: u64, nudge: Option<u64>) -> Vec<u8> {
    let mut r = Rng::new(seed);
    let mut n2 = nudge.map(Rng::new);
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        let mut x = 0x3c00u16 ^ (r.next_u64() as u16 & 0x03ff);
        if let Some(r2) = n2.as_mut() {
            if r2.chance(30) {
                x ^= 1;
            }
        }
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn safetensors(data: &[u8], note: &str) -> Vec<u8> {
    let mut header = format!(r#"{{"w":{{"dtype":"BF16","shape":[{}],"data_offsets":[0,{}]}},"__metadata__":{{"note":"{note}"}}}}"#, data.len() / 2, data.len());
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

/// Mixed content: many small text files (packed), random video (loose,
/// multi-frame, with outboards), and a checkpoint (tensor profile).
fn populate(root: &Path, seed: u64) {
    let mut r = Rng::new(seed);
    for d in 0..6 {
        let dir = root.join(format!("src/mod{d}"));
        fs::create_dir_all(&dir).unwrap();
        for f in 0..40 {
            let words: String = (0..200).map(|i| format!("w{} ", (r.next_u64() % 50) + i % 7)).collect();
            fs::write(dir.join(format!("f{f}.txt")), format!("file {d}/{f} seed {seed}\n{words}")).unwrap();
        }
    }
    fs::create_dir_all(root.join("media")).unwrap();
    for i in 0..3 {
        fs::write(root.join(format!("media/clip{i}.mp4")), r.bytes(3 * 1024 * 1024 + 12345 * i)).unwrap();
    }
    fs::write(root.join("model.safetensors"), safetensors(&weights(3 * 1024 * 1024, seed, None), "base")).unwrap();
    std::os::unix::fs::symlink("src/mod0/f0.txt", root.join("link")).unwrap();
}

fn snap(repo: &mut Repo, msg: &str) -> ObjectId {
    let s = repo.snapshot(&SnapshotOptions::new(msg, Author::human("test"))).unwrap();
    assert!(s.skipped.is_empty());
    s.commit.unwrap_or_else(|| repo.head().unwrap().unwrap())
}

fn init(dir: &Path) -> Repo {
    fs::create_dir_all(dir).unwrap();
    Repo::init(dir).unwrap()
}

fn connect(repo: &mut Repo, url: &str) -> Remote {
    sync::add_remote(repo, "origin", url, false).unwrap();
    sync::open_remote(repo, "origin").unwrap()
}

fn restore_to(repo: &mut Repo, spec: &str) {
    let target = repo.resolve(spec).unwrap();
    let out = restore(repo, &RestoreOptions { target, paths: vec![], message: None, session: None }).unwrap();
    assert!(out.verified);
}

/// Every pack's object IDs on a remote, by pack.
fn remote_pack_ids(remote: &Remote) -> Vec<Vec<ObjectId>> {
    let mut out = Vec::new();
    for l in remote.objects.list("packs").unwrap() {
        let b = remote.objects.get(&l.key).unwrap();
        let n = b.len();
        let footer = &b[n - 48..];
        let off = u64::from_le_bytes(footer[0..8].try_into().unwrap()) as usize;
        let len = u32::from_le_bytes(footer[8..12].try_into().unwrap()) as usize;
        out.push(parse_pack_index(footer, &b[off..off + len]).unwrap().into_iter().map(|e| e.0).collect());
    }
    out
}

// ----- backend wrappers for fault injection -----

/// Records successful PUT keys; fails every PUT after `fail_after` of them.
struct Faulty {
    inner: Arc<dyn Backend>,
    fail_after: usize,
    puts: Mutex<Vec<String>>,
}

impl Faulty {
    fn new(inner: Arc<dyn Backend>, fail_after: usize) -> Arc<Self> {
        Arc::new(Self { inner, fail_after, puts: Mutex::new(vec![]) })
    }
    fn keys(&self) -> Vec<String> {
        self.puts.lock().unwrap().clone()
    }
}

impl Backend for Faulty {
    fn put(&self, key: &str, bytes: &[u8]) -> Result<bool> {
        let mut p = self.puts.lock().unwrap();
        if p.len() >= self.fail_after {
            anyhow::bail!("injected failure: connection reset");
        }
        p.push(key.to_string());
        drop(p);
        self.inner.put(key, bytes)
    }
    fn get(&self, key: &str) -> Result<Vec<u8>> {
        self.inner.get(key)
    }
    fn get_range(&self, key: &str, start: u64, len: u64) -> Result<Vec<u8>> {
        self.inner.get_range(key, start, len)
    }
    fn exists(&self, key: &str) -> Result<bool> {
        self.inner.exists(key)
    }
    fn list(&self, prefix: &str) -> Result<Vec<Listed>> {
        self.inner.list(prefix)
    }
    fn delete(&self, key: &str) -> Result<()> {
        self.inner.delete(key)
    }
    fn sync(&self) -> Result<()> {
        self.inner.sync()
    }
}

// ----- scenarios -----

/// SYNC-1, SYNC-3, SYNC-6: push, fetch into a second repository, restore and
/// fast-forward; incremental pushes send only what changed.
#[test]
fn two_repositories_sync_through_a_remote() {
    let tmp = tempfile::tempdir().unwrap();
    for (i, url) in remotes(tmp.path()).into_iter().enumerate() {
        let a_dir = tmp.path().join(format!("a{i}"));
        let mut a = init(&a_dir);
        populate(&a_dir, 1);
        let c1 = snap(&mut a, "one");
        // A fine-tune: tensor chunks stored as deltas against c1's.
        fs::write(a_dir.join("model.safetensors"), safetensors(&weights(3 * 1024 * 1024, 1, Some(9)), "tuned")).unwrap();
        fs::write(a_dir.join("src/mod1/f1.txt"), "edited").unwrap();
        let c2 = snap(&mut a, "two");
        assert_ne!(c1, c2);
        let ra = connect(&mut a, &url);
        let p = sync::push(&mut a, "origin", &ra, &opts()).unwrap();
        assert_eq!((p.commits, p.pushed), (2, c2), "{url}");
        assert!(p.objects_sent > 240 && p.packs_sent >= 2, "{url}: {p:?}");
        assert_eq!(ra.refs.read("main").unwrap().unwrap().commit, c2);
        assert_eq!(a.meta.get_ref("remotes/origin/main").unwrap(), Some(c2));
        assert!(sync::push(&mut a, "origin", &ra, &opts()).unwrap().up_to_date);

        // B has its own files; fetch must not touch them (SYNC-6).
        let b_dir = tmp.path().join(format!("b{i}"));
        let mut b = init(&b_dir);
        fs::write(b_dir.join("mine.txt"), "b's own work").unwrap();
        let b1 = snap(&mut b, "b's");
        let before = capture(&b_dir);
        let rb = connect(&mut b, &url);
        let f = sync::fetch(&mut b, "origin", &rb, &opts()).unwrap();
        assert_eq!((f.tip, f.commits), (Some(c2), 2), "{url}");
        assert_eq!(capture(&b_dir), before, "fetch must not modify the folder");
        assert_eq!(b.head().unwrap(), Some(b1), "fetch must not move main");
        assert_eq!(b.meta.get_ref("remotes/origin/main").unwrap(), Some(c2));
        verify::verify(&b).unwrap();
        assert_eq!(sync::relation(&b, Some(b1), Some(c2)).unwrap(), sync::Relation::Diverged);
        // Diverged: push is refused, never forced (SYNC-2).
        let e = sync::push(&mut b, "origin", &rb, &opts()).unwrap_err();
        assert!(e.downcast_ref::<Diverged>().is_some(), "{e:#}");
        assert_eq!(rb.refs.read("main").unwrap().unwrap().commit, c2);
        // Applying is an explicit restore, with all its guarantees.
        restore_to(&mut b, "remotes/origin/main");
        assert_eq!(capture(&b_dir), capture(&a_dir));
        // Older history came along too.
        assert_eq!(b.read_commit(&c2).unwrap().parent_ids(), vec![c1]);

        // C starts empty and fast-forwards.
        let c_dir = tmp.path().join(format!("c{i}"));
        let mut c = init(&c_dir);
        let rc = connect(&mut c, &url);
        sync::fetch(&mut c, "origin", &rc, &opts()).unwrap();
        assert!(c_dir.read_dir().unwrap().all(|e| e.unwrap().file_name() == ".ledger"));
        let ff = sync::fast_forward(&mut c, "origin").unwrap();
        assert!(ff.verified);
        assert_eq!(c.head().unwrap(), Some(c2));
        assert_eq!(capture(&c_dir), capture(&a_dir));

        // C edits and pushes incrementally; A fetches and fast-forwards.
        fs::write(c_dir.join("src/mod2/f3.txt"), "from c").unwrap();
        let c3 = snap(&mut c, "three");
        let p = sync::push(&mut c, "origin", &rc, &opts()).unwrap();
        assert_eq!(p.commits, 1);
        assert!(p.objects_sent <= 5, "incremental push sent {} objects", p.objects_sent);
        let f = sync::fetch(&mut a, "origin", &ra, &opts()).unwrap();
        assert!(f.objects_received <= 5, "incremental fetch got {} objects", f.objects_received);
        let ff = sync::fast_forward(&mut a, "origin").unwrap();
        assert_eq!((ff.to, ff.verified), (c3, true));
        assert_eq!(fs::read_to_string(a_dir.join("src/mod2/f3.txt")).unwrap(), "from c");
        verify::verify(&a).unwrap();
        verify::verify(&c).unwrap();
        // Fast-forward refuses to run over unsnapshotted edits.
        fs::write(c_dir.join("dirty.txt"), "x").unwrap();
        fs::write(a_dir.join("src/mod3/f0.txt"), "a again").unwrap();
        snap(&mut a, "four");
        sync::push(&mut a, "origin", &ra, &opts()).unwrap();
        sync::fetch(&mut c, "origin", &rc, &opts()).unwrap();
        let e = sync::fast_forward(&mut c, "origin").unwrap_err();
        assert!(e.to_string().contains("not in a snapshot"), "{e:#}");
        assert!(c_dir.join("dirty.txt").exists());
    }
}

/// SYNC-4, SYNC-5: a push that fails midway leaves the remote ref alone,
/// and the rerun sends only what did not arrive.
#[test]
fn interrupted_push_resumes_without_reuploading() {
    let tmp = tempfile::tempdir().unwrap();
    for (i, url) in remotes(tmp.path()).into_iter().enumerate() {
        let a_dir = tmp.path().join(format!("a{i}"));
        let mut a = init(&a_dir);
        populate(&a_dir, 2);
        // Enough small data for several packs.
        let mut r = Rng::new(7);
        fs::create_dir_all(a_dir.join("data")).unwrap();
        for j in 0..90 {
            fs::write(a_dir.join(format!("data/blob{j}.bin.txt")), r.bytes(700 * 1024)).unwrap();
        }
        let tip = snap(&mut a, "big");
        sync::add_remote(&mut a, "origin", &url, false).unwrap();
        let base = remote::open(&RemoteUrl::parse(&url).unwrap()).unwrap();
        let inner = base.objects.clone();
        let faulty = Faulty::new(inner.clone(), 4);
        let r1 = base.with_objects(faulty.clone());
        let e = sync::push(&mut a, "origin", &r1, &opts()).unwrap_err();
        let failed = e.downcast_ref::<TransferFailed>().unwrap_or_else(|| panic!("{e:#}"));
        assert!(!failed.failures.is_empty() && failed.failures[0].1.contains("injected"), "{e:#}");
        assert!(r1.refs.read("main").unwrap().is_none(), "ref must not move after a failed push");
        assert_eq!(a.meta.get_ref("remotes/origin/main").unwrap(), None);
        let first: HashSet<String> = faulty.keys().into_iter().collect();
        assert_eq!(first.len(), 4);
        // The status file names the failures, with reasons (SYNC-7).
        let st = sync::read_status(&a_dir).unwrap();
        assert!(st.contains("state\tfailed") && st.contains("failed\t") && st.contains("injected"), "{st}");

        let recorder = Faulty::new(inner.clone(), usize::MAX);
        let r2 = remote::open(&RemoteUrl::parse(&url).unwrap()).unwrap().with_objects(recorder.clone());
        let p = sync::push(&mut a, "origin", &r2, &opts()).unwrap();
        assert_eq!(p.pushed, tip);
        let second: HashSet<String> = recorder.keys().into_iter().collect();
        assert!(first.is_disjoint(&second), "re-uploaded: {:?}", first.intersection(&second).collect::<Vec<_>>());
        assert!(p.objects_present > 0, "{p:?}");
        // No object went up twice in different packs.
        let mut seen = HashSet::new();
        for pack in remote_pack_ids(&r2) {
            for id in pack {
                assert!(seen.insert(id), "{id} is in two remote packs");
            }
        }
        // And the result is complete.
        let b_dir = tmp.path().join(format!("b{i}"));
        let mut b = init(&b_dir);
        let rb = connect(&mut b, &url);
        sync::fetch(&mut b, "origin", &rb, &opts()).unwrap();
        sync::fast_forward(&mut b, "origin").unwrap();
        assert_eq!(capture(&b_dir), capture(&a_dir));
        let st = sync::read_status(&b_dir).unwrap();
        assert!(st.contains("state\tfinished"), "{st}");
    }
}

/// An interrupted fetch keeps the verified objects it got and does not move
/// the tracking ref; the rerun downloads only the rest.
#[test]
fn interrupted_fetch_resumes() {
    let tmp = tempfile::tempdir().unwrap();
    for (i, url) in remotes(tmp.path()).into_iter().enumerate() {
        let a_dir = tmp.path().join(format!("a{i}"));
        let mut a = init(&a_dir);
        populate(&a_dir, 3);
        snap(&mut a, "x");
        let ra = connect(&mut a, &url);
        sync::push(&mut a, "origin", &ra, &opts()).unwrap();

        let b_dir = tmp.path().join(format!("b{i}"));
        let mut b = init(&b_dir);
        let rb = connect(&mut b, &url);
        // Remove one loose chunk from the remote: fetch fails on it alone.
        let loose: Vec<Listed> = rb.objects.list("").unwrap().into_iter().filter(|l| l.key.ends_with(".c")).collect();
        let victim = loose[0].key.clone();
        let saved = rb.objects.get(&victim).unwrap();
        rb.objects.delete(&victim).unwrap();
        let e = sync::fetch(&mut b, "origin", &rb, &opts()).unwrap_err();
        let failed = e.downcast_ref::<TransferFailed>().unwrap_or_else(|| panic!("{e:#}"));
        let victim_id = parse_object_key(&victim).unwrap().to_string();
        // The chunk itself, and the peek at its header: nothing else.
        assert!(failed.failures.iter().all(|(n, _)| n.contains(&victim_id)), "{e:#}");
        assert_eq!(b.meta.get_ref("remotes/origin/main").unwrap(), None);
        verify::verify(&b).unwrap();
        rb.objects.put(&victim, &saved).unwrap();
        let f = sync::fetch(&mut b, "origin", &rb, &opts()).unwrap();
        assert!(f.objects_received <= 3, "rerun fetched {} objects, expected just the missing one (+its outboard)", f.objects_received);
        assert!(f.objects_present > 200);
        restore_to(&mut b, "origin/main");
        assert_eq!(capture(&b_dir), capture(&a_dir));
    }
}

/// SYNC-2: two repositories push concurrently from the same base. Exactly
/// one wins; the other is refused, and nothing is lost on either side.
#[test]
fn concurrent_pushes_exactly_one_wins() {
    let tmp = tempfile::tempdir().unwrap();
    for (i, url) in remotes(tmp.path()).into_iter().enumerate() {
        let a_dir = tmp.path().join(format!("a{i}"));
        let mut a = init(&a_dir);
        populate(&a_dir, 4);
        let base = snap(&mut a, "base");
        let ra = connect(&mut a, &url);
        sync::push(&mut a, "origin", &ra, &opts()).unwrap();
        let b_dir = tmp.path().join(format!("b{i}"));
        let mut b = init(&b_dir);
        let rb = connect(&mut b, &url);
        sync::fetch(&mut b, "origin", &rb, &opts()).unwrap();
        sync::fast_forward(&mut b, "origin").unwrap();
        assert_eq!(b.head().unwrap(), Some(base));

        fs::write(a_dir.join("a.txt"), "from a").unwrap();
        let ca = snap(&mut a, "a's change");
        fs::write(b_dir.join("b.txt"), "from b").unwrap();
        let cb = snap(&mut b, "b's change");

        // Both reach the compare-and-swap before either performs it.
        let barrier = Arc::new(Barrier::new(2));
        let run = |mut repo: Repo, remote: Remote, barrier: Arc<Barrier>| {
            std::thread::spawn(move || {
                let mut o = opts();
                o.before_ref_update = Some(Box::new(move || {
                    barrier.wait();
                }));
                let r = sync::push(&mut repo, "origin", &remote, &o);
                (repo, remote, r.map(|p| p.pushed))
            })
        };
        let ha = run(a, ra, barrier.clone());
        let hb = run(b, rb, barrier);
        let (mut a, ra, resa) = ha.join().unwrap();
        let (mut b, rb, resb) = hb.join().unwrap();
        let wins = [resa.is_ok(), resb.is_ok()];
        assert_eq!(wins.iter().filter(|w| **w).count(), 1, "{url}: a={resa:?} b={resb:?}");
        let (winner, loser_err) = match (resa, resb) {
            (Ok(_), Err(e)) => (ca, e),
            (Err(e), Ok(_)) => (cb, e),
            _ => unreachable!(),
        };
        assert!(loser_err.downcast_ref::<Diverged>().is_some(), "{loser_err:#}");
        assert!(loser_err.to_string().contains("someone else pushed"), "{loser_err:#}");
        assert_eq!(ra.refs.read("main").unwrap().unwrap().commit, winner);

        // Nothing lost: the loser still has its commit, fetches the winner's,
        // and can restore either.
        let (loser, loser_dir, loser_commit, lr) =
            if winner == ca { (&mut b, &b_dir, cb, &rb) } else { (&mut a, &a_dir, ca, &ra) };
        assert_eq!(loser.head().unwrap(), Some(loser_commit));
        sync::fetch(loser, "origin", lr, &opts()).unwrap();
        assert_eq!(loser.meta.get_ref("remotes/origin/main").unwrap(), Some(winner));
        assert_eq!(sync::relation(loser, Some(loser_commit), Some(winner)).unwrap(), sync::Relation::Diverged);
        let e = sync::fast_forward(loser, "origin").unwrap_err();
        assert!(e.downcast_ref::<Diverged>().is_some());
        restore_to(loser, "remotes/origin/main");
        assert!(loser_dir.join(if winner == ca { "a.txt" } else { "b.txt" }).exists());
        restore_to(loser, &loser_commit.to_string());
        assert!(loser_dir.join(if winner == ca { "b.txt" } else { "a.txt" }).exists());
        verify::verify(loser).unwrap();
    }
}

/// SYNC-3: a corrupted remote object is rejected on fetch, the tracking ref
/// does not move, and the local repository stays consistent.
#[test]
fn corrupted_remote_object_is_rejected_on_fetch() {
    let tmp = tempfile::tempdir().unwrap();
    for (i, url) in remotes(tmp.path()).into_iter().enumerate() {
        let a_dir = tmp.path().join(format!("a{i}"));
        let mut a = init(&a_dir);
        populate(&a_dir, 5);
        snap(&mut a, "x");
        let ra = connect(&mut a, &url);
        sync::push(&mut a, "origin", &ra, &opts()).unwrap();

        let listing = ra.objects.list("").unwrap();
        let rewrite = |key: &str, at: usize| {
            let mut raw = ra.objects.get(key).unwrap();
            let original = raw.clone();
            let n = raw.len();
            raw[at.min(n - 1)] ^= 0x40;
            ra.objects.delete(key).unwrap();
            ra.objects.put(key, &raw).unwrap();
            original
        };
        let check_b_clean = |b: &Repo| {
            assert_eq!(b.meta.get_ref("remotes/origin/main").unwrap(), None);
            verify::verify(b).unwrap();
            // Nothing unverified was stored: every object in B checks out.
            for id in b.store.all_ids().unwrap() {
                let raw = b.store.get_raw(&id).unwrap();
                b.store.verify_raw(&id, &raw).unwrap();
            }
        };
        let b_dir = tmp.path().join(format!("b{i}"));
        let mut b = init(&b_dir);
        let rb = connect(&mut b, &url);

        // 1. A flipped byte inside a loose chunk.
        let loose = listing.iter().find(|l| l.key.ends_with(".c")).unwrap().key.clone();
        let good = rewrite(&loose, usize::MAX / 2 % 1_500_000);
        let e = sync::fetch(&mut b, "origin", &rb, &opts()).unwrap_err();
        let failed = e.downcast_ref::<TransferFailed>().unwrap_or_else(|| panic!("{e:#}"));
        let loose_id = parse_object_key(&loose).unwrap().to_string();
        assert!(
            failed.failures.iter().any(|(n, why)| *n == loose_id && (why.contains("integrity") || why.contains("decod"))),
            "{e:#}"
        );
        check_b_clean(&b);
        ra.objects.delete(&loose).unwrap();
        ra.objects.put(&loose, &good).unwrap();

        // 2. A flipped byte inside a pack's data (its index still checks out),
        //    seen by a repository that has none of it yet.
        let b_dir = tmp.path().join(format!("b{i}-2"));
        let mut b = init(&b_dir);
        let rb = connect(&mut b, &url);
        let pack = listing.iter().filter(|l| l.key.starts_with("packs/")).max_by_key(|l| l.size).unwrap().key.clone();
        let good = rewrite(&pack, 200);
        let e = sync::fetch(&mut b, "origin", &rb, &opts()).unwrap_err();
        let failed = e.downcast_ref::<TransferFailed>().unwrap_or_else(|| panic!("{e:#}"));
        assert!(failed.failures.iter().any(|(_, why)| why.contains("integrity") || why.contains("decod")), "{e:#}");
        check_b_clean(&b);
        ra.objects.delete(&pack).unwrap();
        ra.objects.put(&pack, &good).unwrap();

        // 3. Repaired: the fetch completes from where it stopped.
        sync::fetch(&mut b, "origin", &rb, &opts()).unwrap();
        restore_to(&mut b, "remotes/origin/main");
        assert_eq!(capture(&b_dir), capture(&a_dir));
    }
}

/// GC on either side keeps what sync needs: the sender's unpushed commits
/// and the closure of every remote-tracking ref.
#[test]
fn gc_keeps_unpushed_commits_and_remote_tracking_closures() {
    let tmp = tempfile::tempdir().unwrap();
    for (i, url) in remotes(tmp.path()).into_iter().enumerate() {
        let gco = GcOptions { keep_days: Some(0.0), keep_min: 1, grace: Duration::ZERO, ..Default::default() };
        let a_dir = tmp.path().join(format!("a{i}"));
        let mut a = init(&a_dir);
        populate(&a_dir, 6);
        let c1 = snap(&mut a, "pushed");
        let ra = connect(&mut a, &url);
        sync::push(&mut a, "origin", &ra, &opts()).unwrap();
        // Unpushed work, then aggressive GC: main's history is pruned to the
        // tip, but c1 stays (remotes/origin/main) and c2 is never touched.
        fs::write(a_dir.join("media/clip0.mp4"), Rng::new(99).bytes(2 * 1024 * 1024)).unwrap();
        fs::write(a_dir.join("model.safetensors"), safetensors(&weights(3 * 1024 * 1024, 6, Some(5)), "tuned")).unwrap();
        let c2 = snap(&mut a, "unpushed");
        gc(&mut a, &gco).unwrap();
        assert_eq!(a.horizon().unwrap(), Some(c2));
        verify::verify(&a).unwrap();
        a.read_commit(&c1).unwrap();
        let p = sync::push(&mut a, "origin", &ra, &opts()).unwrap();
        assert_eq!(p.commits, 1);

        // B: own history plus a tracking ref into A's; GC must keep both.
        let b_dir = tmp.path().join(format!("b{i}"));
        let mut b = init(&b_dir);
        fs::write(b_dir.join("own.txt"), "b").unwrap();
        snap(&mut b, "b1");
        fs::write(b_dir.join("own.txt"), "bb").unwrap();
        let b2 = snap(&mut b, "b2");
        let rb = connect(&mut b, &url);
        sync::fetch(&mut b, "origin", &rb, &opts()).unwrap();
        let r = gc(&mut b, &gco).unwrap();
        assert!(r.commits_pruned >= 1);
        verify::verify(&b).unwrap();
        assert_eq!(b.head().unwrap(), Some(b2));
        restore_to(&mut b, "remotes/origin/main");
        assert_eq!(capture(&b_dir).get(&b"media/clip0.mp4"[..]), capture(&a_dir).get(&b"media/clip0.mp4"[..]));
        assert_eq!(fs::read(b_dir.join("model.safetensors")).unwrap(), fs::read(a_dir.join("model.safetensors")).unwrap());
        // A third repository can still fetch c2 although A's own history
        // before it was pruned locally (the remote keeps c1).
        let c_dir = tmp.path().join(format!("c{i}"));
        let mut c = init(&c_dir);
        let rc = connect(&mut c, &url);
        let f = sync::fetch(&mut c, "origin", &rc, &opts()).unwrap();
        assert_eq!(f.commits, 2);
        assert!(c.shallow().unwrap().is_empty());
    }
}

/// A repository whose history was pruned before its first push yields a
/// shallow remote; fetchers record where history ends and stay verifiable.
#[test]
fn pruned_history_fetches_as_shallow() {
    let tmp = tempfile::tempdir().unwrap();
    for (i, url) in remotes(tmp.path()).into_iter().enumerate() {
        let a_dir = tmp.path().join(format!("a{i}"));
        let mut a = init(&a_dir);
        fs::write(a_dir.join("f"), "1").unwrap();
        snap(&mut a, "1");
        fs::write(a_dir.join("f"), "2").unwrap();
        let c2 = snap(&mut a, "2");
        gc(&mut a, &GcOptions { keep_days: Some(0.0), keep_min: 1, grace: Duration::ZERO, ..Default::default() }).unwrap();
        let ra = connect(&mut a, &url);
        let p = sync::push(&mut a, "origin", &ra, &opts()).unwrap();
        assert_eq!(p.commits, 1);
        let b_dir = tmp.path().join(format!("b{i}"));
        let mut b = init(&b_dir);
        let rb = connect(&mut b, &url);
        sync::fetch(&mut b, "origin", &rb, &opts()).unwrap();
        assert!(b.shallow().unwrap().contains(&c2));
        verify::verify(&b).unwrap();
        gc(&mut b, &GcOptions { grace: Duration::ZERO, ..Default::default() }).unwrap();
        sync::fast_forward(&mut b, "origin").unwrap();
        assert_eq!(b.log(None, 10).unwrap().len(), 1);
        assert_eq!(fs::read_to_string(b_dir.join("f")).unwrap(), "2");
    }
}

/// The remote holds exactly what the local store holds: the same object
/// keys and bytes, and refs naming commit IDs. Sync adds no metadata of its
/// own (file names, sizes, paths), which is what keeps an encrypted
/// repository's remote opaque.
#[test]
fn remote_holds_only_store_objects_and_refs() {
    let tmp = tempfile::tempdir().unwrap();
    let a_dir = tmp.path().join("a");
    let mut a = init(&a_dir);
    populate(&a_dir, 8);
    snap(&mut a, "x");
    let url = format!("file://{}", tmp.path().join("bucket").display());
    let ra = connect(&mut a, &url);
    sync::push(&mut a, "origin", &ra, &opts()).unwrap();
    let mut top: Vec<String> = fs::read_dir(tmp.path().join("bucket")).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    top.sort();
    assert_eq!(top, ["LEDGER-REMOTE", "objects", "refs"]);
    let refs: Vec<String> = fs::read_dir(tmp.path().join("bucket/refs")).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    assert!(refs.iter().all(|r| r == "main" || r == "main.lock"), "{refs:?}");
    // Loose objects and outboards: byte-identical to the local store.
    let local: HashMap<String, Listed> = a.store.backend().list("").unwrap().into_iter().map(|l| (l.key.clone(), l)).collect();
    for l in ra.objects.list("").unwrap() {
        if l.key.starts_with("packs/") {
            continue;
        }
        // The one non-object entry: the key fingerprint, which for an
        // unencrypted repository is just "plain" (specs/formats.md §12.9).
        if l.key.starts_with("keys/") {
            assert_eq!(l.key, ledger_core::remote_keys::REMOTE_FINGERPRINT);
            assert_eq!(ra.objects.get(&l.key).unwrap(), b"plain\n");
            continue;
        }
        assert!(local.contains_key(&l.key), "remote key {} not in the local store", l.key);
        assert_eq!(ra.objects.get(&l.key).unwrap(), a.store.backend().get(&l.key).unwrap());
    }
    // Packed objects: every remote pack entry is a local object, byte for byte.
    for pack in remote_pack_ids(&ra) {
        for id in pack {
            assert!(a.store.has(&id).unwrap());
        }
    }
}
