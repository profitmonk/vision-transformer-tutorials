//! Model-based randomized test of snapshot / restore / undo.
//!
//! A seeded RNG mutates a real folder (files, dirs, symlinks, modes, mtimes,
//! awkward names, type changes, renames). After snapshots we record the exact
//! observed state; later we restore random earlier snapshots, fully or for a
//! few random paths, and require the folder to match the model byte for byte:
//! contents, permission bits, symlink targets and file mtimes.
//!
//! `cargo test` runs a few quick seeds. The heavier variant is ignored:
//! `cargo test --test model -- --ignored`. Set `LEDGER_MODEL_SEED` to replay
//! one seed. `model_snapshot_restore_encrypted` runs the same model against
//! encrypted repositories (REQUIREMENTS.md §12).

mod common;

use common::{assert_same, capture, path_of, under, Node, Rng, State};
use ledger_core::objects::Author;
use ledger_core::repo::{Repo, SnapshotOptions};
use ledger_core::restore::{restore, RestoreOptions};
use ledger_core::{session, verify, ObjectId};
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;

fn names() -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = [
        "a", "b", "dir", "with space", "new\nline", "ünïcødé", "日本語", "-dash", ".hidden", "a.txt", "w.safetensors",
        "v.mp4", "tab\there", "back\\slash", "trailing ",
    ]
    .iter()
    .map(|s| s.as_bytes().to_vec())
    .collect();
    v.push(vec![0xff, 0xfe, b'x']); // not UTF-8
    v.push(vec![b'n'; 255]); // NAME_MAX
    v
}

struct World {
    root: PathBuf,
    outside: PathBuf,
    names: Vec<Vec<u8>>,
}

impl World {
    fn abs(&self, key: &[u8]) -> PathBuf {
        self.root.join(path_of(key))
    }

    fn dirs(&self, st: &State) -> Vec<Vec<u8>> {
        let mut v = vec![vec![]];
        v.extend(st.iter().filter(|(_, n)| matches!(n, Node::Dir { .. })).map(|(k, _)| k.clone()));
        v
    }

    fn of_kind(&self, st: &State, f: fn(&Node) -> bool) -> Vec<Vec<u8>> {
        st.iter().filter(|(_, n)| f(n)).map(|(k, _)| k.clone()).collect()
    }

    /// A fresh path under a random existing directory, or None if taken.
    fn new_path(&self, rng: &mut Rng, st: &State) -> Option<Vec<u8>> {
        let dirs = self.dirs(st);
        let parent = rng.pick(&dirs);
        // Keep paths well under PATH_MAX even with 255-byte names.
        if parent.len() > 1500 {
            return None;
        }
        let name = rng.pick(&self.names);
        let key = if parent.is_empty() { name.clone() } else { [parent.as_slice(), b"/", name].concat() };
        (!st.contains_key(&key)).then_some(key)
    }

    fn content(&self, rng: &mut Rng) -> Vec<u8> {
        let n = match rng.below(100) {
            0..=14 => 0,
            15..=44 => rng.below(100),
            45..=79 => 1000 + rng.below(70_000),
            80..=97 => 200_000 + rng.below(200_000),
            _ => 1_100_000 + rng.below(600_000), // past the pack threshold: stored loose
        };
        if rng.chance(50) {
            rng.bytes(n)
        } else {
            (0..n).map(|i| b"compressible text\n"[i % 18]).collect()
        }
    }

    fn mtime(&self, rng: &mut Rng) -> filetime::FileTime {
        let secs: i64 = match rng.below(5) {
            0 => 0,
            1 => -(rng.below(2_000_000_000) as i64), // before 1970
            2 => 4_000_000_000 + rng.below(1_000_000_000) as i64, // after 2038
            _ => 1_600_000_000 + rng.below(200_000_000) as i64,
        };
        filetime::FileTime::from_unix_time(secs, rng.below(1_000_000_000) as u32)
    }

    /// Apply one random mutation. Failures (e.g. renaming a dir into itself)
    /// are fine: the model is whatever the folder ends up looking like.
    fn mutate(&self, rng: &mut Rng) {
        let st = capture(&self.root);
        let files = self.of_kind(&st, |n| matches!(n, Node::File { .. }));
        let dirs: Vec<Vec<u8>> = self.dirs(&st).into_iter().filter(|d| !d.is_empty()).collect();
        let any: Vec<Vec<u8>> = st.keys().cloned().collect();
        let _ = match rng.below(15) {
            0..=2 => match self.new_path(rng, &st) {
                Some(k) => fs::write(self.abs(&k), self.content(rng)),
                None => Ok(()),
            },
            3 if !files.is_empty() => {
                let k = rng.pick(&files);
                let p = self.abs(k);
                match rng.below(4) {
                    0 => fs::write(&p, self.content(rng)),
                    1 => {
                        use std::io::Write;
                        let extra = self.content(rng);
                        fs::OpenOptions::new().append(true).open(&p).and_then(|mut f| f.write_all(&extra))
                    }
                    2 => fs::OpenOptions::new().write(true).open(&p).and_then(|f| {
                        let len = f.metadata()?.len();
                        f.set_len(if len == 0 { 0 } else { rng.below(len as usize) as u64 })
                    }),
                    _ => {
                        // Same size, same mtime, different bytes: only ctime
                        // and inode-change tracking can notice this edit.
                        let md = fs::metadata(&p).unwrap();
                        let mut data = fs::read(&p).unwrap();
                        if let Some(b) = data.first_mut() {
                            *b ^= 0xff;
                        }
                        fs::write(&p, &data).and_then(|_| {
                            filetime::set_file_mtime(&p, filetime::FileTime::from_last_modification_time(&md))
                        })
                    }
                }
            }
            4 if !any.is_empty() => {
                let p = self.abs(rng.pick(&any));
                if fs::symlink_metadata(&p).is_ok_and(|m| m.is_dir()) {
                    fs::remove_dir_all(&p)
                } else {
                    fs::remove_file(&p)
                }
            }
            5 if !any.is_empty() => match self.new_path(rng, &st) {
                Some(to) => fs::rename(self.abs(rng.pick(&any)), self.abs(&to)),
                None => Ok(()),
            },
            6 if !files.is_empty() => {
                let mode = *rng.pick(&[0o644, 0o600, 0o755, 0o444, 0o000, 0o4755, 0o2640, 0o640]);
                fs::set_permissions(self.abs(rng.pick(&files)), fs::Permissions::from_mode(mode))
            }
            7 if !dirs.is_empty() => {
                let mode = *rng.pick(&[0o755, 0o700, 0o555, 0o750, 0o1777, 0o2775]);
                fs::set_permissions(self.abs(rng.pick(&dirs)), fs::Permissions::from_mode(mode))
            }
            8 => match self.new_path(rng, &st) {
                Some(k) => {
                    let name = k.rsplit(|&b| b == b'/').next().unwrap().to_vec();
                    let target: Vec<u8> = match rng.below(7) {
                        0 if !any.is_empty() => rng.pick(&any).clone(), // relative to root (may dangle)
                        1 => b"does/not/exist".to_vec(),
                        2 => b"/etc/passwd".to_vec(),
                        3 => self.outside.as_os_str().as_bytes().to_vec(),
                        4 => b"../../../../outside".to_vec(),
                        5 => name, // points at itself: a loop
                        _ => b".".to_vec(),
                    };
                    std::os::unix::fs::symlink(path_of(&target), self.abs(&k))
                }
                None => Ok(()),
            },
            9 => match self.new_path(rng, &st) {
                Some(k) => fs::create_dir(self.abs(&k)),
                None => Ok(()),
            },
            10 if !files.is_empty() => {
                // File becomes a directory with something inside.
                let p = self.abs(rng.pick(&files));
                fs::remove_file(&p).and_then(|_| fs::create_dir(&p)).and_then(|_| fs::write(p.join("inner"), b"was a file"))
            }
            11 if !dirs.is_empty() => {
                // Directory becomes a file.
                let p = self.abs(rng.pick(&dirs));
                fs::remove_dir_all(&p).and_then(|_| fs::write(&p, b"was a dir"))
            }
            12 if !files.is_empty() => filetime::set_file_mtime(self.abs(rng.pick(&files)), self.mtime(rng)),
            13 if !any.is_empty() => {
                // A whole subtree moves somewhere else.
                let from = rng.pick(&dirs.iter().chain(any.iter()).cloned().collect::<Vec<_>>()).clone();
                match self.new_path(rng, &st) {
                    Some(to) if !under(&to, &from) => fs::rename(self.abs(&from), self.abs(&to)),
                    _ => Ok(()),
                }
            }
            14 => self.tensor_op(rng, &st),
            _ => Ok(()),
        };
    }

    /// Model-checkpoint activity, so restores exercise delta chains (§5.4):
    /// new safetensors-like files, sparse "fine-tune" edits of an existing one
    /// (delta against its previous version), and same-size siblings (delta
    /// against a same-size base). Weights are random, so only a delta pays.
    fn tensor_op(&self, rng: &mut Rng, st: &State) -> std::io::Result<()> {
        const WEIGHT_BYTES: usize = 2_500_000; // one tensor chunk, past the 1 MiB delta minimum
        let tensors: Vec<Vec<u8>> = st.keys().filter(|k| k.ends_with(b".safetensors")).cloned().collect();
        let file_with = |header: &[u8], weights: &[u8]| {
            let mut f = (header.len() as u64).to_le_bytes().to_vec();
            f.extend_from_slice(header);
            f.extend_from_slice(weights);
            f
        };
        if tensors.is_empty() || rng.chance(25) {
            let key = format!("w{}.safetensors", rng.below(3)).into_bytes();
            return fs::write(self.abs(&key), file_with(b"{\"__metadata__\":{}}", &rng.bytes(WEIGHT_BYTES)));
        }
        let src = rng.pick(&tensors).clone();
        let Ok(mut data) = fs::read(self.abs(&src)) else { return Ok(()) };
        for _ in 0..1 + rng.below(3000) {
            if !data.is_empty() {
                let i = rng.below(data.len());
                data[i] ^= 1 << rng.below(8);
            }
        }
        if rng.chance(30) {
            let key = format!("ft{}.safetensors", rng.below(3)).into_bytes();
            fs::write(self.abs(&key), data)
        } else {
            fs::write(self.abs(&src), data)
        }
    }
}

/// What a partial restore of `sel` from `target` should leave, starting from `cur`.
///
/// The selected subtree is replaced by the target's; if the target has it, its
/// ancestors are made directories (with the target's mode) where they are not
/// directories already. Nothing else changes.
fn expect_partial(cur: &State, target: &State, sel: &[Vec<u8>]) -> State {
    let mut out = cur.clone();
    for p in sel {
        out.retain(|k, _| !under(k, p));
        if !target.contains_key(p) {
            continue;
        }
        let mut anc = Vec::new();
        for (i, &b) in p.iter().enumerate() {
            if b == b'/' {
                anc.push(p[..i].to_vec());
            }
        }
        for a in anc {
            if !matches!(out.get(&a), Some(Node::Dir { .. })) {
                out.retain(|k, _| !under(k, &a));
                out.insert(a.clone(), target[&a].clone());
            }
        }
        for (k, v) in target.range(p.clone()..) {
            if !under(k, p) {
                if k.starts_with(p) {
                    continue; // e.g. "a b" sorts between "a" and "a/x"
                }
                break;
            }
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

/// Delta chunks written across all seeds, so the suite can check that the
/// tensor operations really exercise delta chains.
static DELTA_CHUNKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn snap(repo: &mut Repo, msg: &str) -> ObjectId {
    let s = repo.snapshot(&SnapshotOptions::new(msg, Author::human("model"))).unwrap();
    DELTA_CHUNKS.fetch_add(s.stats.chunks_delta, std::sync::atomic::Ordering::Relaxed);
    assert!(s.skipped.is_empty(), "snapshot skipped paths: {:?}", s.skipped);
    repo.head().unwrap().unwrap()
}

fn run_seed(seed: u64, steps: usize) {
    run_seed_with(seed, steps, false)
}

fn run_seed_with(seed: u64, steps: usize, encrypted: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("folder");
    let outside = tmp.path().join("outside");
    fs::create_dir_all(&root).unwrap();
    fs::create_dir_all(&outside).unwrap();
    fs::write(outside.join("precious"), b"must never be touched").unwrap();
    let outside_before = capture(&outside);
    let w = World { root: root.clone(), outside: outside.clone(), names: names() };
    let mut rng = Rng::new(seed);
    for _ in 0..8 {
        w.mutate(&mut rng);
    }

    let mut repo = if encrypted {
        let kdf = ledger_core::keys::KdfParams::insecure_for_tests();
        let repo = Repo::init_encrypted(&root, "model passphrase", kdf).unwrap().0;
        assert!(repo.is_encrypted());
        repo
    } else {
        Repo::init(&root).unwrap()
    };
    let mut history: Vec<(ObjectId, State)> = vec![(snap(&mut repo, "initial"), capture(&root))];
    for step in 0..steps {
        let ctx = format!("seed {seed} step {step}");
        for _ in 0..1 + rng.below(4) {
            w.mutate(&mut rng);
        }
        if rng.chance(60) {
            let state = capture(&root);
            history.push((snap(&mut repo, &ctx), state));
        }
        if rng.chance(35) {
            let (target, target_state) = history[rng.below(history.len())].clone();
            let cur = capture(&root);
            let (sel, expected) = if rng.chance(50) {
                (vec![], target_state.clone())
            } else {
                let keys: Vec<Vec<u8>> = cur.keys().chain(target_state.keys()).cloned().collect();
                if keys.is_empty() {
                    continue;
                }
                let sel: Vec<Vec<u8>> = (0..1 + rng.below(2)).map(|_| rng.pick(&keys).clone()).collect();
                let exp = expect_partial(&cur, &target_state, &sel);
                (sel, exp)
            };
            let out = restore(
                &mut repo,
                &RestoreOptions { target, paths: sel.iter().map(|k| path_of(k)).collect(), message: None, session: None },
            )
            .unwrap_or_else(|e| panic!("{ctx}: restore failed: {e:#}"));
            let ctx = format!("{ctx}: restore of {} to {}", if sel.is_empty() { "everything".to_string() } else { format!("{:?}", sel.iter().map(|k| path_of(k)).collect::<Vec<_>>()) }, target.short());
            assert!(out.verified, "{ctx}: restore reported unverified");
            let after = capture(&root);
            assert_same(&expected, &after, &ctx);
            assert_same(&outside_before, &capture(&outside), &format!("{ctx}: outside folder"));
            history.push((repo.head().unwrap().unwrap(), after));
        }
    }

    // Sessions: undo puts back exactly the starting state.
    let start_state = capture(&root);
    let started = session::start(&mut repo, "model", "mutate").unwrap();
    for _ in 0..6 {
        w.mutate(&mut rng);
    }
    session::finish(&mut repo, started.id, "model").unwrap();
    let out = session::undo(&mut repo, started.id, vec![], false).unwrap();
    assert!(out.verified, "seed {seed}: undo unverified");
    assert_same(&start_state, &capture(&root), &format!("seed {seed}: undo"));

    // Every earlier snapshot is still intact and restorable.
    verify::verify(&repo).unwrap_or_else(|e| panic!("seed {seed}: verify failed: {e:#}"));
    let (target, state) = history[rng.below(history.len())].clone();
    restore(&mut repo, &RestoreOptions { target, paths: vec![], message: None, session: None }).unwrap();
    assert_same(&state, &capture(&root), &format!("seed {seed}: final restore"));
    assert_same(&outside_before, &capture(&outside), &format!("seed {seed}: outside folder"));
}

fn seeds(default: std::ops::Range<u64>) -> Vec<u64> {
    match std::env::var("LEDGER_MODEL_SEED") {
        Ok(s) => vec![s.parse().expect("LEDGER_MODEL_SEED must be an integer")],
        Err(_) => default.collect(),
    }
}

#[test]
fn model_snapshot_restore_quick() {
    for seed in seeds(0..6) {
        run_seed(seed, 25);
    }
    if std::env::var("LEDGER_MODEL_SEED").is_err() {
        assert!(DELTA_CHUNKS.load(std::sync::atomic::Ordering::Relaxed) > 0, "no seed exercised delta chunks");
    }
}

#[test]
fn model_snapshot_restore_encrypted() {
    for seed in seeds(100..103) {
        run_seed_with(seed, 25, true);
    }
}

#[test]
#[ignore = "heavy: many seeds and long histories"]
fn model_snapshot_restore_heavy() {
    for seed in seeds(1000..1200) {
        run_seed(seed, 60);
    }
}

#[test]
fn expect_partial_sorting_edge() {
    // "a b" sorts between "a" and "a/x"; the model helper must not stop early.
    let mut t = State::new();
    t.insert(b"a".to_vec(), Node::Dir { mode: 0o755 });
    t.insert(b"a b".to_vec(), Node::Dir { mode: 0o755 });
    t.insert(b"a/x".to_vec(), Node::Dir { mode: 0o700 });
    let e = expect_partial(&State::new(), &t, &[b"a".to_vec()]);
    assert!(e.contains_key(b"a/x".as_slice()) && !e.contains_key(b"a b".as_slice()));
}
