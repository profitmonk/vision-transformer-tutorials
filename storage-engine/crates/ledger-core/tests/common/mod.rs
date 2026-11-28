//! Helpers shared by the adversarial test suites.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// Small deterministic PRNG (SplitMix64), so failures reproduce from a seed
/// without pulling in a dependency.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n` (n > 0).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    pub fn chance(&mut self, percent: u64) -> bool {
        self.next_u64() % 100 < percent
    }

    pub fn pick<'a, T>(&mut self, v: &'a [T]) -> &'a T {
        &v[self.below(v.len())]
    }

    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(n + 8);
        while v.len() < n {
            v.extend_from_slice(&self.next_u64().to_le_bytes());
        }
        v.truncate(n);
        v
    }
}

/// One filesystem entry as observed with `lstat` (symlinks never followed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Node {
    Dir { mode: u32 },
    File { data: Vec<u8>, mode: u32, mtime_ns: i64 },
    Symlink { target: Vec<u8> },
}

/// Folder state: raw path bytes (relative, `/`-separated) to node.
pub type State = BTreeMap<Vec<u8>, Node>;

/// Capture a folder, excluding the top-level `.ledger`.
pub fn capture(root: &Path) -> State {
    let mut out = State::new();
    capture_into(root, Path::new(""), &mut out);
    out
}

fn capture_into(root: &Path, rel: &Path, out: &mut State) {
    let mut names: Vec<_> = fs::read_dir(root.join(rel)).unwrap().map(|e| e.unwrap().file_name()).collect();
    names.sort();
    for name in names {
        if rel.as_os_str().is_empty() && name == ".ledger" {
            continue;
        }
        let r = rel.join(&name);
        let md = fs::symlink_metadata(root.join(&r)).unwrap();
        let key = r.as_os_str().as_bytes().to_vec();
        let ft = md.file_type();
        if ft.is_dir() {
            out.insert(key, Node::Dir { mode: md.permissions().mode() & 0o7777 });
            capture_into(root, &r, out);
        } else if ft.is_symlink() {
            let t = fs::read_link(root.join(&r)).unwrap();
            out.insert(key, Node::Symlink { target: t.as_os_str().as_bytes().to_vec() });
        } else if ft.is_file() {
            out.insert(
                key,
                Node::File {
                    data: fs::read(root.join(&r)).unwrap(),
                    mode: md.permissions().mode() & 0o7777,
                    mtime_ns: md.mtime() * 1_000_000_000 + md.mtime_nsec(),
                },
            );
        }
        // FIFOs, sockets and devices are not part of the model.
    }
}

pub fn path_of(key: &[u8]) -> PathBuf {
    PathBuf::from(OsStr::from_bytes(key))
}

/// Is `key` equal to `prefix` or inside it?
pub fn under(key: &[u8], prefix: &[u8]) -> bool {
    key == prefix || (key.len() > prefix.len() && key.starts_with(prefix) && key[prefix.len()] == b'/')
}

/// Describe the first difference between two states (for assertion messages).
pub fn first_difference(a: &State, b: &State) -> Option<String> {
    for (k, v) in a {
        match b.get(k) {
            None => return Some(format!("{:?} only in left: {}", path_of(k), brief(v))),
            Some(w) if w != v => return Some(format!("{:?} differs: {} vs {}", path_of(k), brief(v), brief(w))),
            _ => {}
        }
    }
    b.keys().find(|k| !a.contains_key(*k)).map(|k| format!("{:?} only in right: {}", path_of(k), brief(&b[k])))
}

fn brief(n: &Node) -> String {
    match n {
        Node::Dir { mode } => format!("dir {mode:o}"),
        Node::File { data, mode, mtime_ns } => {
            format!("file {} bytes {mode:o} mtime {mtime_ns} hash {}", data.len(), &blake3::hash(data).to_hex()[..8])
        }
        Node::Symlink { target } => format!("symlink -> {:?}", String::from_utf8_lossy(target)),
    }
}

pub fn assert_same(expected: &State, actual: &State, ctx: &str) {
    if let Some(d) = first_difference(expected, actual) {
        panic!("{ctx}: folder differs from expected (left = expected): {d}");
    }
}
