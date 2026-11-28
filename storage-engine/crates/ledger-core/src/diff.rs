//! Tree diff with subtree skipping, rename detection and destructive-change flags (§8.3).

use crate::id::ObjectId;
use crate::objects::{EntryKind, Tree, TreeEntry};
use crate::repo::Repo;
use anyhow::Result;
use std::collections::HashMap;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChangeKind {
    Added,
    Deleted,
    Modified,
    /// File became a directory, symlink became a file, etc.
    TypeChanged,
    ModeChanged,
    /// Only the modification time differs (content identical).
    MtimeOnly,
}

#[derive(Clone, Debug)]
pub struct Change {
    pub path: PathBuf,
    pub kind: ChangeKind,
    pub old: Option<TreeEntry>,
    pub new: Option<TreeEntry>,
}

fn join(prefix: &Path, name: &[u8]) -> PathBuf {
    prefix.join(std::ffi::OsStr::from_bytes(name))
}

fn emit_subtree(repo: &Repo, path: PathBuf, e: &TreeEntry, kind: ChangeKind, out: &mut Vec<Change>) -> Result<()> {
    let (old, new) = if kind == ChangeKind::Deleted { (Some(e.clone()), None) } else { (None, Some(e.clone())) };
    out.push(Change { path: path.clone(), kind, old, new });
    emit_children(repo, &path, e, kind, out)
}

fn emit_children(repo: &Repo, path: &Path, e: &TreeEntry, kind: ChangeKind, out: &mut Vec<Change>) -> Result<()> {
    if e.kind == EntryKind::Dir {
        if let Some(id) = e.object_id() {
            for c in repo.read_tree(&id)?.entries {
                emit_subtree(repo, join(path, &c.name), &c, kind, out)?;
            }
        }
    }
    Ok(())
}

fn diff_dir(repo: &Repo, prefix: &Path, a: &Tree, b: &Tree, out: &mut Vec<Change>) -> Result<()> {
    let (mut i, mut j) = (0, 0);
    while i < a.entries.len() || j < b.entries.len() {
        let ea = a.entries.get(i);
        let eb = b.entries.get(j);
        match (ea, eb) {
            (Some(x), Some(y)) if x.name == y.name => {
                i += 1;
                j += 1;
                let path = join(prefix, &x.name);
                if x.kind != y.kind {
                    out.push(Change { path: path.clone(), kind: ChangeKind::TypeChanged, old: Some(x.clone()), new: Some(y.clone()) });
                    emit_children(repo, &path, x, ChangeKind::Deleted, out)?;
                    emit_children(repo, &path, y, ChangeKind::Added, out)?;
                    continue;
                }
                if x.kind == EntryKind::Dir {
                    if x.mode != y.mode {
                        out.push(Change { path: path.clone(), kind: ChangeKind::ModeChanged, old: Some(x.clone()), new: Some(y.clone()) });
                    }
                    // Identical subtree IDs: skip the whole subtree without reading it.
                    if x.target != y.target {
                        if let (Some(ta), Some(tb)) = (x.object_id(), y.object_id()) {
                            diff_dir(repo, &path, &repo.read_tree(&ta)?, &repo.read_tree(&tb)?, out)?;
                        }
                    }
                    continue;
                }
                let kind = if x.target != y.target {
                    Some(ChangeKind::Modified)
                } else if x.mode != y.mode {
                    Some(ChangeKind::ModeChanged)
                } else if x.mtime_ns != y.mtime_ns {
                    Some(ChangeKind::MtimeOnly)
                } else {
                    None
                };
                if let Some(kind) = kind {
                    out.push(Change { path, kind, old: Some(x.clone()), new: Some(y.clone()) });
                }
            }
            (Some(x), Some(y)) if x.name < y.name => {
                i += 1;
                emit_subtree(repo, join(prefix, &x.name), x, ChangeKind::Deleted, out)?;
            }
            (Some(_), Some(y)) => {
                j += 1;
                emit_subtree(repo, join(prefix, &y.name), y, ChangeKind::Added, out)?;
            }
            (Some(x), None) => {
                i += 1;
                emit_subtree(repo, join(prefix, &x.name), x, ChangeKind::Deleted, out)?;
            }
            (None, Some(y)) => {
                j += 1;
                emit_subtree(repo, join(prefix, &y.name), y, ChangeKind::Added, out)?;
            }
            (None, None) => unreachable!(),
        }
    }
    Ok(())
}

/// Diff two root trees. `None` means an empty tree.
pub fn diff_trees(repo: &Repo, a: Option<ObjectId>, b: Option<ObjectId>) -> Result<Vec<Change>> {
    if a == b {
        return Ok(vec![]);
    }
    let ta = a.map(|id| repo.read_tree(&id)).transpose()?.unwrap_or_default();
    let tb = b.map(|id| repo.read_tree(&id)).transpose()?.unwrap_or_default();
    let mut out = Vec::new();
    diff_dir(repo, Path::new(""), &ta, &tb, &mut out)?;
    Ok(out)
}

/// One line of human-facing diff output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayLine {
    /// A added, D deleted, M modified, R renamed, T type changed, m mode, t mtime only
    pub code: char,
    pub path: String,
    pub detail: String,
}

#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub added: usize,
    pub deleted: usize,
    pub modified: usize,
    pub renamed: usize,
    pub other: usize,
    pub mtime_only: usize,
    pub bytes_added: u64,
    pub bytes_removed: u64,
    /// Warnings for review: bulk deletes, folder deletes, truncation.
    pub flags: Vec<String>,
    pub lines: Vec<DisplayLine>,
}

fn is_file(e: &Option<TreeEntry>) -> bool {
    e.as_ref().is_some_and(|e| e.kind == EntryKind::File)
}

fn shown(p: &Path, e: &Option<TreeEntry>) -> String {
    let mut s = p.to_string_lossy().into_owned();
    if e.as_ref().is_some_and(|e| e.kind == EntryKind::Dir) {
        s.push('/');
    }
    s
}

/// Summarize changes for review. `files_before` (if known) sharpens bulk-delete flags.
pub fn summarize(changes: &[Change], files_before: Option<u64>) -> Summary {
    let mut s = Summary::default();

    // Rename detection: a deleted file and an added file with identical content.
    let mut deleted_by_content: HashMap<&[u8], Vec<usize>> = HashMap::new();
    for (i, c) in changes.iter().enumerate() {
        if c.kind == ChangeKind::Deleted && is_file(&c.old) && c.old.as_ref().unwrap().size > 0 {
            deleted_by_content.entry(c.old.as_ref().unwrap().target.as_slice()).or_default().push(i);
        }
    }
    let mut renamed_from: HashMap<usize, usize> = HashMap::new(); // added idx -> deleted idx
    let mut consumed = vec![false; changes.len()];
    for (i, c) in changes.iter().enumerate() {
        if c.kind == ChangeKind::Added && is_file(&c.new) {
            if let Some(v) = deleted_by_content.get_mut(c.new.as_ref().unwrap().target.as_slice()) {
                if let Some(d) = v.pop() {
                    renamed_from.insert(i, d);
                    consumed[d] = true;
                }
            }
        }
    }

    let mut deleted_files_under: HashMap<PathBuf, usize> = HashMap::new();
    for (i, c) in changes.iter().enumerate() {
        if consumed[i] {
            continue;
        }
        let path = shown(&c.path, if c.new.is_some() { &c.new } else { &c.old });
        let line = |code: char, detail: String| DisplayLine { code, path: path.clone(), detail };
        match c.kind {
            ChangeKind::Added => {
                if let Some(&d) = renamed_from.get(&i) {
                    s.renamed += 1;
                    s.lines.push(DisplayLine {
                        code: 'R',
                        path: format!("{} -> {}", changes[d].path.display(), c.path.display()),
                        detail: String::new(),
                    });
                    continue;
                }
                if is_file(&c.new) {
                    s.added += 1;
                    s.bytes_added += c.new.as_ref().unwrap().size;
                }
                s.lines.push(line('A', String::new()));
            }
            ChangeKind::Deleted => {
                if is_file(&c.old) {
                    s.deleted += 1;
                    s.bytes_removed += c.old.as_ref().unwrap().size;
                    for anc in c.path.ancestors().skip(1) {
                        if !anc.as_os_str().is_empty() {
                            *deleted_files_under.entry(anc.to_path_buf()).or_default() += 1;
                        }
                    }
                }
                s.lines.push(line('D', String::new()));
            }
            ChangeKind::Modified => {
                s.modified += 1;
                let (o, n) = (c.old.as_ref().unwrap(), c.new.as_ref().unwrap());
                if o.kind == EntryKind::File && o.size > 0 && n.size == 0 {
                    s.flags.push(format!("file emptied: {} ({} bytes → 0)", c.path.display(), o.size));
                }
                s.lines.push(line('M', format!("{} → {} bytes", o.size, n.size)));
            }
            ChangeKind::TypeChanged => {
                s.other += 1;
                s.lines.push(line('T', String::new()));
            }
            ChangeKind::ModeChanged => {
                s.other += 1;
                let (o, n) = (c.old.as_ref().unwrap(), c.new.as_ref().unwrap());
                s.lines.push(line('m', format!("{:o} → {:o}", o.mode, n.mode)));
            }
            ChangeKind::MtimeOnly => {
                s.mtime_only += 1;
            }
        }
    }

    // Destructive-change flags.
    let bulk = match files_before {
        Some(n) if n > 0 => s.deleted >= 20 || (s.deleted >= 5 && s.deleted as u64 * 4 >= n),
        _ => s.deleted >= 20,
    };
    let pct = |n_changed: usize| {
        files_before
            .filter(|&n| n > 0)
            .map(|n| format!(" ({:.0}% of files)", n_changed as f64 * 100.0 / n as f64))
            .unwrap_or_default()
    };
    // Overwriting many files is as destructive as deleting them.
    let bulk_rewrite = match files_before {
        Some(n) if n > 0 => s.modified >= 20 || (s.modified >= 5 && s.modified as u64 * 4 >= n),
        _ => s.modified >= 20,
    };
    if bulk_rewrite {
        s.flags.insert(0, format!("bulk rewrite: {} files overwritten{}", s.modified, pct(s.modified)));
    }
    if bulk {
        s.flags.insert(0, format!("bulk delete: {} files{}", s.deleted, pct(s.deleted)));
    }
    // Flag only the top-most deleted folder of each deleted subtree.
    let deleted_dirs: std::collections::HashSet<&Path> = changes
        .iter()
        .filter(|c| c.kind == ChangeKind::Deleted && c.old.as_ref().is_some_and(|e| e.kind == EntryKind::Dir))
        .map(|c| c.path.as_path())
        .collect();
    let mut dir_flags: Vec<(PathBuf, usize)> = deleted_dirs
        .iter()
        .filter(|p| !p.ancestors().skip(1).any(|a| deleted_dirs.contains(a)))
        .map(|p| (p.to_path_buf(), deleted_files_under.get(*p).copied().unwrap_or(0)))
        .filter(|(_, n)| *n >= 10)
        .collect();
    dir_flags.sort();
    for (p, n) in dir_flags {
        s.flags.push(format!("folder deleted: {}/ ({n} files)", p.display()));
    }
    s
}
