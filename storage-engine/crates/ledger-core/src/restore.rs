//! Restore a folder (or selected paths) to a commit (§8.4).
//!
//! Restore never rewrites history: it takes a checkpoint first, applies the
//! changes with atomic renames, then records the result as a new commit, so an
//! undo can itself be undone. The result is verified against the target tree.

use crate::diff::{diff_trees, Change, ChangeKind};
use crate::id::ObjectId;
use crate::objects::{Author, EntryKind, TreeEntry};
use crate::platform::{self, NameRules, PlaceholderRecord};
use crate::repo::{IgnoreRules, Repo, SnapshotOptions};
use crate::store::ObjectStore;
use anyhow::{bail, Context, Result};
use std::cmp::Reverse;
use std::collections::HashSet;
use std::fs;
use std::io::BufWriter;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Debug)]
pub struct RestoreOptions {
    pub target: ObjectId,
    /// Restrict to these relative paths (files or folders). Empty = everything.
    pub paths: Vec<PathBuf>,
    pub message: Option<String>,
    pub session: Option<u64>,
}

#[derive(Debug)]
pub struct RestoreOutcome {
    /// Snapshot taken just before restoring (None if nothing had changed since HEAD).
    pub checkpoint: Option<ObjectId>,
    /// The commit recording the restored state (None if nothing needed restoring).
    pub commit: Option<ObjectId>,
    pub applied: usize,
    /// The folder now matches the target (for the selected paths), apart
    /// from paths excluded by `.ledgerignore`.
    pub verified: bool,
    /// Differences left alone because `.ledgerignore` excludes those paths.
    pub ignored: usize,
}

static TMP: AtomicU64 = AtomicU64::new(0);

fn remove_any(p: &Path) -> Result<()> {
    match fs::symlink_metadata(p) {
        Ok(md) if md.is_dir() => fs::remove_dir_all(p).with_context(|| format!("removing {}", p.display())),
        Ok(_) => fs::remove_file(p).with_context(|| format!("removing {}", p.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

fn set_mtime(p: &Path, e: &TreeEntry) -> Result<()> {
    if let Some(ns) = e.mtime_ns {
        let ft = filetime::FileTime::from_unix_time(ns.div_euclid(1_000_000_000), ns.rem_euclid(1_000_000_000) as u32);
        filetime::set_file_mtime(p, ft)?;
    }
    Ok(())
}

fn write_file(store: &ObjectStore, ledger_dir: &Path, e: &TreeEntry, dest: &Path) -> Result<()> {
    let manifest = e.object_id().context("file entry without manifest")?;
    let dir = dest.parent().context("destination has no parent")?;
    fs::create_dir_all(dir)?;
    // Stage in `.ledger/tmp` so a restore killed midway leaves nothing in the
    // user's folder (and nothing a snapshot would record). A rename can't
    // cross filesystems, so if `dest` is on another mount, stage beside it.
    let name = format!(".ledger-restore-{}-{}", std::process::id(), TMP.fetch_add(1, Ordering::Relaxed));
    let staging = ledger_dir.join("tmp");
    let same_fs = |a: &Path, b: &Path| match (fs::metadata(a), fs::metadata(b)) {
        (Ok(x), Ok(y)) => x.dev() == y.dev(),
        _ => false,
    };
    let tmp = if fs::create_dir_all(&staging).is_ok() && same_fs(&staging, dir) {
        staging.join(name)
    } else {
        dir.join(name)
    };
    let res = (|| -> Result<()> {
        let f = fs::File::create(&tmp)?;
        let mut w = BufWriter::new(f);
        crate::repo::write_file_content(store, &manifest, &mut w)?;
        let f = w.into_inner().map_err(|e| e.into_error())?;
        f.sync_all()?;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(e.mode))?;
        if fs::symlink_metadata(dest).is_ok_and(|m| m.is_dir()) {
            fs::remove_dir_all(dest)?;
        }
        fs::rename(&tmp, dest)?;
        set_mtime(dest, e)
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res.with_context(|| format!("restoring {}", dest.display()))
}

/// Apply diff changes (from the current tree to a target tree) to the folder.
pub fn apply_changes(repo: &Repo, changes: &[Change]) -> Result<usize> {
    let root = repo.root().to_path_buf();
    let depth = |c: &&Change| c.path.components().count();

    let mut removals: Vec<&Change> =
        changes.iter().filter(|c| matches!(c.kind, ChangeKind::Deleted | ChangeKind::TypeChanged)).collect();
    removals.sort_by_key(|c| Reverse(depth(c)));
    for c in &removals {
        remove_any(&root.join(&c.path))?;
    }

    let mut creations: Vec<&Change> = changes.iter().filter(|c| c.new.is_some()).collect();
    creations.sort_by_key(depth);
    // Directories first, shallowest first (owner-writable until the end, so
    // their contents can be written).
    for c in creations.iter().filter(|c| c.new.as_ref().is_some_and(|e| e.kind == EntryKind::Dir)) {
        let e = c.new.as_ref().unwrap();
        let p = root.join(&c.path);
        fs::create_dir_all(&p)?;
        fs::set_permissions(&p, fs::Permissions::from_mode(e.mode | 0o700))?;
    }
    // Then files and symlinks, in parallel: each touches only its own path,
    // and every file still goes temp file → fsync → atomic rename. A large
    // change set was otherwise bound by one fsync at a time (real-data F6).
    use rayon::prelude::*;
    let (store, ledger_dir) = (&repo.store, repo.ledger_dir());
    creations
        .par_iter()
        .filter(|c| c.new.as_ref().is_some_and(|e| e.kind != EntryKind::Dir))
        .try_for_each(|c| -> Result<()> {
            let e = c.new.as_ref().unwrap();
            let p = root.join(&c.path);
            match e.kind {
                EntryKind::Dir => unreachable!(),
                EntryKind::File => match c.kind {
                    // A mode change can hide an mtime change too (diff reports the
                    // most significant difference only), so restore both.
                    ChangeKind::ModeChanged => {
                        fs::set_permissions(&p, fs::Permissions::from_mode(e.mode))?;
                        set_mtime(&p, e)
                    }
                    ChangeKind::MtimeOnly => set_mtime(&p, e),
                    _ => write_file(store, &ledger_dir, e, &p),
                },
                EntryKind::Symlink => {
                    if let Some(parent) = p.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    remove_any(&p)?;
                    std::os::unix::fs::symlink(std::ffi::OsStr::from_bytes(&e.target), &p)
                        .with_context(|| format!("creating symlink {}", p.display()))
                }
            }
        })?;

    // Final directory modes, deepest first, after their contents are written.
    let mut dirs: Vec<&&Change> =
        creations.iter().filter(|c| c.new.as_ref().is_some_and(|e| e.kind == EntryKind::Dir)).collect();
    dirs.sort_by_key(|c| Reverse(c.path.components().count()));
    for c in dirs {
        let e = c.new.as_ref().unwrap();
        fs::set_permissions(root.join(&c.path), fs::Permissions::from_mode(e.mode))?;
    }
    Ok(removals.len() + creations.len())
}

fn path_selected(paths: &[PathBuf], p: &Path) -> bool {
    paths.is_empty() || paths.iter().any(|sel| p == sel || p.starts_with(sel))
}

/// The changes a restore of `paths` applies: those at or under a selected
/// path, plus the changes that turn a selected path's ancestors back into
/// directories. Without the latter, a parent that is now missing would be
/// recreated with default permissions, and a parent that is now a symlink
/// would be written *through*, putting files outside the folder.
fn select_changes(changes: Vec<Change>, paths: &[PathBuf]) -> Vec<Change> {
    if paths.is_empty() {
        return changes;
    }
    let needed: HashSet<PathBuf> = changes
        .iter()
        .filter(|c| c.new.is_some() && path_selected(paths, &c.path))
        .flat_map(|c| c.path.ancestors().skip(1).map(Path::to_path_buf))
        .collect();
    changes
        .into_iter()
        .filter(|c| {
            path_selected(paths, &c.path)
                || (needed.contains(&c.path)
                    && matches!(c.kind, ChangeKind::Added | ChangeKind::TypeChanged)
                    && c.new.as_ref().is_some_and(|e| e.kind == EntryKind::Dir))
        })
        .collect()
}

/// Remove temp files left in `.ledger/tmp` by an interrupted restore. Safe
/// because the repository lock is held: no other restore is writing there.
fn clear_staging(repo: &Repo) {
    if let Ok(entries) = fs::read_dir(repo.ledger_dir().join("tmp")) {
        for e in entries.flatten() {
            let _ = fs::remove_file(e.path());
        }
    }
}

/// Refused before anything is written (PLAT-2, RES-10/PLAT-8).
#[derive(Debug)]
pub enum RestoreRefusal {
    /// The restore would write, delete or replace cloud placeholders.
    Placeholders(Vec<PathBuf>),
    /// Target names collide on the destination filesystem.
    NameCollisions(Vec<String>),
}

impl std::fmt::Display for RestoreRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let list = |f: &mut std::fmt::Formatter<'_>, items: Vec<String>| -> std::fmt::Result {
            for i in items.iter().take(20) {
                write!(f, "\n  {i}")?;
            }
            if items.len() > 20 {
                write!(f, "\n  … {} more", items.len() - 20)?;
            }
            Ok(())
        };
        match self {
            RestoreRefusal::Placeholders(p) => {
                write!(
                    f,
                    "cannot restore safely: {} change(s) would overwrite or delete cloud files that are not downloaded \
                     on this computer (iCloud/Dropbox/OneDrive placeholders). Nothing was changed. Download them first \
                     (Finder: \"Download Now\") and retry, or pass --overwrite-cloud-placeholders to replace them anyway \
                     (a placeholder never recorded by Ledger cannot be brought back by Ledger):",
                    p.len()
                )?;
                list(f, p.iter().map(|p| p.display().to_string()).collect())
            }
            RestoreRefusal::NameCollisions(c) => {
                write!(
                    f,
                    "cannot restore: {} name collision(s) on this filesystem, which treats names differing only in \
                     letter case or Unicode form as the same file. Restoring would overwrite one file with another. \
                     Nothing was changed. Rename one of each pair in a copy, or restore to a case-sensitive volume:",
                    c.len()
                )?;
                list(f, c.clone())
            }
        }
    }
}

impl std::error::Error for RestoreRefusal {}

/// Checks run after the checkpoint and before the first write.
fn check_platform_safety(repo: &Repo, pre_tree: &ObjectId, placeholders: &[(PathBuf, PlaceholderRecord)], changes: &[Change]) -> Result<()> {
    if !repo.platform.allow_placeholder_overwrite && !placeholders.is_empty() {
        let ph: Vec<PathBuf> = placeholders.iter().map(|(p, _)| p.clone()).collect();
        let hit: Vec<PathBuf> = platform::placeholder_conflicts(changes, &ph).into_iter().map(Path::to_path_buf).collect();
        if !hit.is_empty() {
            return Err(RestoreRefusal::Placeholders(hit).into());
        }
    }
    let rules = match repo.platform.name_rules {
        Some(r) => r,
        None => destination_name_rules(repo)?,
    };
    let collisions = platform::restore_collisions(repo, pre_tree, changes, rules)?;
    if !collisions.is_empty() {
        return Err(RestoreRefusal::NameCollisions(collisions).into());
    }
    Ok(())
}

/// Probe how the folder's filesystem compares names: in the store's `tmp`
/// if that is on the same filesystem as the folder, else in the folder root
/// (a hidden file, removed at once).
fn destination_name_rules(repo: &Repo) -> Result<NameRules> {
    let staging = repo.ledger_dir().join("tmp");
    let _ = fs::create_dir_all(&staging);
    let same = matches!((fs::metadata(&staging), fs::metadata(repo.root())), (Ok(a), Ok(b)) if a.dev() == b.dev());
    let dir = if same { staging } else { repo.root().to_path_buf() };
    platform::probe_name_rules(&dir).with_context(|| format!("probing filename rules in {}", dir.display()))
}

pub fn restore(repo: &mut Repo, opts: &RestoreOptions) -> Result<RestoreOutcome> {
    clear_staging(repo);
    let target = repo.read_commit(&opts.target)?;
    let target_tree = target.tree_id();

    let mut pre_opts = SnapshotOptions::new("checkpoint before restore", Author::system());
    pre_opts.session = opts.session;
    let pre = repo.snapshot(&pre_opts)?;
    if !pre.skipped.is_empty() {
        bail!(
            "cannot restore safely: {} path(s) could not be read (first: {}: {}). Fix access and retry.",
            pre.skipped.len(),
            pre.skipped[0].0.display(),
            pre.skipped[0].1
        );
    }

    // A selected path in neither tree is almost certainly a typo or a path
    // relative to the wrong directory; "already matches" would hide that.
    for p in &opts.paths {
        if repo.lookup(&target_tree, p)?.is_none() && repo.lookup(&pre.tree, p)?.is_none() {
            bail!("{} is not in snapshot {} or in the folder", p.display(), opts.target.short());
        }
    }
    // Ignored paths are not managed by ledger: never write or delete them,
    // even if the target snapshot (taken under older rules) contains them.
    let rules = IgnoreRules::load(repo.root())?;
    let not_ignored = |c: &Change| {
        let dir = [&c.new, &c.old].iter().any(|e| e.as_ref().is_some_and(|e| e.kind == EntryKind::Dir));
        !rules.is_ignored(&c.path, dir)
    };
    let (changes, ignored): (Vec<Change>, Vec<Change>) =
        select_changes(diff_trees(repo, Some(pre.tree), Some(target_tree))?, &opts.paths).into_iter().partition(not_ignored);
    let ignored = ignored.len();
    if changes.is_empty() {
        return Ok(RestoreOutcome { checkpoint: pre.commit, commit: None, applied: 0, verified: true, ignored });
    }
    check_platform_safety(repo, &pre.tree, &pre.placeholders, &changes)?;
    let applied = apply_changes(repo, &changes)?;

    let scope = if opts.paths.is_empty() {
        "all".to_string()
    } else {
        opts.paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(",")
    };
    let mut post_opts = SnapshotOptions::new(
        opts.message.clone().unwrap_or_else(|| format!("restore to {}", opts.target.short())),
        Author::system(),
    );
    post_opts.session = opts.session;
    post_opts.meta = vec![("restore_of".into(), opts.target.to_string()), ("restore_paths".into(), scope.clone())];
    let post = repo.snapshot(&post_opts)?;

    let remaining: Vec<Change> = diff_trees(repo, Some(post.tree), Some(target_tree))?
        .into_iter()
        .filter(|c| path_selected(&opts.paths, &c.path))
        .filter(not_ignored)
        .collect();
    let verified = remaining.is_empty();
    repo.meta.append_event(
        "restore",
        &format!(
            "target={} paths={scope} checkpoint={} commit={} applied={applied} verified={verified}",
            opts.target,
            pre.commit.map(|c| c.to_string()).unwrap_or_else(|| "-".into()),
            post.commit.map(|c| c.to_string()).unwrap_or_else(|| "-".into()),
        ),
    )?;
    Ok(RestoreOutcome { checkpoint: pre.commit, commit: post.commit, applied, verified, ignored })
}
