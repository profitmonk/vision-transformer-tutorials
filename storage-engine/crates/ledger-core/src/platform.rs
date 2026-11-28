//! Platform interaction: cloud sync engines and OS services (REQUIREMENTS §11).
//!
//! This module is the single source of truth for questions like "is this
//! path managed by iCloud/Dropbox/OneDrive/Google Drive?" (PLAT-1, PLAT-4) and
//! "is this file an evicted cloud placeholder that must not be read?"
//! (PLAT-2, SRCH-6). Snapshot, restore, sync and indexing all call the same
//! predicates so they can't drift apart.
//!
//! The decision logic is in pure functions that take everything they need as
//! arguments (home directory, stat flags, name rules), so it is unit-tested on
//! any OS. Only the thin probes that read macOS-specific state are behind
//! `cfg(target_os = "macos")`.

use crate::diff::{Change, ChangeKind};
use crate::id::ObjectId;
use crate::objects::{EntryKind, TreeEntry};
use crate::repo::Repo;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs;
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use unicode_normalization::UnicodeNormalization;

// ---------------------------------------------------------------------------
// Per-machine data directory (never inside a synced folder).
// ---------------------------------------------------------------------------

/// Environment variable overriding the per-machine data directory (tests,
/// unusual setups). Must not point into a synced folder.
pub const DATA_DIR_ENV: &str = "LEDGER_DATA_DIR";

/// The per-machine data directory: registry of external stores, default
/// store location and this machine's id.
///
/// - `$LEDGER_DATA_DIR` if set;
/// - macOS: `~/Library/Application Support/Ledger` (not synced by iCloud);
/// - elsewhere: `$XDG_DATA_HOME/ledger`, else `~/.local/share/ledger`.
pub fn data_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os(DATA_DIR_ENV).filter(|d| !d.is_empty()) {
        return Some(PathBuf::from(d));
    }
    let home = std::env::var_os("HOME").filter(|h| !h.is_empty()).map(PathBuf::from);
    if cfg!(target_os = "macos") {
        return home.map(|h| h.join("Library/Application Support/Ledger"));
    }
    if let Some(x) = std::env::var_os("XDG_DATA_HOME").filter(|x| !x.is_empty()) {
        return Some(PathBuf::from(x).join("ledger"));
    }
    home.map(|h| h.join(".local/share/ledger"))
}

/// Read 16 random bytes as 32 hex characters.
pub(crate) fn random_hex16() -> Result<String> {
    let mut b = [0u8; 16];
    fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).context("reading /dev/urandom")?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

/// This machine's id: random, created once in the data directory. Because
/// the data directory is never synced, two Macs signed into the same Apple ID
/// always have different ids, while a Migration Assistant copy of a Mac keeps
/// its id (it is the same user's data moving machines).
pub fn machine_id(data_dir: &Path) -> Result<String> {
    let p = data_dir.join("machine-id");
    if let Ok(s) = fs::read_to_string(&p) {
        let s = s.trim();
        if s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(s.to_string());
        }
    }
    fs::create_dir_all(data_dir).with_context(|| format!("creating {}", data_dir.display()))?;
    let id = random_hex16()?;
    write_atomic(&p, format!("{id}\n").as_bytes())?;
    // Another process may have won the race; use whatever is on disk now.
    Ok(fs::read_to_string(&p)?.trim().to_string())
}

static TMP: AtomicU64 = AtomicU64::new(0);

/// Temp file + fsync + rename + directory fsync.
pub(crate) fn write_atomic(p: &Path, data: &[u8]) -> Result<()> {
    let dir = p.parent().context("path has no parent")?;
    let tmp = dir.join(format!(".tmp-{}-{}", std::process::id(), TMP.fetch_add(1, Ordering::Relaxed)));
    let res = (|| -> Result<()> {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
        fs::rename(&tmp, p)?;
        fs::File::open(dir)?.sync_all()?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res.with_context(|| format!("writing {}", p.display()))
}

// ---------------------------------------------------------------------------
// Sync-engine detection (PLAT-1, PLAT-4).
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Provider {
    /// `~/Library/Mobile Documents/` (iCloud Drive, including app folders).
    ICloudDrive,
    /// `~/Desktop` or `~/Documents` with "Desktop & Documents Folders" on.
    ICloudDesktopDocuments,
    Dropbox,
    OneDrive,
    GoogleDrive,
    Box,
    /// Another File Provider under `~/Library/CloudStorage/<name>`.
    FileProvider(String),
}

impl Provider {
    pub fn name(&self) -> String {
        match self {
            Provider::ICloudDrive => "iCloud Drive".into(),
            Provider::ICloudDesktopDocuments => "iCloud Drive (Desktop & Documents)".into(),
            Provider::Dropbox => "Dropbox".into(),
            Provider::OneDrive => "OneDrive".into(),
            Provider::GoogleDrive => "Google Drive".into(),
            Provider::Box => "Box".into(),
            Provider::FileProvider(n) => format!("a cloud storage provider ({n})"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Certainty {
    /// The path is inside a provider's folder.
    Synced,
    /// The path may be synced, and Ledger can't tell for sure: `~/Desktop`
    /// and `~/Documents` when the iCloud "Desktop & Documents" setting can't
    /// be read. Treated like `Synced` for store placement.
    PossiblySynced,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyncInfo {
    pub provider: Provider,
    pub certainty: Certainty,
    /// The provider-managed folder that contains the path.
    pub sync_root: PathBuf,
}

impl SyncInfo {
    pub fn describe(&self) -> String {
        match self.certainty {
            Certainty::Synced => format!("{} is synced by {}", self.sync_root.display(), self.provider.name()),
            Certainty::PossiblySynced => format!(
                "{} may be synced by {} (Ledger can't tell whether that setting is on)",
                self.sync_root.display(),
                self.provider.name()
            ),
        }
    }
}

/// Facts about the machine that `classify_sync_path` needs. Gathered by
/// [`SyncContext::current`]; constructed by hand in tests.
#[derive(Clone, Debug, Default)]
pub struct SyncContext {
    pub home: Option<PathBuf>,
    /// Compare path components case-insensitively (macOS default volumes).
    pub case_insensitive: bool,
    /// Whether iCloud "Desktop & Documents Folders" is on: `Some(true/false)`
    /// if known, `None` if it can't be determined (then Desktop/Documents
    /// count as possibly synced).
    pub desktop_documents_in_icloud: Option<bool>,
    /// Dropbox folders configured somewhere other than `~/Dropbox*`
    /// (from `~/.dropbox/info.json`).
    pub dropbox_roots: Vec<PathBuf>,
    /// Apply the macOS-only locations (`~/Library/...`, Desktop/Documents).
    pub macos: bool,
}

impl SyncContext {
    pub fn current() -> SyncContext {
        let home = std::env::var_os("HOME").filter(|h| !h.is_empty()).map(PathBuf::from);
        let dropbox_roots = home.as_deref().map(dropbox_roots_from_info).unwrap_or_default();
        SyncContext {
            desktop_documents_in_icloud: home.as_deref().and_then(desktop_documents_in_icloud),
            home,
            case_insensitive: cfg!(target_os = "macos"),
            dropbox_roots,
            macos: cfg!(target_os = "macos"),
        }
    }
}

/// Is `path` (or an ancestor) managed by a cloud sync engine? The canonical
/// helper for PLAT-1 (store placement) and PLAT-4 (Ledger sync refuses
/// folders another engine manages). `path` should be absolute and canonical.
pub fn sync_engine_for(path: &Path) -> Option<SyncInfo> {
    let p = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    classify_sync_path(&p, &SyncContext::current())
}

fn comp_eq(a: &OsStr, b: &str, ci: bool) -> bool {
    if ci {
        a.to_string_lossy().nfd().collect::<String>().to_lowercase() == b.nfd().collect::<String>().to_lowercase()
    } else {
        a == OsStr::new(b)
    }
}

/// Strip `base` from `path` component-wise; returns the remaining components.
fn strip<'a>(path: &'a Path, base: &Path, ci: bool) -> Option<Vec<&'a OsStr>> {
    let mut pc = path.components();
    for b in base.components() {
        let p = pc.next()?;
        if !comp_eq(p.as_os_str(), &b.as_os_str().to_string_lossy(), ci) {
            return None;
        }
    }
    Some(pc.map(|c| c.as_os_str()).collect())
}

/// Pure classification (see [`sync_engine_for`]).
pub fn classify_sync_path(path: &Path, cx: &SyncContext) -> Option<SyncInfo> {
    let ci = cx.case_insensitive;
    for root in &cx.dropbox_roots {
        if strip(path, root, ci).is_some() {
            return Some(SyncInfo { provider: Provider::Dropbox, certainty: Certainty::Synced, sync_root: root.clone() });
        }
    }
    let home = cx.home.as_deref()?;
    let rest = strip(path, home, ci)?;
    let first = rest.first().map(|s| s.to_string_lossy().into_owned())?;
    let at = |n: usize| home.join(rest[..n].iter().collect::<PathBuf>());
    let synced = |provider, n| Some(SyncInfo { provider, certainty: Certainty::Synced, sync_root: at(n) });
    let lower = first.to_lowercase();

    if cx.macos && comp_eq(rest[0], "Library", ci) && rest.len() >= 2 {
        if comp_eq(rest[1], "Mobile Documents", ci) {
            return synced(Provider::ICloudDrive, 2);
        }
        if comp_eq(rest[1], "CloudStorage", ci) && rest.len() >= 3 {
            let name = rest[2].to_string_lossy().into_owned();
            let l = name.to_lowercase();
            let provider = if l.starts_with("dropbox") {
                Provider::Dropbox
            } else if l.starts_with("onedrive") {
                Provider::OneDrive
            } else if l.starts_with("googledrive") {
                Provider::GoogleDrive
            } else if l.starts_with("box") {
                Provider::Box
            } else if l.starts_with("icloud") {
                Provider::ICloudDrive
            } else {
                Provider::FileProvider(name)
            };
            return synced(provider, 3);
        }
        return None;
    }
    if cx.macos && (comp_eq(rest[0], "Desktop", ci) || comp_eq(rest[0], "Documents", ci)) {
        return match cx.desktop_documents_in_icloud {
            Some(false) => None,
            Some(true) => synced(Provider::ICloudDesktopDocuments, 1),
            None => Some(SyncInfo {
                provider: Provider::ICloudDesktopDocuments,
                certainty: Certainty::PossiblySynced,
                sync_root: at(1),
            }),
        };
    }
    // Legacy (pre-File Provider) client folders, on any OS.
    if lower == "dropbox" || lower.starts_with("dropbox (") {
        return synced(Provider::Dropbox, 1);
    }
    if lower == "onedrive" || lower.starts_with("onedrive -") || lower.starts_with("onedrive-") {
        return synced(Provider::OneDrive, 1);
    }
    if lower == "google drive" || lower == "googledrive" || lower == "my drive" {
        return synced(Provider::GoogleDrive, 1);
    }
    if lower == "box" || lower == "box sync" {
        return synced(Provider::Box, 1);
    }
    None
}

/// Dropbox records its folder locations in `~/.dropbox/info.json`, as
/// `"path": "/Users/me/Dropbox (Team)"` entries. A tiny scanner, not a JSON
/// parser: anything it can't read is simply not reported.
pub fn dropbox_roots_from_info(home: &Path) -> Vec<PathBuf> {
    let Ok(s) = fs::read_to_string(home.join(".dropbox/info.json")) else { return vec![] };
    parse_dropbox_info(&s)
}

pub fn parse_dropbox_info(s: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(i) = rest.find("\"path\"") {
        rest = &rest[i + 6..];
        let Some(q) = rest.trim_start().strip_prefix(':').map(str::trim_start) else { continue };
        let Some(q) = q.strip_prefix('"') else { continue };
        let mut val = String::new();
        let mut chars = q.chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => break,
                '\\' => match chars.next() {
                    Some('/') => val.push('/'),
                    Some('\\') => val.push('\\'),
                    Some('"') => val.push('"'),
                    _ => {}
                },
                c => val.push(c),
            }
        }
        if val.starts_with('/') {
            out.push(PathBuf::from(val));
        }
    }
    out
}

/// Whether iCloud "Desktop & Documents Folders" is on, if determinable.
///
/// When the setting is on, iCloud Drive's root contains `Desktop` and
/// `Documents` entries standing for the home folders (macOS 10.12+). Their
/// presence is good evidence; their absence is not proof (iCloud may not
/// have finished setting up), so absence returns `None` ("possibly synced"),
/// not `Some(false)`. Users can set `LEDGER_ICLOUD_DESKTOP_DOCUMENTS=0|1`
/// to state the setting explicitly.
pub fn desktop_documents_in_icloud(home: &Path) -> Option<bool> {
    match std::env::var("LEDGER_ICLOUD_DESKTOP_DOCUMENTS").as_deref() {
        Ok("0") => return Some(false),
        Ok("1") => return Some(true),
        _ => {}
    }
    if !cfg!(target_os = "macos") {
        return Some(false);
    }
    let docs = home.join("Library/Mobile Documents/com~apple~CloudDocs");
    if fs::symlink_metadata(docs.join("Desktop")).is_ok() || fs::symlink_metadata(docs.join("Documents")).is_ok() {
        return Some(true);
    }
    None
}

// ---------------------------------------------------------------------------
// Cloud placeholders ("dataless" files) (PLAT-2, SRCH-6).
// ---------------------------------------------------------------------------

/// `SF_DATALESS` from macOS `<sys/stat.h>` (10.15+): "file is dataless
/// object". Set on files (and directories) whose content a File Provider
/// (iCloud Drive, Dropbox, OneDrive, Google Drive …) has evicted; opening
/// and reading such a file makes the provider download it.
pub const SF_DATALESS: u32 = 0x4000_0000;

/// Pure predicate over `st_flags`.
pub fn flags_are_dataless(st_flags: u32) -> bool {
    st_flags & SF_DATALESS != 0
}

/// Is this (lstat) metadata a cloud placeholder whose content is not on disk?
/// Never opens the file. Always false on systems without dataless files.
///
/// Indexing/search (SRCH-6) MUST call this before opening a file.
#[allow(unused_variables)]
pub fn is_dataless(md: &fs::Metadata) -> bool {
    #[cfg(target_os = "macos")]
    {
        use std::os::macos::fs::MetadataExt as _;
        return flags_are_dataless(md.st_flags());
    }
    #[allow(unreachable_code)]
    false
}

/// Pre-Sonoma iCloud Drive replaced an evicted file `name` by a hidden stub
/// `.name.icloud`. Returns `name` for a stub's file name.
pub fn legacy_icloud_stub_target(file_name: &OsStr) -> Option<&OsStr> {
    let b = file_name.as_bytes();
    let inner = b.strip_prefix(b".")?.strip_suffix(b".icloud")?;
    (!inner.is_empty()).then(|| OsStr::from_bytes(inner))
}

/// How a snapshot records a placeholder it must not read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlaceholderRecord {
    /// Its stat still matches the scan cache: the cached content is current.
    Cached,
    /// Recorded as the previous snapshot's version (content unknown now,
    /// typically identical: eviction doesn't change content).
    PreviousVersion,
    /// No earlier version of the right type: not recorded in this snapshot.
    /// It is NOT treated as deleted: restore refuses to touch it.
    NotRecorded,
}

/// The PLAT-2 decision. `cache_matches`: the scan cache holds this exact
/// stat (and the store has the manifest). `prev`: the entry at the same path
/// in the previous snapshot. Never reads the file.
pub fn placeholder_decision(cache_matches: bool, prev: Option<&TreeEntry>, is_dir: bool) -> PlaceholderRecord {
    let want = if is_dir { EntryKind::Dir } else { EntryKind::File };
    if cache_matches && !is_dir {
        PlaceholderRecord::Cached
    } else if prev.is_some_and(|p| p.kind == want) {
        PlaceholderRecord::PreviousVersion
    } else {
        PlaceholderRecord::NotRecorded
    }
}

/// Platform behaviour a repository handle applies. Defaults are right for
/// the running OS; tests override the probes to simulate macOS on Linux.
#[derive(Clone)]
pub struct PlatformPolicy {
    /// Decides whether a walked entry is a cloud placeholder. Gets the
    /// absolute path and its lstat metadata; MUST NOT open the file.
    pub placeholder_probe: fn(&Path, &fs::Metadata) -> bool,
    /// Treat `.name.icloud` stubs as placeholders for `name` (macOS default).
    pub legacy_icloud_stubs: bool,
    /// Restore may overwrite or delete cloud placeholders (explicit user
    /// confirmation, `--overwrite-cloud-placeholders`).
    pub allow_placeholder_overwrite: bool,
    /// Override the destination filesystem's name rules (tests); `None`
    /// probes the filesystem at restore time.
    pub name_rules: Option<NameRules>,
}

fn default_probe(_: &Path, md: &fs::Metadata) -> bool {
    is_dataless(md)
}

impl Default for PlatformPolicy {
    fn default() -> Self {
        PlatformPolicy {
            placeholder_probe: default_probe,
            legacy_icloud_stubs: cfg!(target_os = "macos"),
            allow_placeholder_overwrite: false,
            name_rules: None,
        }
    }
}

/// Changes a restore must not apply without confirmation because they would
/// write, delete or replace a placeholder (or something inside one).
pub fn placeholder_conflicts<'a>(changes: &'a [Change], placeholders: &[PathBuf]) -> Vec<&'a Path> {
    changes
        .iter()
        .filter(|c| {
            placeholders.iter().any(|p| {
                // At the placeholder, inside a placeholder directory, or an
                // ancestor being removed/replaced (which removes it too).
                c.path == *p
                    || c.path.starts_with(p)
                    || (p.starts_with(&c.path) && matches!(c.kind, ChangeKind::Deleted | ChangeKind::TypeChanged))
            })
        })
        .map(|c| c.path.as_path())
        .collect()
}

// ---------------------------------------------------------------------------
// Name collisions on case-insensitive / normalising filesystems (RES-10).
// ---------------------------------------------------------------------------

/// How a filesystem compares names.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NameRules {
    /// `README` and `readme` name the same file (APFS/HFS+ default, exFAT,
    /// NTFS, ext4 casefold).
    pub case_insensitive: bool,
    /// NFC `é` (U+00E9) and NFD `e` + U+0301 name the same file (APFS, HFS+).
    pub normalization_insensitive: bool,
}

impl NameRules {
    pub const EXACT: NameRules = NameRules { case_insensitive: false, normalization_insensitive: false };
    pub const MACOS: NameRules = NameRules { case_insensitive: true, normalization_insensitive: true };
}

/// The key two names collide on under `rules` (equal keys = same file).
pub fn name_key(name: &[u8], rules: NameRules) -> Vec<u8> {
    match std::str::from_utf8(name) {
        Ok(s) => {
            let mut s: String = if rules.normalization_insensitive || rules.case_insensitive {
                s.nfd().collect()
            } else {
                s.to_string()
            };
            if rules.case_insensitive {
                // Case folding, approximated by lowercasing; renormalise
                // because lowercasing can produce composed characters.
                s = s.to_lowercase().nfd().collect();
            }
            s.into_bytes()
        }
        Err(_) if rules.case_insensitive => name.to_ascii_lowercase(),
        Err(_) => name.to_vec(),
    }
}

/// Groups of distinct names (within one directory) that collide under
/// `rules`. Each group is sorted; groups are sorted.
pub fn find_collisions<'a>(names: impl IntoIterator<Item = &'a [u8]>, rules: NameRules) -> Vec<Vec<Vec<u8>>> {
    let mut by_key: HashMap<Vec<u8>, Vec<Vec<u8>>> = HashMap::new();
    for n in names {
        let g = by_key.entry(name_key(n, rules)).or_default();
        if !g.iter().any(|x| x == n) {
            g.push(n.to_vec());
        }
    }
    let mut out: Vec<Vec<Vec<u8>>> = by_key
        .into_values()
        .filter(|g| g.len() > 1)
        .map(|mut g| {
            g.sort();
            g
        })
        .collect();
    out.sort();
    out
}

static PROBE: AtomicU64 = AtomicU64::new(0);

/// Find out how the filesystem holding `dir` compares names, by creating a
/// file with an NFC `é` and looking it up under a case-flipped and an NFD
/// spelling. The file is removed before returning.
pub fn probe_name_rules(dir: &Path) -> std::io::Result<NameRules> {
    let n = PROBE.fetch_add(1, Ordering::Relaxed);
    let stem = format!("ledger-name-probe-{}-{n}-", std::process::id());
    let created = dir.join(format!(".{stem}\u{e9}"));
    let upper = dir.join(format!(".{}\u{e9}", stem.to_uppercase()));
    let nfd = dir.join(format!(".{stem}e\u{301}"));
    fs::OpenOptions::new().write(true).create_new(true).open(&created)?;
    let res = (|| {
        let md = fs::symlink_metadata(&created)?;
        let same = |p: &Path| fs::symlink_metadata(p).is_ok_and(|m| m.ino() == md.ino() && m.dev() == md.dev());
        Ok(NameRules { case_insensitive: same(&upper), normalization_insensitive: same(&nfd) })
    })();
    // On a normalising filesystem the stored name may differ; any spelling works.
    let _ = fs::remove_file(&created);
    res
}

/// RES-10 check, run by restore before it writes anything. For every
/// directory a change creates names in, the names it will hold afterwards
/// (current entries not removed, plus created ones) must not collide under
/// `rules`. Also catches a created name that the filesystem already resolves
/// to a *different* existing entry (e.g. one not in the snapshot), whatever
/// `rules` says. Returns human-readable descriptions, empty if safe.
pub fn restore_collisions(repo: &Repo, pre_tree: &ObjectId, changes: &[Change], rules: NameRules) -> Result<Vec<String>> {
    let removed: std::collections::HashSet<&Path> = changes
        .iter()
        .filter(|c| matches!(c.kind, ChangeKind::Deleted | ChangeKind::TypeChanged))
        .map(|c| c.path.as_path())
        .collect();
    let mut created: HashMap<PathBuf, Vec<&[u8]>> = HashMap::new();
    for c in changes {
        if matches!(c.kind, ChangeKind::Added | ChangeKind::TypeChanged) && c.new.is_some() {
            let parent = c.path.parent().map(Path::to_path_buf).unwrap_or_default();
            if let Some(n) = c.path.file_name() {
                created.entry(parent).or_default().push(n.as_bytes());
            }
        }
    }
    let mut out = Vec::new();
    let root = repo.root();
    let mut dirs: Vec<_> = created.into_iter().collect();
    dirs.sort();
    for (dir, new_names) in dirs {
        let pre_entries: Vec<TreeEntry> = if dir.as_os_str().is_empty() {
            repo.read_tree(pre_tree)?.entries
        } else {
            match repo.lookup(pre_tree, &dir)? {
                Some(e) if e.kind == EntryKind::Dir => repo.read_tree(&e.object_id().context("dir without tree")?)?.entries,
                _ => vec![],
            }
        };
        let kept: Vec<&[u8]> = pre_entries
            .iter()
            .map(|e| e.name.as_slice())
            .filter(|n| !removed.contains(dir.join(OsStr::from_bytes(n)).as_path()))
            .collect();
        for g in find_collisions(kept.iter().copied().chain(new_names.iter().copied()), rules) {
            let names: Vec<String> = g.iter().map(|n| dir.join(OsStr::from_bytes(n)).display().to_string()).collect();
            out.push(names.join("  <->  "));
        }
        // Ask the filesystem itself: a name not in the snapshot's view of this
        // directory that nevertheless resolves to an existing entry.
        let abs_dir = root.join(&dir);
        let mut listing: Option<Vec<(Vec<u8>, u64)>> = None;
        for n in &new_names {
            if pre_entries.iter().any(|e| e.name.as_slice() == *n) {
                continue;
            }
            let Ok(md) = fs::symlink_metadata(abs_dir.join(OsStr::from_bytes(n))) else { continue };
            let list = listing.get_or_insert_with(|| {
                fs::read_dir(&abs_dir)
                    .map(|rd| {
                        rd.flatten()
                            .filter_map(|e| Some((e.file_name().as_bytes().to_vec(), e.metadata().ok()?.ino())))
                            .collect()
                    })
                    .unwrap_or_default()
            });
            if list.iter().any(|(name, _)| name.as_slice() == *n) {
                continue; // exact name exists (e.g. an untracked FIFO): not an alias
            }
            for (other, _) in list.iter().filter(|(_, ino)| *ino == md.ino()) {
                if !removed.contains(dir.join(OsStr::from_bytes(other)).as_path()) {
                    out.push(format!(
                        "{}  <->  {} (already in the folder)",
                        dir.join(OsStr::from_bytes(n)).display(),
                        dir.join(OsStr::from_bytes(other)).display()
                    ));
                }
            }
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

// ---------------------------------------------------------------------------
// Provider conflict copies (PLAT-5): informational review hints.
// ---------------------------------------------------------------------------

/// Why a name looks like a sync provider's conflict copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictCopy {
    /// The original name it is probably a copy of.
    pub original: String,
    /// The name says so explicitly (Dropbox "conflicted copy"); otherwise it
    /// only matches a numbering pattern and counts only if the original exists.
    pub explicit: bool,
}

fn split_ext(name: &str) -> (&str, &str) {
    match name.rfind('.') {
        Some(i) if i > 0 => (&name[..i], &name[i..]),
        _ => (name, ""),
    }
}

/// Recognise the conflict-copy names providers create:
/// iCloud/macOS `report 2.docx`, Google Drive/Windows `report (1).docx`,
/// Dropbox `report (Ann's conflicted copy 2024-05-01).docx`, OneDrive
/// `report-MACBOOK-PRO.docx` (machine name suffix).
pub fn conflict_copy_of(name: &str) -> Option<ConflictCopy> {
    let (stem, ext) = split_ext(name);
    // Dropbox (also "(Case Conflict)", "(Selective Sync Conflict)").
    if let Some(open) = stem.rfind(" (") {
        if let Some(inner) = stem[open + 2..].strip_suffix(')') {
            let li = inner.to_lowercase();
            if li.contains("conflict") {
                return Some(ConflictCopy { original: format!("{}{ext}", &stem[..open]), explicit: true });
            }
            if !inner.is_empty() && inner.len() <= 3 && inner.bytes().all(|b| b.is_ascii_digit()) && open > 0 {
                return Some(ConflictCopy { original: format!("{}{ext}", &stem[..open]), explicit: false });
            }
        }
    }
    // iCloud / Finder: "name 2", "name 3" …
    if let Some(sp) = stem.rfind(' ') {
        let num = &stem[sp + 1..];
        if sp > 0 && (1..=3).contains(&num.len()) && num.bytes().all(|b| b.is_ascii_digit()) && num != "0" && num != "1" {
            return Some(ConflictCopy { original: format!("{}{ext}", &stem[..sp]), explicit: false });
        }
    }
    // OneDrive: "name-HOSTNAME" with an all-caps machine name.
    if let Some(dash) = stem.find('-') {
        let host = &stem[dash + 1..];
        if dash > 0
            && host.len() >= 3
            && host.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-')
            && host.bytes().any(|b| b.is_ascii_uppercase())
        {
            return Some(ConflictCopy { original: format!("{}{ext}", &stem[..dash]), explicit: false });
        }
    }
    None
}

/// Review hints for added files that look like provider conflict copies
/// (PLAT-5). Informational only: Ledger never merges, renames or deletes
/// them. A pattern-only match counts only if the original exists in `tree`.
pub fn conflict_copy_hints(repo: &Repo, tree: &ObjectId, changes: &[Change]) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for c in changes.iter().filter(|c| c.kind == ChangeKind::Added && c.new.as_ref().is_some_and(|e| e.kind == EntryKind::File)) {
        let Some(name) = c.path.file_name().and_then(OsStr::to_str) else { continue };
        let Some(cc) = conflict_copy_of(name) else { continue };
        let orig = c.path.with_file_name(&cc.original);
        if cc.explicit || repo.lookup(tree, &orig)?.is_some() {
            out.push(format!("{} looks like a sync conflict copy of {}", c.path.display(), orig.display()));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// OS services: Spotlight and Time Machine (PLAT-7).
// ---------------------------------------------------------------------------

/// Spotlight skips any directory containing this file.
pub const SPOTLIGHT_NEVER_INDEX: &str = ".metadata_never_index";

/// Mark a store directory so the OS never indexes it (PLAT-7). Written on
/// every OS (an empty file, harmless where it means nothing), so the
/// behaviour is the same and testable everywhere.
pub fn mark_store_unindexed(store_dir: &Path) -> Result<()> {
    let p = store_dir.join(SPOTLIGHT_NEVER_INDEX);
    if !p.exists() {
        fs::write(&p, b"").with_context(|| format!("creating {}", p.display()))?;
    }
    Ok(())
}

/// Exclude a store from Time Machine (opt-in; by default the store IS backed
/// up, so history survives a lost disk). Uses `tmutil addexclusion`, which
/// sets the sticky `com.apple.metadata:com_apple_backup_excludeItem`
/// attribute on the directory, so the exclusion moves with it.
pub fn exclude_from_time_machine(store_dir: &Path) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let st = std::process::Command::new("/usr/bin/tmutil")
            .arg("addexclusion")
            .arg(store_dir)
            .status()
            .context("running tmutil")?;
        if !st.success() {
            anyhow::bail!("tmutil addexclusion {} failed ({st})", store_dir.display());
        }
        return Ok(());
    }
    #[allow(unreachable_code)]
    {
        anyhow::bail!("Time Machine exclusion is only available on macOS ({} left as is)", store_dir.display())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mac(home: &str, dd: Option<bool>) -> SyncContext {
        SyncContext {
            home: Some(PathBuf::from(home)),
            case_insensitive: true,
            desktop_documents_in_icloud: dd,
            dropbox_roots: vec![],
            macos: true,
        }
    }

    #[test]
    fn classifies_macos_sync_locations() {
        let cx = mac("/Users/ann", None);
        let c = |p: &str| classify_sync_path(Path::new(p), &cx);
        let icloud = c("/Users/ann/Library/Mobile Documents/com~apple~CloudDocs/Project").unwrap();
        assert_eq!(icloud.provider, Provider::ICloudDrive);
        assert_eq!(icloud.sync_root, PathBuf::from("/Users/ann/Library/Mobile Documents"));
        assert_eq!(c("/Users/ann/Library/CloudStorage/Dropbox/x").unwrap().provider, Provider::Dropbox);
        assert_eq!(c("/Users/ann/Library/CloudStorage/OneDrive-Personal/x").unwrap().provider, Provider::OneDrive);
        let g = c("/Users/ann/Library/CloudStorage/GoogleDrive-ann@example.com/My Drive/p").unwrap();
        assert_eq!((g.provider, g.sync_root), (Provider::GoogleDrive, PathBuf::from("/Users/ann/Library/CloudStorage/GoogleDrive-ann@example.com")));
        assert_eq!(c("/Users/ann/Library/CloudStorage/Box-Box/x").unwrap().provider, Provider::Box);
        assert_eq!(c("/Users/ann/Library/CloudStorage/Nextcloud/x").unwrap().provider, Provider::FileProvider("Nextcloud".into()));
        // Case-insensitive volume: any spelling of the path.
        assert_eq!(c("/users/ANN/library/mobile documents/x").unwrap().provider, Provider::ICloudDrive);
        // Desktop/Documents: unknown setting = possibly synced.
        assert_eq!(c("/Users/ann/Documents/p").unwrap().certainty, Certainty::PossiblySynced);
        assert_eq!(c("/Users/ann/Desktop").unwrap().certainty, Certainty::PossiblySynced);
        assert!(classify_sync_path(Path::new("/Users/ann/Documents/p"), &mac("/Users/ann", Some(false))).is_none());
        assert_eq!(classify_sync_path(Path::new("/Users/ann/Documents/p"), &mac("/Users/ann", Some(true))).unwrap().certainty, Certainty::Synced);
        // Legacy folders.
        assert_eq!(c("/Users/ann/Dropbox/a").unwrap().provider, Provider::Dropbox);
        assert_eq!(c("/Users/ann/Dropbox (Team)/a").unwrap().provider, Provider::Dropbox);
        assert_eq!(c("/Users/ann/OneDrive - Contoso/a").unwrap().provider, Provider::OneDrive);
        assert_eq!(c("/Users/ann/Google Drive/a").unwrap().provider, Provider::GoogleDrive);
        // Not synced.
        for p in ["/Users/ann/code/app", "/Users/ann/Library/Application Support/Ledger", "/Users/ann", "/tmp/x", "/Users/bob/Dropbox"] {
            assert!(c(p).is_none(), "{p}");
        }
        // Prefix of a component is not a match.
        assert!(c("/Users/ann/Documentsx/p").is_none());
    }

    #[test]
    fn linux_only_checks_legacy_folders_case_sensitively() {
        let cx = SyncContext { home: Some("/home/ann".into()), macos: false, ..Default::default() };
        assert_eq!(classify_sync_path(Path::new("/home/ann/Dropbox/x"), &cx).unwrap().provider, Provider::Dropbox);
        assert!(classify_sync_path(Path::new("/home/ann/Documents/x"), &cx).is_none());
        assert!(classify_sync_path(Path::new("/home/ann/Library/Mobile Documents/x"), &cx).is_none());
        assert!(classify_sync_path(Path::new("/HOME/ann/Dropbox/x"), &cx).is_none());
    }

    #[test]
    fn custom_dropbox_location_from_info_json() {
        let roots = parse_dropbox_info(r#"{"personal": {"path": "/Volumes/Data/Dropbox", "host": 1}, "business": {"path": "\/Users\/ann\/Work Box"}}"#);
        assert_eq!(roots, vec![PathBuf::from("/Volumes/Data/Dropbox"), PathBuf::from("/Users/ann/Work Box")]);
        let cx = SyncContext { dropbox_roots: roots, ..Default::default() };
        assert_eq!(classify_sync_path(Path::new("/Volumes/Data/Dropbox/p"), &cx).unwrap().provider, Provider::Dropbox);
    }

    #[test]
    fn dataless_flag() {
        assert!(flags_are_dataless(0x4000_0000));
        assert!(flags_are_dataless(0x4000_0020));
        assert!(!flags_are_dataless(0x0000_0020)); // UF_COMPRESSED etc.
        assert!(!flags_are_dataless(0));
    }

    #[test]
    fn local_files_are_not_dataless() {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("f");
        fs::write(&f, b"x").unwrap();
        assert!(!is_dataless(&fs::symlink_metadata(&f).unwrap()));
        assert!(!is_dataless(&fs::symlink_metadata(d.path()).unwrap()));
    }

    #[test]
    fn legacy_stub_names() {
        assert_eq!(legacy_icloud_stub_target(OsStr::new(".report.docx.icloud")), Some(OsStr::new("report.docx")));
        assert_eq!(legacy_icloud_stub_target(OsStr::new("report.icloud")), None);
        assert_eq!(legacy_icloud_stub_target(OsStr::new("..icloud")), None);
    }

    #[test]
    fn placeholder_decisions() {
        let file = TreeEntry { name: b"a".to_vec(), kind: EntryKind::File, mode: 0o644, size: 1, target: vec![0; 32], mtime_ns: Some(1) };
        let dir = TreeEntry { kind: EntryKind::Dir, ..file.clone() };
        assert_eq!(placeholder_decision(true, None, false), PlaceholderRecord::Cached);
        assert_eq!(placeholder_decision(true, Some(&file), false), PlaceholderRecord::Cached);
        assert_eq!(placeholder_decision(false, Some(&file), false), PlaceholderRecord::PreviousVersion);
        assert_eq!(placeholder_decision(false, None, false), PlaceholderRecord::NotRecorded);
        // Type changed: a previous directory can't stand for a file.
        assert_eq!(placeholder_decision(false, Some(&dir), false), PlaceholderRecord::NotRecorded);
        assert_eq!(placeholder_decision(false, Some(&dir), true), PlaceholderRecord::PreviousVersion);
        assert_eq!(placeholder_decision(true, Some(&file), true), PlaceholderRecord::NotRecorded);
    }

    #[test]
    fn placeholder_conflict_rules() {
        let ch = |p: &str, kind| Change { path: p.into(), kind, old: None, new: None };
        let changes = vec![
            ch("a/evicted.txt", ChangeKind::Modified),
            ch("b", ChangeKind::Deleted),
            ch("cloud/x.txt", ChangeKind::Added),
            ch("other.txt", ChangeKind::Modified),
            ch("a", ChangeKind::ModeChanged),
        ];
        let ph = vec![PathBuf::from("a/evicted.txt"), PathBuf::from("b/deep/f"), PathBuf::from("cloud")];
        let hit = placeholder_conflicts(&changes, &ph);
        assert_eq!(hit, vec![Path::new("a/evicted.txt"), Path::new("b"), Path::new("cloud/x.txt")]);
    }

    #[test]
    fn collisions_by_rules() {
        let names: Vec<&[u8]> = vec![b"README", b"readme", b"Caf\xc3\xa9", b"Cafe\xcc\x81", b"other", b"Other.txt"];
        assert!(find_collisions(names.clone(), NameRules::EXACT).is_empty());
        let ci = NameRules { case_insensitive: true, normalization_insensitive: false };
        let g = find_collisions(names.clone(), ci);
        // Case folding implies comparing canonical forms too (as APFS does).
        assert_eq!(g.len(), 2, "{g:?}");
        let nf = NameRules { case_insensitive: false, normalization_insensitive: true };
        assert_eq!(find_collisions(names.clone(), nf), vec![vec![b"Cafe\xcc\x81".to_vec(), b"Caf\xc3\xa9".to_vec()]]);
        let g = find_collisions(names, NameRules::MACOS);
        assert_eq!(g, vec![vec![b"Cafe\xcc\x81".to_vec(), b"Caf\xc3\xa9".to_vec()], vec![b"README".to_vec(), b"readme".to_vec()]]);
        // Same name twice is not a collision; non-UTF-8 folds ASCII only.
        assert!(find_collisions(vec![&b"a"[..], b"a"], NameRules::MACOS).is_empty());
        assert_eq!(find_collisions(vec![&b"X\xff"[..], b"x\xff"], NameRules::MACOS).len(), 1);
        assert_eq!(name_key("ÉCOLE".as_bytes(), NameRules::MACOS), name_key("école".as_bytes(), NameRules::MACOS));
    }

    #[test]
    fn probe_on_this_filesystem() {
        let d = tempfile::tempdir().unwrap();
        let r = probe_name_rules(d.path()).unwrap();
        if cfg!(target_os = "linux") {
            // ext4/tmpfs without casefold: exact names.
            assert_eq!(r, NameRules::EXACT);
        }
        assert_eq!(fs::read_dir(d.path()).unwrap().count(), 0, "probe file left behind");
    }

    #[test]
    fn conflict_copy_names() {
        let cc = |n: &str| conflict_copy_of(n).map(|c| (c.original, c.explicit));
        assert_eq!(cc("report 2.docx"), Some(("report.docx".into(), false)));
        assert_eq!(cc("report (1).docx"), Some(("report.docx".into(), false)));
        assert_eq!(cc("report (Ann's conflicted copy 2024-05-01).docx"), Some(("report.docx".into(), true)));
        assert_eq!(cc("notes (Case Conflict)"), Some(("notes".into(), true)));
        assert_eq!(cc("budget-MACBOOK-PRO.xlsx"), Some(("budget.xlsx".into(), false)));
        assert_eq!(cc("Folder 3"), Some(("Folder".into(), false)));
        for n in ["report.docx", "chapter-two.md", "v1.txt", "file 1.txt", " 2.txt", "x 2024.txt", "a-b.txt"] {
            assert_eq!(cc(n), None, "{n}");
        }
    }
}
