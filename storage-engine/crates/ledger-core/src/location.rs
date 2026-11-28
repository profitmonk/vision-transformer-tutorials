//! Where a repository's store lives (PLAT-1, `specs/formats.md` §10).
//!
//! A store is either **in the folder** (`<folder>/.ledger/`, the original
//! layout) or **external**: a directory elsewhere, by default
//! `<data dir>/stores/<repo-id>`, found through a per-machine **registry**
//! (`<data dir>/repos/<repo-id>.binding`). An external repository leaves
//! *nothing* in the folder.
//!
//! Why a registry rather than a pointer file in the folder: anything in a
//! synced folder is copied to every device on the account. A pointer naming
//! one Mac's local store is meaningless on another Mac, and two Macs that
//! each protect the same iCloud folder would fight over one pointer file
//! (overwrites, "`.ledger 2`" conflict copies, each Mac opening the other's
//! repository id). With a per-machine registry, each Mac's repository is
//! private to that Mac and the shared folder carries no Ledger state at all.

use crate::platform::{self, write_atomic};
use anyhow::{anyhow, bail, Context, Result};
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

pub const BINDING_MAGIC: &str = "ledger-binding 1";
/// The binding copy kept inside an external store.
pub const STORE_BINDING_FILE: &str = "BINDING";
/// Present in a store that must only be opened on the machine that made it.
pub const STORE_MACHINE_FILE: &str = "MACHINE";

/// One registry entry: an external store bound to a folder on this machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binding {
    pub repo_id: String,
    pub folder: PathBuf,
    /// `st_dev`/`st_ino` of the folder when bound: finds it after a move or
    /// rename on the same volume.
    pub folder_dev: u64,
    pub folder_ino: u64,
    pub store: PathBuf,
    pub machine: String,
}

fn utf8_line(p: &Path, what: &str) -> Result<String> {
    let s = p.to_str().ok_or_else(|| anyhow!("{what} {} is not valid UTF-8", p.display()))?;
    if s.contains('\n') || s.contains('\r') {
        bail!("{what} {} contains a line break", p.display());
    }
    Ok(s.to_string())
}

impl Binding {
    pub fn encode(&self) -> Result<String> {
        Ok(format!(
            "{BINDING_MAGIC}\nrepo-id {}\nfolder {}\nfolder-id {}:{}\nstore {}\nmachine {}\n",
            self.repo_id,
            utf8_line(&self.folder, "folder")?,
            self.folder_dev,
            self.folder_ino,
            utf8_line(&self.store, "store")?,
            self.machine
        ))
    }

    pub fn decode(s: &str) -> Result<Binding> {
        let mut lines = s.lines();
        if lines.next() != Some(BINDING_MAGIC) {
            bail!("not a ledger binding (bad first line)");
        }
        let (mut id, mut folder, mut fid, mut store, mut machine) = (None, None, None, None, None);
        for l in lines {
            let (k, v) = l.split_once(' ').unwrap_or((l, ""));
            match k {
                "repo-id" => id = Some(v.to_string()),
                "folder" => folder = Some(PathBuf::from(v)),
                "folder-id" => fid = Some(v.to_string()),
                "store" => store = Some(PathBuf::from(v)),
                "machine" => machine = Some(v.to_string()),
                _ => {} // unknown keys are ignored (forward compatibility)
            }
        }
        let fid = fid.ok_or_else(|| anyhow!("binding has no folder-id"))?;
        let (dev, ino) = fid.split_once(':').ok_or_else(|| anyhow!("bad folder-id"))?;
        let b = Binding {
            repo_id: id.ok_or_else(|| anyhow!("binding has no repo-id"))?,
            folder: folder.ok_or_else(|| anyhow!("binding has no folder"))?,
            folder_dev: dev.parse().context("bad folder-id")?,
            folder_ino: ino.parse().context("bad folder-id")?,
            store: store.ok_or_else(|| anyhow!("binding has no store"))?,
            machine: machine.unwrap_or_default(),
        };
        if b.repo_id.len() != 32 || !b.repo_id.bytes().all(|c| c.is_ascii_hexdigit()) {
            bail!("bad repo-id {:?}", b.repo_id);
        }
        if !b.folder.is_absolute() || !b.store.is_absolute() {
            bail!("binding paths must be absolute");
        }
        Ok(b)
    }
}

/// The per-machine registry of external stores.
pub struct Registry {
    pub data_dir: PathBuf,
}

impl Registry {
    pub fn new(data_dir: impl Into<PathBuf>) -> Registry {
        Registry { data_dir: data_dir.into() }
    }

    pub fn repos_dir(&self) -> PathBuf {
        self.data_dir.join("repos")
    }

    pub fn default_store(&self, repo_id: &str) -> PathBuf {
        self.data_dir.join("stores").join(repo_id)
    }

    fn entry_path(&self, repo_id: &str) -> PathBuf {
        self.repos_dir().join(format!("{repo_id}.binding"))
    }

    /// All readable entries. A missing or unreadable registry is empty: it
    /// must never stop in-folder repositories from opening.
    pub fn entries(&self) -> Vec<Binding> {
        let Ok(rd) = fs::read_dir(self.repos_dir()) else { return vec![] };
        let mut out: Vec<Binding> = rd
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".binding"))
            .filter_map(|e| Binding::decode(&fs::read_to_string(e.path()).ok()?).ok())
            .collect();
        out.sort_by(|a, b| a.repo_id.cmp(&b.repo_id));
        out
    }

    /// Hold the registry lock (serialises init/attach/move updates).
    pub fn lock(&self) -> Result<fs::File> {
        fs::create_dir_all(self.repos_dir()).with_context(|| format!("creating {}", self.repos_dir().display()))?;
        let f = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.data_dir.join("registry.lock"))?;
        f.lock()?;
        Ok(f)
    }

    /// Write (or replace) an entry and the store's copy. Caller holds the lock.
    pub fn put(&self, b: &Binding) -> Result<()> {
        let text = b.encode()?;
        write_atomic(&b.store.join(STORE_BINDING_FILE), text.as_bytes())?;
        write_atomic(&self.entry_path(&b.repo_id), text.as_bytes())
    }

    pub fn remove(&self, repo_id: &str) -> Result<()> {
        match fs::remove_file(self.entry_path(repo_id)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }
}

/// Identity of a folder for move detection.
pub fn folder_id(p: &Path) -> Result<(u64, u64)> {
    let md = fs::metadata(p).with_context(|| format!("stat {}", p.display()))?;
    Ok((md.dev(), md.ino()))
}

/// Refuse to open a store made on another machine (PLAT-1): it reached this
/// one through a sync service or a shared disk, and two machines writing one
/// store through a sync engine corrupts it.
pub fn check_machine(store_dir: &Path, data_dir: Option<&Path>) -> Result<()> {
    let Ok(owner) = fs::read_to_string(store_dir.join(STORE_MACHINE_FILE)) else { return Ok(()) };
    let owner = owner.trim();
    let here = match data_dir {
        Some(d) => platform::machine_id(d)?,
        None => bail!("cannot determine this machine's id (no HOME); refusing to open {}", store_dir.display()),
    };
    if owner != here {
        bail!(
            "the ledger store {} was created on another computer (machine {owner}) and must not be shared: \
             it probably arrived through iCloud/Dropbox/OneDrive sync. Each computer needs its own store. \
             Move that `.ledger` out of the folder (e.g. to the Trash) and run `ledger init` here; \
             the other computer's history stays on that computer.",
            store_dir.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binding_round_trip_and_rejects_bad_input() {
        let b = Binding {
            repo_id: "0123456789abcdef0123456789abcdef".into(),
            folder: "/Users/ann/Library/Mobile Documents/com~apple~CloudDocs/Novel".into(),
            folder_dev: 16777230,
            folder_ino: 123456,
            store: "/Users/ann/Library/Application Support/Ledger/stores/0123456789abcdef0123456789abcdef".into(),
            machine: "fedcba9876543210fedcba9876543210".into(),
        };
        let s = b.encode().unwrap();
        assert_eq!(Binding::decode(&s).unwrap(), b);
        assert!(Binding::decode(&s.replace("ledger-binding 1", "ledger-binding 2")).is_err());
        assert!(Binding::decode(&s.replace("repo-id 0123", "repo-id zz23")).is_err());
        assert!(Binding::decode(&s.replace("folder /Users", "folder Users")).is_err());
        let mut nl = b.clone();
        nl.folder = "/a\nb".into();
        assert!(nl.encode().is_err());
        // Unknown keys are ignored.
        assert_eq!(Binding::decode(&format!("{s}future-key x\n")).unwrap(), b);
    }
}
