//! Detect folders managed by another sync engine (PLAT-4 / SYNC-8).
//!
//! A small, local helper for sync. PLAT-1 (store location) needs the same
//! check; when that general helper lands, this module should be merged into
//! it (same rules, one list).
//!
//! Rules, applied to the canonical path and each of its ancestors:
//! * under `~/Library/Mobile Documents` (iCloud Drive) or
//!   `~/Library/CloudStorage/*` (File Provider: Dropbox, OneDrive, Google
//!   Drive, Box on current macOS);
//! * a top-level home folder named `Dropbox`, `Dropbox (…)`, `OneDrive`,
//!   `OneDrive - …`, `Google Drive`, `GoogleDrive`, `My Drive`, `iCloudDrive`,
//!   `Box`, `pCloud Drive`;
//! * any ancestor containing a Dropbox marker (`.dropbox`, `.dropbox.cache`)
//!   or Google Drive's `.tmp.drivedownload`.
//!
//! Not detected: macOS "Desktop & Documents in iCloud" (it needs a macOS API
//! to ask), and sync engines without a marker in a custom location.

use std::path::{Path, PathBuf};

/// Why `path` looks cloud-synced, or None.
pub fn cloud_sync_location(path: &Path) -> Option<String> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    cloud_sync_location_with_home(path, home.as_deref())
}

pub fn cloud_sync_location_with_home(path: &Path, home: Option<&Path>) -> Option<String> {
    let path = canonical_or_nearest(path);
    let home = home.map(canonical_or_nearest);
    if let Some(home) = &home {
        if let Ok(rel) = path.strip_prefix(home) {
            let comps: Vec<String> = rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
            if comps.len() >= 2 && comps[0] == "Library" && comps[1] == "Mobile Documents" {
                return Some(format!("{} is in iCloud Drive (~/Library/Mobile Documents)", path.display()));
            }
            if comps.len() >= 3 && comps[0] == "Library" && comps[1] == "CloudStorage" {
                return Some(format!("{} is in a cloud-storage provider folder (~/Library/CloudStorage/{})", path.display(), comps[2]));
            }
            if let Some(top) = comps.first() {
                let t = top.as_str();
                let named = ["Dropbox", "OneDrive", "Google Drive", "GoogleDrive", "My Drive", "iCloudDrive", "Box", "pCloud Drive"]
                    .contains(&t)
                    || t.starts_with("Dropbox (")
                    || t.starts_with("OneDrive - ");
                if named {
                    return Some(format!("{} is in ~/{t}, which a sync engine manages", path.display()));
                }
            }
        }
    }
    for dir in path.ancestors() {
        for marker in [".dropbox", ".dropbox.cache", ".tmp.drivedownload"] {
            if dir.join(marker).exists() {
                return Some(format!("{} is inside {} (found {marker}), which a sync engine manages", path.display(), dir.display()));
            }
        }
    }
    None
}

/// Canonicalize the longest existing prefix (the path itself may not exist yet).
fn canonical_or_nearest(p: &Path) -> PathBuf {
    let mut rest = Vec::new();
    let mut cur = p.to_path_buf();
    loop {
        if let Ok(c) = cur.canonicalize() {
            return rest.into_iter().rev().fold(c, |acc: PathBuf, n| acc.join(n));
        }
        match (cur.parent(), cur.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_os_string());
                cur = parent.to_path_buf();
            }
            _ => return p.to_path_buf(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_known_locations() {
        let home = tempfile::tempdir().unwrap();
        let h = home.path();
        for rel in ["Library/Mobile Documents/com~apple~CloudDocs/proj", "Library/CloudStorage/Dropbox/x", "Dropbox/a", "OneDrive - Acme/b", "Google Drive/c"] {
            std::fs::create_dir_all(h.join(rel)).unwrap();
            assert!(cloud_sync_location_with_home(&h.join(rel), Some(h)).is_some(), "{rel}");
        }
        std::fs::create_dir_all(h.join("code/proj")).unwrap();
        assert!(cloud_sync_location_with_home(&h.join("code/proj"), Some(h)).is_none());
        // Marker anywhere above.
        std::fs::write(h.join("code/.dropbox"), b"").unwrap();
        assert!(cloud_sync_location_with_home(&h.join("code/proj/not-yet"), Some(h)).is_some());
    }
}
