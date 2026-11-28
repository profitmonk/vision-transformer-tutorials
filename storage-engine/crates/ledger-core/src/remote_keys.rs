//! Encryption keys and remotes (ENC-7, SYNC-3; specs/formats.md §12.9).
//!
//! An encrypted repository's objects are sealed and keyed under its master
//! key, so every repository syncing through one remote must share that key.
//! The remote therefore records:
//!
//! - `keys/fingerprint`: a keyed hash of a fixed string under the
//!   repository's ID key (or `plain` for an unencrypted repository). It
//!   identifies the key without revealing anything about it or the content.
//! - `keys/wrapped` (encrypted repositories only): the repository's key file,
//!   exactly as stored locally. Its master key is wrapped by Argon2id from the
//!   passphrase and by the recovery key (§11.2), so the remote learns nothing
//!   from it; another machine can join with the passphrase (`init --join`).
//!
//! Push and fetch refuse to mix repositories with different keys, or
//! encrypted with unencrypted ones: the objects could never be read, and a
//! push would silently pollute the remote.

use crate::keys::KEYS_FILE;
use crate::remote::Remote;
use crate::repo::Repo;
use anyhow::{bail, Context, Result};
use std::fs;

pub const REMOTE_FINGERPRINT: &str = "keys/fingerprint";
pub const REMOTE_WRAPPED_KEYS: &str = "keys/wrapped";
const FINGERPRINT_INPUT: &[u8] = b"ledger remote key fingerprint v1";
const PLAIN: &str = "plain";

/// This repository's key fingerprint (`plain` if unencrypted).
pub fn fingerprint(repo: &Repo) -> String {
    if repo.is_encrypted() {
        repo.store.chunk_id(FINGERPRINT_INPUT).to_string()
    } else {
        PLAIN.to_string()
    }
}

fn describe(fp: &str) -> &'static str {
    if fp == PLAIN {
        "an unencrypted repository"
    } else {
        "an encrypted repository"
    }
}

/// Check that `repo` and `remote` use the same key. On push (`claim`), an
/// empty remote is claimed for this repository's key.
pub fn check_compatible(repo: &Repo, remote: &Remote, claim: bool) -> Result<()> {
    let ours = fingerprint(repo);
    if remote.objects.exists(REMOTE_FINGERPRINT)? {
        let theirs = String::from_utf8_lossy(&remote.objects.get(REMOTE_FINGERPRINT)?).trim().to_string();
        if theirs != ours {
            if theirs != PLAIN && ours != PLAIN {
                bail!("the remote belongs to an encrypted repository with a different key; join it with `ledger init --join <url>` in a new folder instead");
            }
            bail!("the remote holds {} but this is {}; they can't share a remote", describe(&theirs), describe(&ours));
        }
        return Ok(());
    }
    // A remote written before fingerprints existed holds plaintext objects.
    if !claim {
        if ours != PLAIN {
            bail!("the remote has no key fingerprint, so it was not written by this encrypted repository");
        }
        return Ok(());
    }
    if repo.is_encrypted() {
        let wrapped = fs::read(repo.ledger_dir().join(KEYS_FILE)).context("reading the key file")?;
        remote.objects.put(REMOTE_WRAPPED_KEYS, &wrapped)?;
    }
    remote.objects.put(REMOTE_FINGERPRINT, format!("{ours}\n").as_bytes())?;
    remote.objects.sync()
}

/// The wrapped key file a joining machine needs, if the remote is encrypted.
pub fn wrapped_keys(remote: &Remote) -> Result<Option<Vec<u8>>> {
    if remote.objects.exists(REMOTE_WRAPPED_KEYS)? {
        Ok(Some(remote.objects.get(REMOTE_WRAPPED_KEYS)?))
    } else {
        Ok(None)
    }
}
