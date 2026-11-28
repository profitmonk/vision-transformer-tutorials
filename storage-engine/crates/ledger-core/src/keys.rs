//! Key wrapping for encrypted repositories (ENC-3, ENC-6, PLAT-6;
//! specs/formats.md §11.2).
//!
//! The master key (`crypto::MasterKey`) is random and is only ever written
//! *wrapped*: encrypted with XChaCha20-Poly1305 under a key-encryption key
//! (KEK) that one **backend** produces. The wrappings live in `.ledger/keys`.
//! Any one of them unlocks the repository; losing all of them loses the data,
//! by design (ENC-6).
//!
//! Backends:
//! * **passphrase** (implemented): KEK = Argon2id(passphrase, salt, params).
//! * **recovery** (implemented): a random 256-bit recovery key, printed once
//!   at `init` and never stored; KEK = `BLAKE3-derive_key(ctx, recovery key)`
//!   (it is already uniformly random, so no password hashing is needed).
//! * **keychain** (planned, macOS): a random KEK stored in the login keychain
//!   as a generic password item with `kSecAttrSynchronizable = false` and
//!   `kSecAttrAccessibleWhenUnlockedThisDeviceOnly` by default, so it never
//!   reaches iCloud Keychain unless the user opts in (PLAT-6). It will be a
//!   third [`KeyBackend`] with wrapping kind `"keychain"`; the file format
//!   already allows any number of wrappings of any kind.
//!
//! The passphrase comes from `LEDGER_PASSPHRASE` (tests, automation) or an
//! interactive prompt the CLI registers with [`set_prompt`]. The recovery
//! key can be given in `LEDGER_RECOVERY_KEY`.

use crate::crypto::MasterKey;
use crate::objects::{from_cbor, to_cbor};
use anyhow::{anyhow, bail, Context, Result};
use argon2::{Algorithm, Argon2, Params, Version};
use chacha20poly1305::aead::{AeadInPlace, KeyInit};
use chacha20poly1305::{Tag, XChaCha20Poly1305, XNonce};
use ciborium::value::{Integer, Value};
use data_encoding::BASE32_NOPAD;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use zeroize::Zeroizing;

pub const KEYS_FILE: &str = "keys";
pub const PASSPHRASE_ENV: &str = "LEDGER_PASSPHRASE";
pub const RECOVERY_ENV: &str = "LEDGER_RECOVERY_KEY";
const FILE_TAG: &str = "ledger-keys";
const RECOVERY_CONTEXT: &str = "ledger 2026-11 recovery key wrapping v1";

/// Argon2id cost parameters, stored with each passphrase wrapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KdfParams {
    /// Memory in KiB.
    pub m_cost_kib: u32,
    /// Passes.
    pub t_cost: u32,
    /// Lanes.
    pub p_cost: u32,
}

impl Default for KdfParams {
    /// 64 MiB, 3 passes, 1 lane: RFC 9106 §4's memory-constrained choice
    /// (64 MiB, t = 3), with one lane because unlocking is single-threaded.
    /// About 0.1–0.2 s on a laptop, per unlock.
    fn default() -> Self {
        Self { m_cost_kib: 64 * 1024, t_cost: 3, p_cost: 1 }
    }
}

impl KdfParams {
    /// Very cheap parameters for tests only. Never use for real data.
    pub fn insecure_for_tests() -> Self {
        Self { m_cost_kib: 64, t_cost: 1, p_cost: 1 }
    }

    /// Reject parameters read from a (possibly hostile) file that would make
    /// unlocking exhaust memory or time.
    fn check(&self) -> Result<()> {
        if self.m_cost_kib > 4 * 1024 * 1024 || self.t_cost == 0 || self.t_cost > 64 || self.p_cost == 0 || self.p_cost > 64 {
            bail!("unsupported Argon2id parameters {self:?}");
        }
        Ok(())
    }

    fn kek(&self, passphrase: &[u8], salt: &[u8; 16]) -> Result<Zeroizing<[u8; 32]>> {
        self.check()?;
        let params = Params::new(self.m_cost_kib, self.t_cost, self.p_cost, Some(32)).map_err(|e| anyhow!("Argon2id parameters: {e}"))?;
        let mut kek = Zeroizing::new([0u8; 32]);
        Argon2::new(Algorithm::Argon2id, Version::V0x13, params)
            .hash_password_into(passphrase, salt, kek.as_mut())
            .map_err(|e| anyhow!("Argon2id: {e}"))?;
        Ok(kek)
    }
}

/// How a wrapping's KEK is obtained.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WrapKind {
    Passphrase { params: KdfParams, salt: [u8; 16] },
    Recovery,
}

/// One wrapped copy of the master key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wrapping {
    pub kind: WrapKind,
    pub nonce: [u8; 24],
    /// XChaCha20-Poly1305(KEK, nonce, aad, master key): 32 + 16 bytes.
    pub wrapped: Vec<u8>,
}

impl Wrapping {
    fn name(&self) -> &'static str {
        match self.kind {
            WrapKind::Passphrase { .. } => "passphrase",
            WrapKind::Recovery => "recovery",
        }
    }

    fn aad(name: &str) -> Vec<u8> {
        format!("ledger keys v1 {name}").into_bytes()
    }

    fn seal(kind: WrapKind, kek: &[u8; 32], master: &MasterKey) -> Result<Self> {
        let mut nonce = [0u8; 24];
        getrandom::getrandom(&mut nonce).map_err(|e| anyhow!("OS random number generator failed: {e}"))?;
        let mut w = Self { kind, nonce, wrapped: Vec::new() };
        let mut buf = master.0.to_vec();
        let tag = XChaCha20Poly1305::new(kek.into())
            .encrypt_in_place_detached(XNonce::from_slice(&nonce), &Self::aad(w.name()), &mut buf)
            .map_err(|_| anyhow!("wrapping failed"))?;
        buf.extend_from_slice(&tag);
        w.wrapped = buf;
        Ok(w)
    }

    /// The master key, or None if `kek` is wrong (wrong passphrase).
    fn open(&self, kek: &[u8; 32]) -> Option<MasterKey> {
        if self.wrapped.len() != 48 {
            return None;
        }
        let mut buf = Zeroizing::new(self.wrapped[..32].to_vec());
        XChaCha20Poly1305::new(kek.into())
            .decrypt_in_place_detached(
                XNonce::from_slice(&self.nonce),
                &Self::aad(self.name()),
                &mut buf,
                Tag::from_slice(&self.wrapped[32..]),
            )
            .ok()?;
        Some(MasterKey(buf.as_slice().try_into().ok()?))
    }
}

/// A recovery key: 32 random bytes, shown to the user once as base32.
pub struct RecoveryKey(Zeroizing<[u8; 32]>);

impl RecoveryKey {
    fn generate() -> Result<Self> {
        let mut k = Zeroizing::new([0u8; 32]);
        getrandom::getrandom(k.as_mut()).map_err(|e| anyhow!("OS random number generator failed: {e}"))?;
        Ok(Self(k))
    }

    /// Parse the printed form; case, spaces and dashes are ignored.
    pub fn parse(s: &str) -> Result<Self> {
        let clean: Zeroizing<String> =
            Zeroizing::new(s.chars().filter(|c| !c.is_whitespace() && *c != '-').collect::<String>().to_ascii_uppercase());
        let bytes = Zeroizing::new(BASE32_NOPAD.decode(clean.as_bytes()).map_err(|_| anyhow!("malformed recovery key"))?);
        let k: [u8; 32] = bytes.as_slice().try_into().map_err(|_| anyhow!("malformed recovery key"))?;
        Ok(Self(Zeroizing::new(k)))
    }

    /// 52 base32 characters in groups of 4, e.g. `abcd-efgh-…`.
    pub fn display(&self) -> Zeroizing<String> {
        let b = Zeroizing::new(BASE32_NOPAD.encode(self.0.as_ref()).to_ascii_lowercase());
        let groups: Vec<&str> = b.as_bytes().chunks(4).map(|c| std::str::from_utf8(c).unwrap()).collect();
        Zeroizing::new(groups.join("-"))
    }

    fn kek(&self) -> Zeroizing<[u8; 32]> {
        Zeroizing::new(blake3::derive_key(RECOVERY_CONTEXT, self.0.as_ref()))
    }
}

/// A source of key-encryption keys (passphrase, recovery key; keychain planned).
pub trait KeyBackend {
    /// Wrap `master` for this backend.
    fn wrap(&self, master: &MasterKey) -> Result<Wrapping>;
    /// Unwrap `w` if it is this backend's kind and the secret is right.
    fn unwrap(&self, w: &Wrapping) -> Result<Option<MasterKey>>;
}

pub struct PassphraseBackend {
    passphrase: Zeroizing<String>,
    params: KdfParams,
}

impl PassphraseBackend {
    pub fn new(passphrase: &str, params: KdfParams) -> Self {
        Self { passphrase: Zeroizing::new(passphrase.to_string()), params }
    }
}

impl KeyBackend for PassphraseBackend {
    fn wrap(&self, master: &MasterKey) -> Result<Wrapping> {
        let mut salt = [0u8; 16];
        getrandom::getrandom(&mut salt).map_err(|e| anyhow!("OS random number generator failed: {e}"))?;
        let kek = self.params.kek(self.passphrase.as_bytes(), &salt)?;
        Wrapping::seal(WrapKind::Passphrase { params: self.params, salt }, &kek, master)
    }

    fn unwrap(&self, w: &Wrapping) -> Result<Option<MasterKey>> {
        let WrapKind::Passphrase { params, salt } = &w.kind else { return Ok(None) };
        let kek = params.kek(self.passphrase.as_bytes(), salt)?;
        Ok(w.open(&kek))
    }
}

pub struct RecoveryBackend(pub RecoveryKey);

impl KeyBackend for RecoveryBackend {
    fn wrap(&self, master: &MasterKey) -> Result<Wrapping> {
        Wrapping::seal(WrapKind::Recovery, &self.0.kek(), master)
    }

    fn unwrap(&self, w: &Wrapping) -> Result<Option<MasterKey>> {
        if w.kind != WrapKind::Recovery {
            return Ok(None);
        }
        Ok(w.open(&self.0.kek()))
    }
}

/// The contents of `.ledger/keys`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyFile {
    pub wrappings: Vec<Wrapping>,
}

fn int(v: impl Into<Integer>) -> Value {
    Value::Integer(v.into())
}

fn uint_of(v: &Value) -> Result<u32> {
    let i = v.as_integer().ok_or_else(|| anyhow!("expected an integer"))?;
    u32::try_from(i128::from(i)).map_err(|_| anyhow!("integer out of range"))
}

fn bytes_of<const N: usize>(v: &Value) -> Result<[u8; N]> {
    v.as_bytes().and_then(|b| b.as_slice().try_into().ok()).ok_or_else(|| anyhow!("expected {N} bytes"))
}

impl KeyFile {
    /// `[1, "ledger-keys", [wrapping…]]` (specs/formats.md §11.2).
    pub fn encode(&self) -> Vec<u8> {
        let ws = self
            .wrappings
            .iter()
            .map(|w| {
                let kdf = match &w.kind {
                    WrapKind::Passphrase { params, salt } => Value::Array(vec![
                        Value::Text("argon2id".into()),
                        int(0x13u8),
                        int(params.m_cost_kib),
                        int(params.t_cost),
                        int(params.p_cost),
                        Value::Bytes(salt.to_vec()),
                    ]),
                    WrapKind::Recovery => Value::Array(vec![Value::Text("blake3-derive-key".into())]),
                };
                Value::Array(vec![
                    Value::Text(w.name().into()),
                    kdf,
                    Value::Bytes(w.nonce.to_vec()),
                    Value::Bytes(w.wrapped.clone()),
                ])
            })
            .collect();
        to_cbor(&Value::Array(vec![int(1u8), Value::Text(FILE_TAG.into()), Value::Array(ws)]))
    }

    pub fn decode(b: &[u8]) -> Result<Self> {
        let v = from_cbor(b)?;
        let f = v.as_array().ok_or_else(|| anyhow!("key file must be an array"))?;
        if f.len() != 3 || uint_of(&f[0])? != 1 || f[1].as_text() != Some(FILE_TAG) {
            bail!("not a version 1 ledger key file");
        }
        let mut wrappings = Vec::new();
        for w in f[2].as_array().ok_or_else(|| anyhow!("wrappings must be an array"))? {
            let w = w.as_array().filter(|w| w.len() == 4).ok_or_else(|| anyhow!("bad wrapping"))?;
            let kdf = w[1].as_array().ok_or_else(|| anyhow!("bad kdf"))?;
            let kind = match (w[0].as_text(), kdf.first().and_then(Value::as_text)) {
                (Some("passphrase"), Some("argon2id")) if kdf.len() == 6 => {
                    if uint_of(&kdf[1])? != 0x13 {
                        bail!("unsupported Argon2 version");
                    }
                    let params = KdfParams { m_cost_kib: uint_of(&kdf[2])?, t_cost: uint_of(&kdf[3])?, p_cost: uint_of(&kdf[4])? };
                    params.check()?;
                    WrapKind::Passphrase { params, salt: bytes_of(&kdf[5])? }
                }
                (Some("recovery"), Some("blake3-derive-key")) if kdf.len() == 1 => WrapKind::Recovery,
                // Unknown kinds (e.g. a future "keychain") are skipped, not fatal.
                _ => continue,
            };
            let wrapped = w[3].as_bytes().cloned().ok_or_else(|| anyhow!("bad wrapped key"))?;
            wrappings.push(Wrapping { kind, nonce: bytes_of(&w[2])?, wrapped });
        }
        Ok(Self { wrappings })
    }

    pub fn read(path: &Path) -> Result<(Self, Vec<u8>)> {
        let b = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Ok((Self::decode(&b).with_context(|| format!("parsing {}", path.display()))?, b))
    }

    /// Write durably: temp file (mode 0600), fsync, rename, fsync directory.
    pub fn write(&self, path: &Path) -> Result<()> {
        use std::os::unix::fs::OpenOptionsExt;
        let dir = path.parent().ok_or_else(|| anyhow!("key file needs a directory"))?;
        let tmp = dir.join(".keys.tmp");
        {
            let mut f = fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
            f.write_all(&self.encode())?;
            f.sync_all()?;
        }
        fs::rename(&tmp, path)?;
        fs::File::open(dir)?.sync_all()?;
        Ok(())
    }

    /// Try every wrapping `backend` understands.
    pub fn unlock_with(&self, backend: &dyn KeyBackend) -> Result<Option<MasterKey>> {
        for w in &self.wrappings {
            if let Some(k) = backend.unwrap(w)? {
                return Ok(Some(k));
            }
        }
        Ok(None)
    }
}

/// A fresh key file for a new repository: a passphrase wrapping and a
/// recovery wrapping. Returns the master key and the recovery key, which the
/// caller must show once and then forget.
pub fn create(passphrase: &str, params: KdfParams) -> Result<(KeyFile, MasterKey, RecoveryKey)> {
    if passphrase.is_empty() {
        bail!("the passphrase must not be empty");
    }
    let master = MasterKey::generate()?;
    let recovery = RecoveryKey::generate()?;
    let wrappings = vec![
        PassphraseBackend::new(passphrase, params).wrap(&master)?,
        RecoveryBackend(RecoveryKey(recovery.0.clone())).wrap(&master)?,
    ];
    Ok((KeyFile { wrappings }, master, recovery))
}

/// How to unlock an encrypted repository.
#[derive(Clone)]
pub enum Unlock {
    /// `LEDGER_PASSPHRASE`, else `LEDGER_RECOVERY_KEY`, else the prompt
    /// registered with [`set_prompt`]. A secret that worked is remembered for
    /// the rest of the process (so `ledger run` checkpoints don't re-prompt).
    Auto,
    Passphrase(Zeroizing<String>),
    RecoveryKey(Zeroizing<String>),
}

impl Unlock {
    pub fn passphrase(p: &str) -> Self {
        Unlock::Passphrase(Zeroizing::new(p.to_string()))
    }
    pub fn recovery_key(k: &str) -> Self {
        Unlock::RecoveryKey(Zeroizing::new(k.to_string()))
    }
}

type Prompt = fn(&str) -> Result<String>;
static PROMPT: OnceLock<Prompt> = OnceLock::new();
/// The secret that last unlocked a repository through [`Unlock::Auto`].
static AUTO_SECRET: Mutex<Option<Unlock>> = Mutex::new(None);
/// Master keys already unwrapped in this process, by
/// BLAKE3(key file bytes ‖ secret kind ‖ secret): Argon2id runs once per
/// process and secret, not once per `Repo::open`. A different secret never
/// hits the cache, so a wrong passphrase still fails.
static UNLOCKED: Mutex<Option<HashMap<[u8; 32], MasterKey>>> = Mutex::new(None);

/// Register the interactive passphrase prompt (the CLI uses a TTY prompt).
pub fn set_prompt(p: Prompt) {
    let _ = PROMPT.set(p);
}

/// Ask for a passphrase: `LEDGER_PASSPHRASE` if set, else the prompt.
pub fn ask_passphrase(prompt: &str) -> Result<Zeroizing<String>> {
    if let Ok(p) = std::env::var(PASSPHRASE_ENV) {
        return Ok(Zeroizing::new(p));
    }
    match PROMPT.get() {
        Some(f) => Ok(Zeroizing::new(f(prompt)?)),
        None => bail!("a passphrase is needed: set {PASSPHRASE_ENV}"),
    }
}

fn resolve_auto() -> Result<Unlock> {
    if let Some(u) = AUTO_SECRET.lock().unwrap().clone() {
        return Ok(u);
    }
    if let Ok(p) = std::env::var(PASSPHRASE_ENV) {
        return Ok(Unlock::Passphrase(Zeroizing::new(p)));
    }
    if let Ok(k) = std::env::var(RECOVERY_ENV) {
        return Ok(Unlock::RecoveryKey(Zeroizing::new(k)));
    }
    match PROMPT.get() {
        Some(f) => Ok(Unlock::Passphrase(Zeroizing::new(f("Repository passphrase: ")?))),
        None => bail!("this repository is encrypted: set {PASSPHRASE_ENV} (or {RECOVERY_ENV}), or run interactively"),
    }
}

/// Unwrap the master key in `keys_path` with `unlock`.
pub fn unlock(keys_path: &Path, unlock: &Unlock) -> Result<MasterKey> {
    let (file, raw) = KeyFile::read(keys_path)?;
    let secret = match unlock {
        Unlock::Auto => resolve_auto()?,
        u => u.clone(),
    };
    let (tag, text): (u8, &str) = match &secret {
        Unlock::Passphrase(p) => (1, p),
        Unlock::RecoveryKey(k) => (2, k),
        Unlock::Auto => unreachable!(),
    };
    let cache_key = *blake3::Hasher::new().update(&raw).update(&[tag]).update(text.as_bytes()).finalize().as_bytes();
    if let Some(k) = UNLOCKED.lock().unwrap().as_ref().and_then(|m| m.get(&cache_key)) {
        return Ok(k.clone());
    }
    let key = match &secret {
        Unlock::Passphrase(p) => {
            // Params come from each wrapping; these are unused for unwrapping.
            file.unlock_with(&PassphraseBackend::new(p, KdfParams::default()))?
        }
        Unlock::RecoveryKey(k) => file.unlock_with(&RecoveryBackend(RecoveryKey::parse(k)?))?,
        Unlock::Auto => unreachable!(),
    };
    let Some(key) = key else {
        match secret {
            Unlock::Passphrase(_) => bail!("wrong passphrase for this repository"),
            _ => bail!("wrong recovery key for this repository"),
        }
    };
    UNLOCKED.lock().unwrap().get_or_insert_with(HashMap::new).insert(cache_key, key.clone());
    if matches!(unlock, Unlock::Auto) {
        *AUTO_SECRET.lock().unwrap() = Some(secret);
    }
    Ok(key)
}

/// Replace the passphrase wrapping(s) with one for `new` (other wrappings,
/// such as the recovery key, are kept). The caller has unlocked `master`.
pub fn change_passphrase(keys_path: &Path, master: &MasterKey, new: &str, params: KdfParams) -> Result<()> {
    if new.is_empty() {
        bail!("the passphrase must not be empty");
    }
    let (mut file, _) = KeyFile::read(keys_path)?;
    file.wrappings.retain(|w| !matches!(w.kind, WrapKind::Passphrase { .. }));
    file.wrappings.insert(0, PassphraseBackend::new(new, params).wrap(master)?);
    file.write(keys_path)?;
    // Forget cached secrets: the old passphrase must stop working at once.
    *AUTO_SECRET.lock().unwrap() = None;
    if let Some(m) = UNLOCKED.lock().unwrap().as_mut() {
        m.clear();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_file_roundtrip_and_unlock() {
        let (file, master, rk) = create("correct horse", KdfParams::insecure_for_tests()).unwrap();
        let encoded = file.encode();
        assert!(!encoded.windows(32).any(|w| w == master.0), "the master key is never stored in plaintext");
        let decoded = KeyFile::decode(&encoded).unwrap();
        assert_eq!(decoded, file);
        let p = decoded.unlock_with(&PassphraseBackend::new("correct horse", KdfParams::default())).unwrap().unwrap();
        assert_eq!(p.0, master.0);
        assert!(decoded.unlock_with(&PassphraseBackend::new("wrong", KdfParams::default())).unwrap().is_none());
        let shown = rk.display();
        assert_eq!(shown.len(), 52 + 12);
        let r = decoded.unlock_with(&RecoveryBackend(RecoveryKey::parse(&shown.to_uppercase()).unwrap())).unwrap().unwrap();
        assert_eq!(r.0, master.0);
        assert!(RecoveryKey::parse("not-a-key").is_err());
    }

    #[test]
    fn tampered_wrapping_fails() {
        let (file, _, _) = create("pw", KdfParams::insecure_for_tests()).unwrap();
        for i in 0..48 {
            let mut f = file.clone();
            f.wrappings[0].wrapped[i] ^= 1;
            assert!(f.unlock_with(&PassphraseBackend::new("pw", KdfParams::default())).unwrap().is_none());
        }
        // Lowered costs in the file only change the KEK: unlocking fails.
        let mut f = file.clone();
        if let WrapKind::Passphrase { params, .. } = &mut f.wrappings[0].kind {
            params.t_cost = 2;
        }
        assert!(f.unlock_with(&PassphraseBackend::new("pw", KdfParams::default())).unwrap().is_none());
    }

    #[test]
    fn hostile_params_are_rejected() {
        let (mut file, _, _) = create("pw", KdfParams::insecure_for_tests()).unwrap();
        if let WrapKind::Passphrase { params, .. } = &mut file.wrappings[0].kind {
            params.m_cost_kib = u32::MAX;
        }
        assert!(KeyFile::decode(&file.encode()).is_err());
    }
}
