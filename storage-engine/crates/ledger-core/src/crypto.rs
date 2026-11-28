//! Encryption at rest (REQUIREMENTS.md §12, ARCHITECTURE.md §9,
//! specs/formats.md §10).
//!
//! An encrypted repository has a random 256-bit **master key** (wrapped on
//! disk by `keys.rs`, never stored in plaintext). Everything else derives from
//! it with BLAKE3's KDF mode (`blake3::derive_key`, one context string per
//! purpose, so the subkeys are independent):
//!
//! | Subkey        | Used for                                                          |
//! |---------------|-------------------------------------------------------------------|
//! | `id_key`      | keyed BLAKE3 object IDs, chunks included (ENC-4), and keyed Bao outboards (ENC-5) |
//! | `enc_key`     | XChaCha20-Poly1305 over every stored frame and pipeline (ENC-2)   |
//! | `nonce_key`   | keyed BLAKE3 PRF that derives each frame's nonce (below)          |
//! | `outboard_key`| XChaCha20 keystream over outboard node bytes                       |
//! | `meta_key`    | XChaCha20-Poly1305 for metadata blobs that leave the device (ENC-7) |
//! | `index_key`   | reserved for the search index (ARCHITECTURE.md §10)               |
//!
//! # AEAD choice
//!
//! XChaCha20-Poly1305 from RustCrypto's `chacha20poly1305` crate (audited by
//! NCC Group, 2020; the same construction as libsodium's
//! `crypto_aead_xchacha20poly1305_ietf`). It is fast in software on every
//! platform (no AES-NI dependence, constant-time by construction), and its
//! 192-bit nonce makes PRF-derived nonces safe at any realistic volume. AES-GCM
//! has a 96-bit nonce (too short for derived nonces) and AES-GCM-SIV would also
//! work but is slower without hardware AES and less widely deployed in Rust.
//!
//! # Nonces: synthetic, derived from the exact bytes being encrypted
//!
//! ```text
//! aad(i)   = "LGE1" ‖ kind_byte ‖ object_hash(32) ‖ frame_size u32le ‖ raw_len u64le ‖ i u32le
//! nonce(i) = BLAKE3-keyed(nonce_key, aad(i) ‖ msg)[0..24]
//! sealed   = nonce(i) ‖ XChaCha20-Poly1305(enc_key, nonce(i), aad(i), msg)    (ciphertext ‖ 16-byte tag)
//! ```
//!
//! `msg` is the frame's bytes *after* the codec pipeline (xor, bg, zstd), i.e.
//! exactly what the cipher consumes; `i` is the frame index, or `0xFFFFFFFF`
//! for the sealed pipeline.
//!
//! **Why not `nonce = f(chunk_id, frame_index)`?** That is safe only if a
//! given (chunk, frame) always encrypts the *same* message. It does not:
//! zstd output can change between library versions or levels, the same chunk
//! can be written once as a delta and (after GC deleted it) again as a plain
//! chunk or against another base, and the "compression didn't pay" decision
//! depends on the encoder. Each of those would encrypt two different messages
//! under one (key, nonce), which for a stream cipher reveals their XOR and for
//! Poly1305 allows forgeries.
//!
//! **Uniqueness argument.** Encryption under `enc_key` is a deterministic
//! function `E(nonce, aad, msg)`, and here `nonce = F(aad ‖ msg)` with `F` a
//! PRF (keyed BLAKE3 under an independent key). Take any two encryptions.
//! * If `(aad, msg)` are equal, the nonces are equal *and so are the outputs*:
//!   the same ciphertext is produced twice. No keystream is ever applied to
//!   two different messages, so nothing leaks beyond "these two stored frames
//!   are identical", which the backend could see anyway.
//! * If `(aad, msg)` differ, the nonces collide only if `F` collides on 192
//!   bits: for q encryptions, probability at most q²/2¹⁹³ (q = 2⁴⁸ frames,
//!   256 PiB of data, gives 2⁻⁹⁷). Note that `aad` binds the object ID and the
//!   frame index, so equal frames in different places get different nonces.
//!
//! So a nonce is never reused for a different message, without any state
//! (no counters to keep in sync across processes or devices), and whatever
//! the compressor or delta encoder does. This is the "synthetic IV" idea of
//! deterministic authenticated encryption (Rogaway–Shrimpton, SIV) with the IV
//! computed by a separate PRF and stored next to the ciphertext; decryption
//! does not need to recompute it, because Poly1305 authenticates everything.
//!
//! **Binding.** `aad` covers the object's kind and ID, the frame size, the
//! plaintext length and the frame index, so a frame cannot be moved to another
//! object or position, and the cleartext header fields cannot be changed
//! without every frame failing to decrypt. The remaining header bytes (magic,
//! version, flags, reserved, lengths, frame table) are validated exactly, and
//! changing any of them makes the parser or an AEAD check fail.
//!
//! # Outboards
//!
//! Outboard nodes are keyed chaining values of plaintext, so they are not
//! secret-free: equal 16 KiB groups at equal offsets in two chunks have equal
//! nodes. They are encrypted with XChaCha20 (no tag) under `outboard_key`,
//! nonce = `BLAKE3-keyed(nonce_key, "LGO1" ‖ chunk_hash)[0..24]`, keystream
//! position = byte offset − 16 (the 16-byte header stays clear, so range reads
//! can still fetch single nodes). No tag is needed: every node is verified
//! against the keyed chunk ID by the Merkle check, so any change is caught.
//! The nonce is per chunk ID, and a chunk ID determines its outboard bytes
//! (both are functions of the plaintext), so a nonce is only ever used for
//! one message.
//!
//! # What leaks (ENC-1)
//!
//! The backend sees only: ciphertext, keyed object IDs, each object's kind
//! (pack index entry and loose key suffix), plaintext length (`raw_len`),
//! frame size and stored frame lengths (so: approximate file sizes and
//! per-frame compressibility), the number of objects of each kind (roughly
//! the number of distinct file versions and directory versions, but not
//! which belongs where), pack sizes and write times, and the access pattern
//! (which objects are read or written, when, and in what order, including
//! that a delta chunk is read together with its base, and timing). It does
//! not see plaintext, file or directory names, the tree structure, delta
//! relationships stored in pipelines, or any unkeyed hash of plaintext.

use crate::id::{Kind, ObjectId};
use anyhow::{anyhow, bail, Result};
use chacha20::cipher::{KeyIvInit, StreamCipher, StreamCipherSeek};
use chacha20::XChaCha20;
use chacha20poly1305::aead::{AeadInPlace, KeyInit};
use chacha20poly1305::{Tag, XChaCha20Poly1305, XNonce};
use zeroize::{Zeroize, ZeroizeOnDrop};

pub const NONCE_LEN: usize = 24;
pub const TAG_LEN: usize = 16;
/// Bytes a sealed frame adds to its message: nonce plus tag.
pub const SEAL_OVERHEAD: usize = NONCE_LEN + TAG_LEN;
/// Frame index used in the AAD of an object's sealed pipeline. Never a frame
/// index: `frame_count` is a u32, so indices are at most `u32::MAX - 1`.
pub const PIPELINE_INDEX: u32 = u32::MAX;
const AAD_MAGIC: &[u8; 4] = b"LGE1";
const AAD_LEN: usize = 4 + 1 + 32 + 4 + 8 + 4;

/// KDF context strings (specs/formats.md §11.1). Changing one is a format change.
pub mod context {
    pub const ID: &str = "ledger 2026-11 object id key v1";
    pub const ENC: &str = "ledger 2026-11 frame encryption key v1";
    pub const NONCE: &str = "ledger 2026-11 frame nonce key v1";
    pub const OUTBOARD: &str = "ledger 2026-11 outboard encryption key v1";
    pub const META: &str = "ledger 2026-11 metadata encryption key v1";
    pub const INDEX: &str = "ledger 2026-11 index key v1";
}

/// The repository master key: 32 random bytes, zeroed on drop.
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct MasterKey(pub(crate) [u8; 32]);

impl MasterKey {
    /// A fresh key from the operating system's CSPRNG.
    pub fn generate() -> Result<Self> {
        let mut k = [0u8; 32];
        getrandom::getrandom(&mut k).map_err(|e| anyhow!("OS random number generator failed: {e}"))?;
        Ok(Self(k))
    }

    /// For test vectors and tests only: a master key from known bytes.
    pub fn from_bytes(b: [u8; 32]) -> Self {
        Self(b)
    }
}

/// Subkeys derived from the master key.
#[derive(ZeroizeOnDrop)]
pub struct RepoKeys {
    id_key: [u8; 32],
    nonce_key: [u8; 32],
    outboard_key: [u8; 32],
    index_key: [u8; 32],
    // The cipher zeroizes its own key on drop (chacha20poly1305 implements ZeroizeOnDrop).
    #[zeroize(skip)]
    enc: XChaCha20Poly1305,
    #[zeroize(skip)]
    meta: XChaCha20Poly1305,
}

impl RepoKeys {
    pub fn derive(master: &MasterKey) -> Self {
        let d = |ctx: &str| blake3::derive_key(ctx, &master.0);
        let mut enc_key = d(context::ENC);
        let mut meta_key = d(context::META);
        let keys = Self {
            id_key: d(context::ID),
            nonce_key: d(context::NONCE),
            outboard_key: d(context::OUTBOARD),
            index_key: d(context::INDEX),
            enc: XChaCha20Poly1305::new((&enc_key).into()),
            meta: XChaCha20Poly1305::new((&meta_key).into()),
        };
        enc_key.zeroize();
        meta_key.zeroize();
        keys
    }

    /// The keyed-BLAKE3 key for object IDs and outboards.
    pub fn id_key(&self) -> &[u8; 32] {
        &self.id_key
    }

    /// Reserved for the search index (ARCHITECTURE.md §9 key hierarchy).
    pub fn index_key(&self) -> &[u8; 32] {
        &self.index_key
    }

    /// A sealer for the frames of object `id`.
    pub fn sealer(&self, id: &ObjectId) -> Sealer<'_> {
        Sealer { keys: self, kind: id.kind(), hash: *id.hash() }
    }

    fn outboard_cipher(&self, chunk: &ObjectId) -> XChaCha20 {
        let mut h = blake3::Hasher::new_keyed(&self.nonce_key);
        h.update(crate::outboard::MAGIC);
        h.update(chunk.hash());
        let n = h.finalize();
        XChaCha20::new((&self.outboard_key).into(), XNonce::from_slice(&n.as_bytes()[..NONCE_LEN]))
    }

    /// Encrypt or decrypt (XOR is symmetric) `bytes`, which sit at byte
    /// offset `at` of chunk `chunk`'s outboard. The 16-byte header is left
    /// clear; node bytes at offset `o` use keystream position `o - 16`.
    pub fn crypt_outboard(&self, chunk: &ObjectId, at: u64, bytes: &mut [u8]) {
        let hl = crate::outboard::HEADER_LEN as u64;
        let skip = hl.saturating_sub(at).min(bytes.len() as u64) as usize;
        let body = &mut bytes[skip..];
        if body.is_empty() {
            return;
        }
        let mut c = self.outboard_cipher(chunk);
        c.seek(at + skip as u64 - hl);
        c.apply_keystream(body);
    }

    /// Encrypt a metadata blob that leaves the device (ENC-7: refs, event
    /// log, sync manifests). `context` names what it is (e.g. `"ref main"`)
    /// and is authenticated, so a blob cannot be replayed as something else.
    /// Random nonce: these are not content-addressed.
    /// Layout: nonce(24) ‖ ciphertext ‖ tag(16).
    pub fn seal_blob(&self, context: &str, plain: &[u8]) -> Result<Vec<u8>> {
        let mut nonce = [0u8; NONCE_LEN];
        getrandom::getrandom(&mut nonce).map_err(|e| anyhow!("OS random number generator failed: {e}"))?;
        let mut out = Vec::with_capacity(plain.len() + SEAL_OVERHEAD);
        out.extend_from_slice(&nonce);
        out.extend_from_slice(plain);
        let tag = self
            .meta
            .encrypt_in_place_detached(XNonce::from_slice(&nonce), context.as_bytes(), &mut out[NONCE_LEN..])
            .map_err(|_| anyhow!("encryption failed"))?;
        out.extend_from_slice(&tag);
        Ok(out)
    }

    /// Inverse of [`Self::seal_blob`].
    pub fn open_blob(&self, context: &str, sealed: &[u8]) -> Result<Vec<u8>> {
        open_with(&self.meta, context.as_bytes(), sealed)
    }
}

fn open_with(cipher: &XChaCha20Poly1305, aad: &[u8], sealed: &[u8]) -> Result<Vec<u8>> {
    if sealed.len() < SEAL_OVERHEAD {
        bail!("integrity error: sealed data too short");
    }
    let (nonce, rest) = sealed.split_at(NONCE_LEN);
    let (ct, tag) = rest.split_at(rest.len() - TAG_LEN);
    let mut buf = ct.to_vec();
    cipher
        .decrypt_in_place_detached(XNonce::from_slice(nonce), aad, &mut buf, Tag::from_slice(tag))
        .map_err(|_| anyhow!("integrity error: decryption failed (data modified, or wrong key)"))?;
    Ok(buf)
}

/// Seals and opens the frames of one object (see the module docs).
pub struct Sealer<'a> {
    keys: &'a RepoKeys,
    kind: Kind,
    hash: [u8; 32],
}

impl Sealer<'_> {
    fn aad(&self, frame_size: u32, raw_len: u64, index: u32) -> [u8; AAD_LEN] {
        let mut a = [0u8; AAD_LEN];
        a[..4].copy_from_slice(AAD_MAGIC);
        a[4] = self.kind as u8;
        a[5..37].copy_from_slice(&self.hash);
        a[37..41].copy_from_slice(&frame_size.to_le_bytes());
        a[41..49].copy_from_slice(&raw_len.to_le_bytes());
        a[49..53].copy_from_slice(&index.to_le_bytes());
        a
    }

    /// `nonce ‖ ciphertext ‖ tag` for frame `index` (or [`PIPELINE_INDEX`]).
    pub fn seal(&self, frame_size: u32, raw_len: u64, index: u32, msg: &[u8]) -> Result<Vec<u8>> {
        let aad = self.aad(frame_size, raw_len, index);
        let mut h = blake3::Hasher::new_keyed(&self.keys.nonce_key);
        h.update(&aad);
        h.update(msg);
        let n = h.finalize();
        let nonce = XNonce::from_slice(&n.as_bytes()[..NONCE_LEN]);
        let mut out = Vec::with_capacity(msg.len() + SEAL_OVERHEAD);
        out.extend_from_slice(nonce);
        out.extend_from_slice(msg);
        let tag = self
            .keys
            .enc
            .encrypt_in_place_detached(nonce, &aad, &mut out[NONCE_LEN..])
            .map_err(|_| anyhow!("encryption failed"))?;
        out.extend_from_slice(&tag);
        Ok(out)
    }

    /// Authenticate and decrypt a sealed frame.
    pub fn open(&self, frame_size: u32, raw_len: u64, index: u32, sealed: &[u8]) -> Result<Vec<u8>> {
        let aad = self.aad(frame_size, raw_len, index);
        let what = if index == PIPELINE_INDEX { "pipeline".to_string() } else { format!("frame {index}") };
        open_with(&self.keys.enc, &aad, sealed).map_err(|e| anyhow!("{e:#} ({what})"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys() -> RepoKeys {
        RepoKeys::derive(&MasterKey::from_bytes([0x42; 32]))
    }

    #[test]
    fn seal_open_roundtrip_and_binding() {
        let k = keys();
        let id = ObjectId::new(Kind::Chunk, [1; 32]);
        let s = k.sealer(&id);
        let sealed = s.seal(100, 5, 0, b"hello").unwrap();
        assert_eq!(sealed.len(), 5 + SEAL_OVERHEAD);
        assert_eq!(s.open(100, 5, 0, &sealed).unwrap(), b"hello");
        // Deterministic: the same input gives the same bytes (and nonce).
        assert_eq!(s.seal(100, 5, 0, b"hello").unwrap(), sealed);
        // A different message gets a different nonce.
        assert_ne!(s.seal(100, 5, 0, b"hellp").unwrap()[..NONCE_LEN], sealed[..NONCE_LEN]);
        // Bound to index, sizes, kind and ID.
        assert!(s.open(100, 5, 1, &sealed).is_err());
        assert!(s.open(101, 5, 0, &sealed).is_err());
        assert!(s.open(100, 6, 0, &sealed).is_err());
        assert!(k.sealer(&ObjectId::new(Kind::Tree, [1; 32])).open(100, 5, 0, &sealed).is_err());
        assert!(k.sealer(&ObjectId::new(Kind::Chunk, [2; 32])).open(100, 5, 0, &sealed).is_err());
        // Every byte is authenticated.
        for i in 0..sealed.len() {
            let mut bad = sealed.clone();
            bad[i] ^= 0x01;
            assert!(s.open(100, 5, 0, &bad).is_err(), "byte {i}");
        }
        // Another master key cannot open it.
        let other = RepoKeys::derive(&MasterKey::from_bytes([0x43; 32]));
        assert!(other.sealer(&id).open(100, 5, 0, &sealed).is_err());
    }

    #[test]
    fn outboard_crypt_is_seekable_and_symmetric() {
        let k = keys();
        let id = ObjectId::new(Kind::Chunk, [3; 32]);
        let orig: Vec<u8> = (0..400u32).map(|i| i as u8).collect();
        let mut whole = orig.clone();
        k.crypt_outboard(&id, 0, &mut whole);
        assert_eq!(whole[..16], orig[..16], "header stays clear");
        assert_ne!(whole[16..], orig[16..]);
        // Decrypting a sub-range at its offset matches.
        let mut part = whole[80..208].to_vec();
        k.crypt_outboard(&id, 80, &mut part);
        assert_eq!(part, orig[80..208]);
        let mut part = whole[10..50].to_vec();
        k.crypt_outboard(&id, 10, &mut part);
        assert_eq!(part, orig[10..50]);
        k.crypt_outboard(&id, 0, &mut whole);
        assert_eq!(whole, orig);
    }

    #[test]
    fn blobs_roundtrip_and_bind_context() {
        let k = keys();
        let b = k.seal_blob("ref main", b"k_abc").unwrap();
        assert_eq!(k.open_blob("ref main", &b).unwrap(), b"k_abc");
        assert!(k.open_blob("ref other", &b).is_err());
        assert_ne!(k.seal_blob("ref main", b"k_abc").unwrap(), b, "random nonce");
    }

    #[test]
    fn subkeys_are_independent() {
        let k = keys();
        let all = [k.id_key, k.nonce_key, k.outboard_key, k.index_key];
        for i in 0..all.len() {
            for j in i + 1..all.len() {
                assert_ne!(all[i], all[j]);
            }
        }
    }
}
