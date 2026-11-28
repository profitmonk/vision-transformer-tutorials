//! Stored chunk format (ARCHITECTURE.md §4.1, specs/formats.md).
//!
//! A stored chunk is a header, a frame table and independently decodable
//! frames. Each frame is the plaintext slice run through the codec pipeline
//! (transforms, then an entropy codec). Any byte range can be read by decoding
//! only the frames that cover it.
//!
//! Layout (all integers little-endian):
//!
//! ```text
//! magic        4  "LGC2"
//! version      1  = 1
//! flags        1  bit0 encrypted (§10 of specs/formats.md), bit1 has_outboard (never set)
//! reserved     2  = 0
//! frame_size   4  plaintext bytes per frame (last frame may be shorter)
//! raw_len      8  total plaintext length
//! pipe_len     2  length of the pipeline encoding
//! pipeline     …  CBOR array of stages, e.g. [["bg",2],["zstd",3]]
//! frame_count  4
//! table        frame_count × (offset u64, len u32), offsets relative to data start
//! data         frames
//! ```
//!
//! A **delta chunk** (§5.4) starts its pipeline with `["xor", <base hash>]`:
//! each frame's plaintext was XORed with the base chunk's plaintext at the same
//! offsets before the other stages ran. Decoding needs the base's plaintext, so
//! [`decode_chunk`] refuses delta chunks; `ObjectStore::get_chunk` fetches and
//! verifies the base, then calls [`decode_delta_chunk`].
//!
//! An **encrypted** object (flags bit0, `crypto.rs`) has the same layout, but
//! the pipeline field and every frame are sealed with XChaCha20-Poly1305:
//! `nonce(24) ‖ ciphertext ‖ tag(16)`. Sealing is the last step of encoding
//! (after xor, bg and zstd) and opening the first step of decoding, so delta
//! and compression work on plaintext exactly as in unencrypted repositories.
//! Every function that reads or writes frames has a `*_sealed` form taking an
//! optional [`Sealer`]; the unsealed forms refuse encrypted objects.

use crate::crypto::{Sealer, PIPELINE_INDEX};
use crate::id::{Kind, ObjectId};
use crate::objects::{from_cbor, to_cbor};
use anyhow::{anyhow, bail, Result};
use ciborium::value::{Integer, Value};
use std::io::Read;

pub const MAGIC: &[u8; 4] = b"LGC2";
pub const VERSION: u8 = 1;

/// Frame size for large-profile chunks (§4.1). Doc-profile chunks are one frame.
pub const LARGE_FRAME_SIZE: u32 = 256 * 1024;

/// Compression must save at least this share (in percent) or the chunk is stored raw.
const MIN_SAVING_PERCENT: usize = 5;

/// Lengths in a header are untrusted: decoders reserve at most this much up
/// front and grow only as real data is produced.
const MAX_UNTRUSTED_PREALLOC: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Split n-byte values into n byte planes (helps fp16/bf16/fp32 tensors).
    ByteGroup(u8),
    /// zstd at the given level.
    Zstd(i32),
    /// XOR with the plaintext of the base chunk (by hash) at the same offsets.
    /// Only valid as the first stage. Where the base is shorter than the
    /// chunk, the remaining bytes are XORed with zero, i.e. kept as they are.
    Xor([u8; 32]),
}

fn encode_pipeline(stages: &[Stage]) -> Vec<u8> {
    let v = Value::Array(
        stages
            .iter()
            .map(|s| match s {
                Stage::ByteGroup(n) => Value::Array(vec![
                    Value::Text("bg".into()),
                    Value::Integer(Integer::from(*n)),
                ]),
                Stage::Zstd(l) => Value::Array(vec![
                    Value::Text("zstd".into()),
                    Value::Integer(Integer::from(*l)),
                ]),
                Stage::Xor(h) => Value::Array(vec![Value::Text("xor".into()), Value::Bytes(h.to_vec())]),
            })
            .collect(),
    );
    to_cbor(&v)
}

fn decode_pipeline(b: &[u8]) -> Result<Vec<Stage>> {
    let v = from_cbor(b)?;
    let stages = v.as_array().ok_or_else(|| anyhow!("pipeline must be an array"))?;
    stages
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let f = s.as_array().ok_or_else(|| anyhow!("stage must be an array"))?;
            let name = f.first().and_then(|v| v.as_text()).ok_or_else(|| anyhow!("stage name"))?;
            if name == "xor" {
                // XOR works on plaintext offsets, so it can only be the first stage.
                if i != 0 {
                    bail!("xor must be the first pipeline stage");
                }
                let h = f.get(1).and_then(|v| v.as_bytes()).ok_or_else(|| anyhow!("xor needs a base hash"))?;
                let h = h.as_slice().try_into().map_err(|_| anyhow!("xor base hash must be 32 bytes"))?;
                return Ok(Stage::Xor(h));
            }
            let param = f
                .get(1)
                .and_then(|v| v.as_integer())
                .map(i128::from)
                .ok_or_else(|| anyhow!("stage param"))?;
            Ok(match name {
                "bg" if (1..=16).contains(&param) => Stage::ByteGroup(param as u8),
                "zstd" if (-7..=22).contains(&param) => Stage::Zstd(param as i32),
                _ => bail!("unknown or invalid pipeline stage {name}({param})"),
            })
        })
        .collect()
}

pub fn byte_group(data: &[u8], n: usize) -> Vec<u8> {
    if n <= 1 {
        return data.to_vec();
    }
    let body = data.len() / n * n;
    let mut out = Vec::with_capacity(data.len());
    for plane in 0..n {
        out.extend(data[..body].iter().skip(plane).step_by(n));
    }
    out.extend_from_slice(&data[body..]);
    out
}

pub fn byte_ungroup(data: &[u8], n: usize) -> Vec<u8> {
    if n <= 1 {
        return data.to_vec();
    }
    let body = data.len() / n * n;
    let per_plane = body / n;
    let mut out = vec![0u8; data.len()];
    for plane in 0..n {
        let src = &data[plane * per_plane..(plane + 1) * per_plane];
        for (i, b) in src.iter().enumerate() {
            out[i * n + plane] = *b;
        }
    }
    out[body..].copy_from_slice(&data[body..]);
    out
}

/// XOR `data` with `base` in place; bytes past the end of `base` are unchanged.
/// XOR is its own inverse, so this both applies and undoes the stage.
pub fn xor_with(data: &mut [u8], base: &[u8]) {
    for (d, b) in data.iter_mut().zip(base) {
        *d ^= b;
    }
}

/// The part of `base` that lines up with plaintext bytes `[start, start+len)`.
fn base_slice(base: &[u8], start: usize, len: usize) -> &[u8] {
    &base[start.min(base.len())..(start + len).min(base.len())]
}

/// `base` is the base chunk's plaintext for this frame's byte range (possibly
/// shorter, or empty); only the `xor` stage reads it.
fn apply(data: &[u8], stages: &[Stage], base: &[u8]) -> Result<Vec<u8>> {
    let mut cur = data.to_vec();
    for s in stages {
        cur = match s {
            Stage::ByteGroup(n) => byte_group(&cur, *n as usize),
            Stage::Zstd(l) => zstd::bulk::compress(&cur, *l)?,
            Stage::Xor(_) => {
                xor_with(&mut cur, base);
                cur
            }
        };
    }
    Ok(cur)
}

/// Decompress one zstd frame that must hold exactly `raw_len` bytes.
///
/// `raw_len` comes from an untrusted header, so it is not used to size the
/// output up front: memory grows only with bytes actually produced, and
/// decoding stops one byte past the expected length.
fn zstd_decompress(data: &[u8], raw_len: usize) -> Result<Vec<u8>> {
    if let Ok(Some(n)) = zstd::zstd_safe::get_frame_content_size(data) {
        if n != raw_len as u64 {
            bail!("zstd frame holds {n} bytes, expected {raw_len}");
        }
    }
    let mut out = Vec::with_capacity(raw_len.min(MAX_UNTRUSTED_PREALLOC));
    zstd::stream::read::Decoder::with_buffer(data)?.take(raw_len as u64 + 1).read_to_end(&mut out)?;
    Ok(out)
}

fn unapply(data: &[u8], stages: &[Stage], raw_len: usize, base: &[u8]) -> Result<Vec<u8>> {
    // Without a decompressor in the pipeline, the stored bytes are the
    // plaintext length: reject a mismatch before any work.
    if !stages.iter().any(|s| matches!(s, Stage::Zstd(_))) && data.len() != raw_len {
        bail!("frame stores {} bytes, expected {raw_len}", data.len());
    }
    let mut cur = data.to_vec();
    for s in stages.iter().rev() {
        cur = match s {
            Stage::ByteGroup(n) => byte_ungroup(&cur, *n as usize),
            Stage::Zstd(_) => zstd_decompress(&cur, raw_len)?,
            Stage::Xor(_) => {
                xor_with(&mut cur, base);
                cur
            }
        };
    }
    if cur.len() != raw_len {
        bail!("frame decoded to {} bytes, expected {raw_len}", cur.len());
    }
    Ok(cur)
}

/// Encode plaintext as a stored chunk.
///
/// `frame_size = None` stores the chunk as a single frame (doc profile).
/// Returns the encoded bytes; compression is dropped if it doesn't pay (§5.4).
pub fn encode_chunk(plain: &[u8], stages: &[Stage], frame_size: Option<u32>) -> Result<Vec<u8>> {
    encode_frames(plain, stages.to_vec(), frame_size, &[], None)
}

/// [`encode_chunk`], then seal the pipeline and every frame if `seal` is given.
pub fn encode_chunk_sealed(plain: &[u8], stages: &[Stage], frame_size: Option<u32>, seal: Option<&Sealer>) -> Result<Vec<u8>> {
    encode_frames(plain, stages.to_vec(), frame_size, &[], seal)
}

/// Encode plaintext as a delta chunk against `base`, the plaintext of chunk
/// `base_id`: the pipeline becomes `[xor(base_id), stages…]`.
///
/// As with [`encode_chunk`], if the pipeline saves under 5% on the first frame
/// it is dropped entirely and the result is an ordinary raw chunk.
pub fn encode_delta_chunk(
    plain: &[u8],
    base_id: &ObjectId,
    base: &[u8],
    stages: &[Stage],
    frame_size: Option<u32>,
) -> Result<Vec<u8>> {
    encode_delta_chunk_sealed(plain, base_id, base, stages, frame_size, None)
}

/// [`encode_delta_chunk`], sealed if `seal` is given. The XOR runs on
/// plaintext, before compression and encryption.
pub fn encode_delta_chunk_sealed(
    plain: &[u8],
    base_id: &ObjectId,
    base: &[u8],
    stages: &[Stage],
    frame_size: Option<u32>,
    seal: Option<&Sealer>,
) -> Result<Vec<u8>> {
    let mut pipeline = vec![Stage::Xor(*base_id.hash())];
    pipeline.extend_from_slice(stages);
    encode_frames(plain, pipeline, frame_size, base, seal)
}

fn encode_frames(plain: &[u8], mut stages: Vec<Stage>, frame_size: Option<u32>, base: &[u8], seal: Option<&Sealer>) -> Result<Vec<u8>> {
    let fs = match frame_size {
        Some(fs) if (fs as usize) < plain.len() => fs as usize,
        _ => plain.len().max(1),
    };
    let slices: Vec<&[u8]> = if plain.is_empty() { vec![] } else { plain.chunks(fs).collect() };

    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(slices.len());
    if !stages.is_empty() {
        if let Some(first) = slices.first() {
            let trial = apply(first, &stages, base_slice(base, 0, first.len()))?;
            if trial.len() * 100 > first.len() * (100 - MIN_SAVING_PERCENT) {
                stages.clear();
            } else {
                encoded.push(trial);
            }
        }
    }
    for (i, s) in slices.iter().enumerate().skip(encoded.len()) {
        encoded.push(apply(s, &stages, base_slice(base, i * fs, s.len()))?);
    }

    let mut pipe = encode_pipeline(&stages);
    let mut flags = 0u8;
    if let Some(seal) = seal {
        // Sealing happens after the pipeline (and the "did it pay" decision
        // above), so the encoded bytes are what the cipher consumes.
        if encoded.len() >= PIPELINE_INDEX as usize {
            bail!("too many frames to encrypt");
        }
        let (fs32, raw) = (fs as u32, plain.len() as u64);
        for (i, e) in encoded.iter_mut().enumerate() {
            *e = seal.seal(fs32, raw, i as u32, e)?;
        }
        pipe = seal.seal(fs32, raw, PIPELINE_INDEX, &pipe)?;
        flags |= FLAG_ENCRYPTED;
    }
    let data_len: usize = encoded.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(32 + pipe.len() + encoded.len() * 12 + data_len);
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(flags);
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&(fs as u32).to_le_bytes());
    out.extend_from_slice(&(plain.len() as u64).to_le_bytes());
    out.extend_from_slice(&(pipe.len() as u16).to_le_bytes());
    out.extend_from_slice(&pipe);
    out.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
    let mut off = 0u64;
    for e in &encoded {
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&(e.len() as u32).to_le_bytes());
        off += e.len() as u64;
    }
    for e in &encoded {
        out.extend_from_slice(e);
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct ChunkHeader {
    pub frame_size: u32,
    pub raw_len: u64,
    pub stages: Vec<Stage>,
    /// (offset relative to data start, stored length)
    pub frames: Vec<(u64, u32)>,
    pub data_offset: usize,
    /// Flags bit0: the pipeline and frames are sealed (`crypto.rs`).
    pub encrypted: bool,
}

/// Flags bit0.
pub const FLAG_ENCRYPTED: u8 = 1;

fn take<'a>(b: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
    let end = pos.checked_add(n).filter(|&e| e <= b.len()).ok_or_else(|| anyhow!("truncated chunk"))?;
    let s = &b[*pos..end];
    *pos = end;
    Ok(s)
}

/// Parse the fixed fields and the pipeline: `(frame_size, raw_len, stages, encrypted)`.
///
/// With `seal` (an encrypted repository) the object must be encrypted, and
/// its pipeline is opened; without, encrypted objects are refused.
fn parse_prefix(b: &[u8], p: &mut usize, seal: Option<&Sealer>) -> Result<(u32, u64, Vec<Stage>, bool)> {
    if take(b, p, 4)? != MAGIC {
        bail!("bad chunk magic");
    }
    let version = take(b, p, 1)?[0];
    if version != VERSION {
        bail!("chunk version {version} not supported");
    }
    let flags = take(b, p, 1)?[0];
    let encrypted = flags & FLAG_ENCRYPTED != 0;
    let reserved = take(b, p, 2)?;
    match seal {
        None if encrypted => bail!("object is encrypted, but the repository was opened without its key"),
        Some(_) if !encrypted => bail!("integrity error: unencrypted object in an encrypted repository"),
        // Encrypted objects are strict about every cleartext byte.
        Some(_) if flags != FLAG_ENCRYPTED || reserved != [0, 0] => bail!("bad flags or reserved bytes in encrypted object"),
        _ => {}
    }
    let frame_size = u32::from_le_bytes(take(b, p, 4)?.try_into()?);
    let raw_len = u64::from_le_bytes(take(b, p, 8)?.try_into()?);
    if raw_len > MAX_RAW_LEN {
        bail!("chunk claims {raw_len} bytes, over the {MAX_RAW_LEN}-byte limit");
    }
    let pipe_len = u16::from_le_bytes(take(b, p, 2)?.try_into()?) as usize;
    let field = take(b, p, pipe_len)?;
    let stages = match seal {
        Some(s) => decode_pipeline(&s.open(frame_size, raw_len, PIPELINE_INDEX, field)?)?,
        None => decode_pipeline(field)?,
    };
    Ok((frame_size, raw_len, stages, encrypted))
}

/// Leading bytes of a stored chunk that [`peek_header`] needs for every
/// pipeline written today (the longest prefix, with `[xor, bg, zstd]`, is 74
/// bytes; 114 when encrypted, the sealed pipeline adding 40).
pub const HEADER_PEEK_LEN: usize = 128;

/// `(raw_len, stages)` from the first bytes of a stored chunk, without the
/// frame table, so delta bases can be found with a small ranged read. Fails
/// (as truncated) if the pipeline extends past the end of `b`.
pub fn peek_header(b: &[u8]) -> Result<(u64, Vec<Stage>)> {
    peek_header_sealed(b, None)
}

/// [`peek_header`] for an object that may be encrypted (`seal` given).
pub fn peek_header_sealed(b: &[u8], seal: Option<&Sealer>) -> Result<(u64, Vec<Stage>)> {
    let (_, raw_len, stages, _) = parse_prefix(b, &mut 0, seal)?;
    Ok((raw_len, stages))
}

pub fn parse_header(b: &[u8]) -> Result<ChunkHeader> {
    parse_header_sealed(b, None)
}

/// [`parse_header`] for an object that may be encrypted (`seal` given).
pub fn parse_header_sealed(b: &[u8], seal: Option<&Sealer>) -> Result<ChunkHeader> {
    let mut p = 0;
    let (frame_size, raw_len, stages, encrypted) = parse_prefix(b, &mut p, seal)?;
    let count = u32::from_le_bytes(take(b, &mut p, 4)?.try_into()?) as usize;
    if count > (b.len() - p) / 12 {
        bail!("truncated chunk: frame table of {count} entries does not fit");
    }
    if frame_size == 0 && raw_len > 0 {
        bail!("frame size is 0");
    }
    let mut frames = Vec::with_capacity(count);
    for _ in 0..count {
        let off = u64::from_le_bytes(take(b, &mut p, 8)?.try_into()?);
        let len = u32::from_le_bytes(take(b, &mut p, 4)?.try_into()?);
        frames.push((off, len));
    }
    let expected = if raw_len == 0 { 0 } else { raw_len.div_ceil(frame_size.max(1) as u64) as usize };
    if count != expected {
        bail!("frame count {count} does not match raw_len {raw_len} / frame_size {frame_size}");
    }
    Ok(ChunkHeader { frame_size, raw_len, stages, frames, data_offset: p, encrypted })
}

/// Largest plaintext any stored object may claim (specs/formats.md §3).
/// Real chunks are at most 16 MiB and structured objects tens of MB; the
/// limit keeps hostile length claims far from integer-overflow territory in
/// every reader (frame arithmetic, Bao tree shapes).
pub const MAX_RAW_LEN: u64 = 1 << 32;

/// Length of the header and frame table, given at least the first
/// `22 + pipe_len + 4` bytes of a stored chunk. Lets a reader fetch just the
/// header of a large chunk before fetching selected frames.
pub fn header_len(prefix: &[u8]) -> Result<usize> {
    let pipe_len = u16::from_le_bytes(prefix.get(20..22).ok_or_else(|| anyhow!("truncated chunk"))?.try_into()?) as usize;
    let at = 22 + pipe_len;
    let count = u32::from_le_bytes(prefix.get(at..at + 4).ok_or_else(|| anyhow!("truncated chunk"))?.try_into()?) as usize;
    Ok(at + 4 + count * 12)
}

impl ChunkHeader {
    /// The base chunk of a delta chunk, if this is one.
    pub fn delta_base(&self) -> Option<ObjectId> {
        delta_base_of(&self.stages)
    }

    /// Decode frame `i` from its stored bytes alone (partial reads).
    /// Delta chunks are refused: their frames need the base's bytes, so the
    /// object store decodes them whole through the chain instead.
    pub fn decode_frame_bytes(&self, i: usize, stored: &[u8]) -> Result<Vec<u8>> {
        self.decode_frame_bytes_sealed(i, stored, None)
    }

    /// [`Self::decode_frame_bytes`] for a possibly encrypted object.
    pub fn decode_frame_bytes_sealed(&self, i: usize, stored: &[u8], seal: Option<&Sealer>) -> Result<Vec<u8>> {
        self.refuse_delta()?;
        let opened = self.open_frame(i, stored, seal)?;
        unapply(&opened, &self.stages, self.frame_raw_len(i), &[])
    }

    /// The frame's pipeline-encoded bytes: decrypted if the object is encrypted.
    fn open_frame<'a>(&self, i: usize, stored: &'a [u8], seal: Option<&Sealer>) -> Result<std::borrow::Cow<'a, [u8]>> {
        match (self.encrypted, seal) {
            (false, _) => Ok(stored.into()),
            (true, Some(s)) => Ok(s.open(self.frame_size, self.raw_len, i as u32, stored)?.into()),
            (true, None) => bail!("object is encrypted, but the repository was opened without its key"),
        }
    }

    fn frame_raw_len(&self, i: usize) -> usize {
        let fs = self.frame_size as u64;
        let start = i as u64 * fs;
        (self.raw_len - start).min(fs) as usize
    }

    /// `base` is the base chunk's whole plaintext (empty for non-delta chunks).
    fn decode_frame(&self, b: &[u8], i: usize, base: &[u8], seal: Option<&Sealer>) -> Result<Vec<u8>> {
        let (off, len) = self.frames[i];
        let start = (self.data_offset as u64).checked_add(off);
        let end = start.and_then(|s| s.checked_add(len as u64)).filter(|&e| e <= b.len() as u64);
        let (Some(start), Some(end)) = (start, end) else {
            bail!("frame {i} extends past end of chunk");
        };
        let raw = self.frame_raw_len(i);
        let opened = self.open_frame(i, &b[start as usize..end as usize], seal)?;
        unapply(&opened, &self.stages, raw, base_slice(base, i * self.frame_size as usize, raw))
    }

    fn decode_all(&self, b: &[u8], base: &[u8], seal: Option<&Sealer>) -> Result<Vec<u8>> {
        // raw_len is an untrusted claim: don't preallocate from it unbounded.
        let mut out = Vec::with_capacity((self.raw_len as usize).min(MAX_UNTRUSTED_PREALLOC));
        for i in 0..self.frames.len() {
            out.extend(self.decode_frame(b, i, base, seal)?);
        }
        Ok(out)
    }

    fn refuse_delta(&self) -> Result<()> {
        match self.delta_base() {
            Some(base) => bail!("delta chunk (base {base}) must be decoded through the object store"),
            None => Ok(()),
        }
    }
}

/// The base chunk named by a pipeline's leading `xor` stage, if any.
pub fn delta_base_of(stages: &[Stage]) -> Option<ObjectId> {
    match stages.first() {
        Some(Stage::Xor(h)) => Some(ObjectId::new(Kind::Chunk, *h)),
        _ => None,
    }
}

/// Decode a whole stored chunk to plaintext. Callers verify the hash.
/// Delta chunks are refused: they need their base ([`decode_delta_chunk`]).
pub fn decode_chunk(b: &[u8]) -> Result<Vec<u8>> {
    decode_chunk_sealed(b, None)
}

/// [`decode_chunk`] for a possibly encrypted object.
pub fn decode_chunk_sealed(b: &[u8], seal: Option<&Sealer>) -> Result<Vec<u8>> {
    let h = parse_header_sealed(b, seal)?;
    h.refuse_delta()?;
    h.decode_all(b, &[], seal)
}

/// Decode a delta chunk given its base chunk's plaintext, which the caller
/// has already verified. Callers verify the result's hash too.
pub fn decode_delta_chunk(b: &[u8], base: &[u8]) -> Result<Vec<u8>> {
    decode_delta_chunk_sealed(b, base, None)
}

/// [`decode_delta_chunk`] for a possibly encrypted object.
pub fn decode_delta_chunk_sealed(b: &[u8], base: &[u8], seal: Option<&Sealer>) -> Result<Vec<u8>> {
    let h = parse_header_sealed(b, seal)?;
    if h.delta_base().is_none() {
        bail!("not a delta chunk");
    }
    h.decode_all(b, base, seal)
}

/// Decode only the frames covering `[start, start+len)`.
///
/// Not verified: `ObjectStore::get_chunk_range_verified` checks ranges against
/// the chunk ID using its Bao outboard (§3.1).
pub fn decode_range(b: &[u8], start: u64, len: u64) -> Result<Vec<u8>> {
    let h = parse_header(b)?;
    h.refuse_delta()?;
    let end = start.checked_add(len).filter(|&e| e <= h.raw_len).ok_or_else(|| anyhow!("range out of bounds"))?;
    if len == 0 {
        return Ok(vec![]);
    }
    let fs = h.frame_size as u64;
    let first = (start / fs) as usize;
    let last = ((end - 1) / fs) as usize;
    let mut buf = Vec::new();
    for i in first..=last {
        buf.extend(h.decode_frame(b, i, &[], None)?);
    }
    let skip = (start - first as u64 * fs) as usize;
    Ok(buf[skip..skip + len as usize].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(n: usize) -> Vec<u8> {
        (0..n).map(|i| b"the quick brown fox "[i % 20]).collect()
    }

    #[test]
    fn byte_group_roundtrip() {
        for n in [1usize, 2, 3, 4] {
            for len in [0usize, 1, 7, 8, 1001] {
                let d: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
                assert_eq!(byte_ungroup(&byte_group(&d, n), n), d, "n={n} len={len}");
            }
        }
    }

    fn noise(seed: &str, n: usize) -> Vec<u8> {
        let mut d = vec![0u8; n];
        blake3::Hasher::new().update(seed.as_bytes()).finalize_xof().fill(&mut d);
        d
    }

    /// `base` with every 97th byte flipped: a stand-in for a fine-tune.
    fn perturbed(base: &[u8]) -> Vec<u8> {
        base.iter().enumerate().map(|(i, b)| if i % 97 == 0 { b ^ 0x01 } else { *b }).collect()
    }

    #[test]
    fn xor_is_its_own_inverse_and_zero_extends() {
        let mut d = b"abcdef".to_vec();
        xor_with(&mut d, b"\x01\x02");
        assert_eq!(d, b"``cdef");
        xor_with(&mut d, b"\x01\x02");
        assert_eq!(d, b"abcdef");
        assert_eq!(base_slice(b"0123", 2, 5), b"23");
        assert_eq!(base_slice(b"0123", 9, 5), b"");
    }

    #[test]
    fn delta_roundtrip_multi_frame() {
        let base = noise("base", 1_000_000);
        let target = perturbed(&base);
        let bid = ObjectId::for_chunk(&base);
        let stages = [Stage::ByteGroup(2), Stage::Zstd(3)];
        let enc = encode_delta_chunk(&target, &bid, &base, &stages, Some(LARGE_FRAME_SIZE)).unwrap();
        let h = parse_header(&enc).unwrap();
        assert_eq!(h.delta_base(), Some(bid));
        assert_eq!(h.stages[1..], stages);
        assert_eq!(h.frames.len(), 4);
        // Random data compresses only because it is close to its base.
        assert!(enc.len() < target.len() / 5, "{}", enc.len());
        assert_eq!(decode_delta_chunk(&enc, &base).unwrap(), target);
        // A wrong base decodes to the wrong bytes; the store's hash check catches it.
        assert_ne!(decode_delta_chunk(&enc, &target).unwrap(), target);
        // Without the base, the pure decoders refuse.
        assert!(decode_chunk(&enc).unwrap_err().to_string().contains("delta"));
        assert!(decode_range(&enc, 0, 10).is_err());
        assert!(decode_delta_chunk(&encode_chunk(&target, &stages, None).unwrap(), &base).is_err());
    }

    #[test]
    fn delta_against_shorter_or_unrelated_base() {
        let base = noise("short", 300_000);
        let mut target = perturbed(&base);
        target.extend(text(400_000));
        let bid = ObjectId::for_chunk(&base);
        let stages = [Stage::ByteGroup(2), Stage::Zstd(3)];
        let enc = encode_delta_chunk(&target, &bid, &base, &stages, Some(LARGE_FRAME_SIZE)).unwrap();
        assert_eq!(decode_delta_chunk(&enc, &base).unwrap(), target);
        // An unrelated base makes the first frame incompressible: the whole
        // pipeline (xor included) is dropped and the chunk is stored raw.
        let other = noise("other", 50_000);
        let enc = encode_delta_chunk(&other, &bid, &base, &stages, None).unwrap();
        assert!(parse_header(&enc).unwrap().stages.is_empty());
        assert_eq!(decode_chunk(&enc).unwrap(), other);
    }

    #[test]
    fn xor_pipeline_encoding_and_validation() {
        let h = [7u8; 32];
        let stages = vec![Stage::Xor(h), Stage::ByteGroup(2), Stage::Zstd(3)];
        let enc = encode_pipeline(&stages);
        assert_eq!(22 + enc.len(), 74, "update HEADER_PEEK_LEN's comment");
        assert_eq!(decode_pipeline(&enc).unwrap(), stages);
        // xor anywhere but first, or with a short hash, is rejected.
        assert!(decode_pipeline(&encode_pipeline(&[Stage::Zstd(3), Stage::Xor(h)])).is_err());
        let short = to_cbor(&Value::Array(vec![Value::Array(vec![
            Value::Text("xor".into()),
            Value::Bytes(vec![1, 2, 3]),
        ])]));
        assert!(decode_pipeline(&short).is_err());
    }

    #[test]
    fn peek_header_reads_pipeline_from_a_prefix() {
        let base = noise("peek", 600_000);
        let bid = ObjectId::for_chunk(&base);
        let stages = [Stage::ByteGroup(2), Stage::Zstd(3)];
        let enc = encode_delta_chunk(&perturbed(&base), &bid, &base, &stages, Some(LARGE_FRAME_SIZE)).unwrap();
        let (raw_len, stages) = peek_header(&enc[..HEADER_PEEK_LEN]).unwrap();
        assert_eq!(raw_len, 600_000);
        assert_eq!(delta_base_of(&stages), Some(bid));
        assert!(peek_header(&enc[..40]).is_err());
    }

    #[test]
    fn single_frame_roundtrip_compresses() {
        let d = text(100_000);
        let enc = encode_chunk(&d, &[Stage::Zstd(3)], None).unwrap();
        assert!(enc.len() < d.len() / 10);
        assert_eq!(decode_chunk(&enc).unwrap(), d);
    }

    #[test]
    fn incompressible_is_stored_raw() {
        let mut d = vec![0u8; 50_000];
        blake3::Hasher::new().update(b"seed").finalize_xof().fill(&mut d);
        let enc = encode_chunk(&d, &[Stage::Zstd(3)], None).unwrap();
        let h = parse_header(&enc).unwrap();
        assert!(h.stages.is_empty());
        assert_eq!(decode_chunk(&enc).unwrap(), d);
    }

    #[test]
    fn multi_frame_range_reads() {
        let d = text(1_000_000);
        let enc = encode_chunk(&d, &[Stage::ByteGroup(2), Stage::Zstd(3)], Some(LARGE_FRAME_SIZE)).unwrap();
        let h = parse_header(&enc).unwrap();
        assert_eq!(h.frames.len(), 4);
        assert_eq!(decode_chunk(&enc).unwrap(), d);
        for (s, l) in [(0u64, 10u64), (262_140, 10), (999_990, 10), (300_000, 500_000), (5, 0)] {
            assert_eq!(decode_range(&enc, s, l).unwrap(), &d[s as usize..(s + l) as usize]);
        }
        assert!(decode_range(&enc, 999_999, 2).is_err());
    }

    #[test]
    fn empty_chunk() {
        let enc = encode_chunk(&[], &[Stage::Zstd(3)], None).unwrap();
        assert_eq!(decode_chunk(&enc).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn truncated_chunk_is_an_error() {
        let d = text(10_000);
        let enc = encode_chunk(&d, &[Stage::Zstd(3)], None).unwrap();
        assert!(decode_chunk(&enc[..enc.len() - 1]).is_err());
        assert!(parse_header(&enc[..10]).is_err());
    }
}
