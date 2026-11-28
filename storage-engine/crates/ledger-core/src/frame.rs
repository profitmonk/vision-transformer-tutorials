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
//! flags        1  bit0 encrypted (reserved, must be 0 in v1), bit1 has_outboard
//! reserved     2  = 0
//! frame_size   4  plaintext bytes per frame (last frame may be shorter)
//! raw_len      8  total plaintext length
//! pipe_len     2  length of the pipeline encoding
//! pipeline     …  CBOR array of stages, e.g. [["bg",2],["zstd",3]]
//! frame_count  4
//! table        frame_count × (offset u64, len u32), offsets relative to data start
//! data         frames
//! ```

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
        .map(|s| {
            let f = s.as_array().ok_or_else(|| anyhow!("stage must be an array"))?;
            let name = f.first().and_then(|v| v.as_text()).ok_or_else(|| anyhow!("stage name"))?;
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

fn apply(data: &[u8], stages: &[Stage]) -> Result<Vec<u8>> {
    let mut cur = data.to_vec();
    for s in stages {
        cur = match s {
            Stage::ByteGroup(n) => byte_group(&cur, *n as usize),
            Stage::Zstd(l) => zstd::bulk::compress(&cur, *l)?,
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

fn unapply(data: &[u8], stages: &[Stage], raw_len: usize) -> Result<Vec<u8>> {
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
    let fs = match frame_size {
        Some(fs) if (fs as usize) < plain.len() => fs as usize,
        _ => plain.len().max(1),
    };
    let slices: Vec<&[u8]> = if plain.is_empty() { vec![] } else { plain.chunks(fs).collect() };

    let mut stages = stages.to_vec();
    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(slices.len());
    if !stages.is_empty() {
        if let Some(first) = slices.first() {
            let trial = apply(first, &stages)?;
            if trial.len() * 100 > first.len() * (100 - MIN_SAVING_PERCENT) {
                stages.clear();
            } else {
                encoded.push(trial);
            }
        }
    }
    for s in slices.iter().skip(encoded.len()) {
        encoded.push(apply(s, &stages)?);
    }

    let pipe = encode_pipeline(&stages);
    let data_len: usize = encoded.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(32 + pipe.len() + encoded.len() * 12 + data_len);
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(0); // flags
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
}

fn take<'a>(b: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
    let end = pos.checked_add(n).filter(|&e| e <= b.len()).ok_or_else(|| anyhow!("truncated chunk"))?;
    let s = &b[*pos..end];
    *pos = end;
    Ok(s)
}

pub fn parse_header(b: &[u8]) -> Result<ChunkHeader> {
    let mut p = 0;
    if take(b, &mut p, 4)? != MAGIC {
        bail!("bad chunk magic");
    }
    let version = take(b, &mut p, 1)?[0];
    if version != VERSION {
        bail!("chunk version {version} not supported");
    }
    let flags = take(b, &mut p, 1)?[0];
    if flags & 1 != 0 {
        bail!("encrypted chunks are not supported in this build");
    }
    take(b, &mut p, 2)?;
    let frame_size = u32::from_le_bytes(take(b, &mut p, 4)?.try_into()?);
    let raw_len = u64::from_le_bytes(take(b, &mut p, 8)?.try_into()?);
    let pipe_len = u16::from_le_bytes(take(b, &mut p, 2)?.try_into()?) as usize;
    let stages = decode_pipeline(take(b, &mut p, pipe_len)?)?;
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
    Ok(ChunkHeader { frame_size, raw_len, stages, frames, data_offset: p })
}

impl ChunkHeader {
    fn frame_raw_len(&self, i: usize) -> usize {
        let fs = self.frame_size as u64;
        let start = i as u64 * fs;
        (self.raw_len - start).min(fs) as usize
    }

    fn decode_frame(&self, b: &[u8], i: usize) -> Result<Vec<u8>> {
        let (off, len) = self.frames[i];
        let start = (self.data_offset as u64).checked_add(off);
        let end = start.and_then(|s| s.checked_add(len as u64)).filter(|&e| e <= b.len() as u64);
        let (Some(start), Some(end)) = (start, end) else {
            bail!("frame {i} extends past end of chunk");
        };
        unapply(&b[start as usize..end as usize], &self.stages, self.frame_raw_len(i))
    }
}

/// Decode a whole stored chunk to plaintext. Callers verify the hash.
pub fn decode_chunk(b: &[u8]) -> Result<Vec<u8>> {
    let h = parse_header(b)?;
    let mut out = Vec::with_capacity((h.raw_len as usize).min(MAX_UNTRUSTED_PREALLOC));
    for i in 0..h.frames.len() {
        out.extend(h.decode_frame(b, i)?);
    }
    Ok(out)
}

/// Decode only the frames covering `[start, start+len)`.
///
/// v1 does not yet verify partial reads; Bao outboards (§3.1) add that.
pub fn decode_range(b: &[u8], start: u64, len: u64) -> Result<Vec<u8>> {
    let h = parse_header(b)?;
    let end = start.checked_add(len).filter(|&e| e <= h.raw_len).ok_or_else(|| anyhow!("range out of bounds"))?;
    if len == 0 {
        return Ok(vec![]);
    }
    let fs = h.frame_size as u64;
    let first = (start / fs) as usize;
    let last = ((end - 1) / fs) as usize;
    let mut buf = Vec::new();
    for i in first..=last {
        buf.extend(h.decode_frame(b, i)?);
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
