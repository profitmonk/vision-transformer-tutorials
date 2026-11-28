//! Embedders: text → unit-length vector. Pluggable behind [`Embedder`].
//!
//! * [`StaticEmbedder`]: a Model2Vec static embedding model ("potion"
//!   family). Embedding a passage is a WordPiece tokenization followed by a
//!   mean of rows of one matrix: no neural network runs at inference, so it
//!   is CPU-only, needs no Python or ONNX runtime, and embeds thousands of
//!   passages per second per core.
//! * [`HashEmbedder`]: deterministic feature hashing of words. No model file,
//!   no notion of meaning; used by tests so the vector code path is always
//!   exercised.
//!
//! Other models (e.g. a small transformer via ONNX or candle) can implement
//! [`Embedder`]; the index records the embedder id and re-embeds when it
//! changes.

pub mod model;
pub mod wordpiece;

use anyhow::{bail, Context, Result};
use std::path::Path;
use wordpiece::WordPiece;

pub trait Embedder: Send + Sync {
    /// Stable identifier, stored in the index. Changing it re-embeds.
    fn id(&self) -> String;
    fn dim(&self) -> usize;
    /// Unit-length embedding, or all zeros if the text has no known tokens.
    fn embed(&self, text: &str) -> Vec<f32>;
}

pub fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

// ---------- Model2Vec static embeddings ----------

pub struct StaticEmbedder {
    id: String,
    dim: usize,
    rows: Rows,
    tokenizer: WordPiece,
    /// Tokens considered per text (Model2Vec's default `max_length`).
    max_tokens: usize,
}

/// The embedding matrix: in memory (indexing does millions of lookups), or
/// read row by row from the file (a query needs a dozen rows, so it
/// shouldn't pay for loading 130 MB).
enum Rows {
    Memory(Vec<f32>),
    File { file: std::fs::File, offset: u64, f16: bool },
}

struct TensorInfo {
    rows: usize,
    cols: usize,
    start: usize,
    end: usize,
    f16: bool,
}

fn tensor_info(hdr: &[u8], name: &str) -> Result<TensorInfo> {
    let v: serde_json::Value = serde_json::from_slice(hdr).context("safetensors header")?;
    let t = v.get(name).with_context(|| format!("tensor {name:?} not in model"))?;
    let dtype = t["dtype"].as_str().unwrap_or("");
    let nums = |k: &str| -> Vec<usize> {
        t[k].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).unwrap_or_default()
    };
    let (shape, off) = (nums("shape"), nums("data_offsets"));
    if shape.len() != 2 || off.len() != 2 || off[1] < off[0] {
        bail!("tensor {name:?} is not a 2-D matrix");
    }
    let width = match dtype {
        "F32" => 4,
        "F16" => 2,
        _ => bail!("unsupported tensor dtype {dtype}"),
    };
    if off[1] - off[0] != shape[0] * shape[1] * width {
        bail!("tensor {name:?} size does not match its shape");
    }
    Ok(TensorInfo { rows: shape[0], cols: shape[1], start: off[0], end: off[1], f16: width == 2 })
}

impl StaticEmbedder {
    /// Load from a directory holding `model.safetensors` and `vocab.txt`.
    /// `lazy`: read matrix rows from the file on demand instead of loading it.
    pub fn load(id: impl Into<String>, dir: &Path, lazy: bool) -> Result<Self> {
        use std::io::Read;
        let vocab = std::fs::read_to_string(dir.join("vocab.txt")).context("reading vocab.txt")?;
        let tokenizer = WordPiece::from_vocab_txt(&vocab);
        let path = dir.join("model.safetensors");
        let mut f = std::fs::File::open(&path).context("opening model.safetensors")?;
        let mut len = [0u8; 8];
        f.read_exact(&mut len)?;
        let n = u64::from_le_bytes(len);
        if n > 1 << 24 {
            bail!("safetensors header too large");
        }
        let mut hdr = vec![0u8; n as usize];
        f.read_exact(&mut hdr)?;
        let t = tensor_info(&hdr, "embeddings")?;
        if 8 + n + t.end as u64 > f.metadata()?.len() {
            bail!("model.safetensors is truncated");
        }
        if t.rows != tokenizer.vocab_len() {
            bail!("model has {} rows but the vocabulary has {} tokens", t.rows, tokenizer.vocab_len());
        }
        let offset = 8 + n + t.start as u64;
        let rows = if lazy {
            Rows::File { file: f, offset, f16: t.f16 }
        } else {
            let mut data = vec![0u8; t.end - t.start];
            std::os::unix::fs::FileExt::read_exact_at(&f, &mut data, offset)?;
            Rows::Memory(if t.f16 {
                data.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
            } else {
                data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
            })
        };
        Ok(Self { id: id.into(), dim: t.cols, rows, tokenizer, max_tokens: 512 })
    }

    /// Token ids `embed` pools over (for tests against reference tokenizers).
    pub fn token_ids(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        self.tokenizer.encode(text, &mut ids);
        ids
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as u32;
    let bits = match e {
        0 if m == 0 => s,
        0 => {
            // subnormal
            let mut e = -14;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            s | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
        31 => s | 0x7f80_0000 | (m << 13),
        _ => s | (((e - 15 + 127) as u32) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

impl Embedder for StaticEmbedder {
    fn id(&self) -> String {
        self.id.clone()
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn embed(&self, text: &str) -> Vec<f32> {
        let mut ids = self.token_ids(text);
        ids.truncate(self.max_tokens);
        let mut v = vec![0f32; self.dim];
        match &self.rows {
            Rows::Memory(m) => {
                for &id in &ids {
                    let row = &m[id as usize * self.dim..(id as usize + 1) * self.dim];
                    v.iter_mut().zip(row).for_each(|(a, b)| *a += b);
                }
            }
            Rows::File { file, offset, f16 } => {
                use std::os::unix::fs::FileExt;
                let w = if *f16 { 2 } else { 4 };
                let mut buf = vec![0u8; self.dim * w];
                for &id in &ids {
                    if file.read_exact_at(&mut buf, offset + (id as usize * self.dim * w) as u64).is_err() {
                        continue;
                    }
                    for (a, c) in v.iter_mut().zip(buf.chunks_exact(w)) {
                        *a += if *f16 {
                            f16_to_f32(u16::from_le_bytes([c[0], c[1]]))
                        } else {
                            f32::from_le_bytes(c.try_into().unwrap())
                        };
                    }
                }
            }
        }
        normalize(&mut v);
        v
    }
}

// ---------- Hashing embedder (tests) ----------

pub struct HashEmbedder {
    pub dim: usize,
}

impl Embedder for HashEmbedder {
    fn id(&self) -> String {
        format!("hash-{}", self.dim)
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn embed(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0f32; self.dim];
        for w in text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
            let h = fnv(&w.to_lowercase());
            let sign = if h >> 63 == 0 { 1.0 } else { -1.0 };
            v[(h % self.dim as u64) as usize] += sign;
        }
        normalize(&mut v);
        v
    }
}

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x0001) - 5.96e-8).abs() < 1e-9);
    }

    #[test]
    fn hash_embedder_is_unit_and_deterministic() {
        let e = HashEmbedder { dim: 64 };
        let a = e.embed("hello world");
        assert_eq!(a, e.embed("Hello  WORLD"));
        assert!((a.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(e.embed("").iter().all(|x| *x == 0.0));
    }

    #[test]
    fn static_embedder_from_tiny_safetensors() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("vocab.txt"), "[UNK]\nhello\nworld\n").unwrap();
        let hdr = br#"{"embeddings":{"dtype":"F32","shape":[3,2],"data_offsets":[0,24]}}"#;
        let mut b = (hdr.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(hdr);
        for x in [0f32, 0., 1., 0., 0., 1.] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(dir.path().join("model.safetensors"), &b).unwrap();
        for lazy in [false, true] {
            let e = StaticEmbedder::load("t", dir.path(), lazy).unwrap();
            let v = e.embed("hello world zzz");
            assert!((v[0] - 0.70710677).abs() < 1e-6 && (v[1] - 0.70710677).abs() < 1e-6);
        }
    }
}
