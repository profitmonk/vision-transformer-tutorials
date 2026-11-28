//! Pinned embedding models: downloaded on first use into a cache directory
//! outside the repository, verified by SHA-256 before every load.
//!
//! The cache directory is, in order: `$LEDGER_MODEL_DIR`, then
//! `$XDG_CACHE_HOME/ledger/models`, then `~/Library/Caches/ledger/models`
//! (macOS) or `~/.cache/ledger/models`. Files are fetched with the system
//! `curl` (present on macOS and nearly every Linux), so the engine binary
//! carries no TLS stack; to run offline, place the files in
//! `<cache>/<name>/` yourself. Any file whose hash differs from the pin is
//! rejected, whether downloaded or placed by hand.

use super::StaticEmbedder;
use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

pub struct PinnedFile {
    pub name: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

pub struct ModelSpec {
    /// Short name used on the command line and as the cache subdirectory.
    pub name: &'static str,
    pub hf_repo: &'static str,
    pub revision: &'static str,
    pub license: &'static str,
    pub files: &'static [PinnedFile],
}

/// Model2Vec "potion" static embedding models (MIT, distilled from
/// BAAI/bge-base-en-v1.5). The retrieval-tuned 32M model is the default.
pub const MODELS: &[ModelSpec] = &[
    ModelSpec {
        name: "potion-retrieval-32M",
        hf_repo: "minishlab/potion-retrieval-32M",
        revision: "6fc8051fab2a1e0ee76689cf08c853792ac285e7",
        license: "MIT",
        files: &[
            PinnedFile { name: "model.safetensors", sha256: "07609e5bd33aad37900b3fd62f4ec96f6daec88ca4d46b9d8b928bfababf6ea0", size: 129_210_456 },
            PinnedFile { name: "vocab.txt", sha256: "4b3452e69455f96c6cfc1cdb212d3b7b1a3e9d2505ab6f61a50022f61467a6a3", size: 492_156 },
        ],
    },
    ModelSpec {
        name: "potion-base-8M",
        hf_repo: "minishlab/potion-base-8M",
        revision: "bf8b056651a2c21b8d2565580b8569da283cab23",
        license: "MIT",
        files: &[
            PinnedFile { name: "model.safetensors", sha256: "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2", size: 30_236_760 },
            PinnedFile { name: "vocab.txt", sha256: "1394523a67ddd404a825428018c0582a6998bcfa044ecbcbf1f4d71adb94c61c", size: 219_690 },
        ],
    },
];

pub const DEFAULT_MODEL: &str = "potion-retrieval-32M";

pub fn spec(name: &str) -> Result<&'static ModelSpec> {
    MODELS.iter().find(|m| m.name == name).with_context(|| {
        format!("unknown embedding model {name:?} (known: {})", MODELS.iter().map(|m| m.name).collect::<Vec<_>>().join(", "))
    })
}

pub fn default_cache_dir() -> Result<PathBuf> {
    if let Some(d) = std::env::var_os("LEDGER_MODEL_DIR").filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(d));
    }
    if let Some(d) = std::env::var_os("XDG_CACHE_HOME").filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(d).join("ledger/models"));
    }
    let home = std::env::var_os("HOME").context("no HOME; set LEDGER_MODEL_DIR")?;
    let home = PathBuf::from(home);
    Ok(if cfg!(target_os = "macos") { home.join("Library/Caches/ledger/models") } else { home.join(".cache/ledger/models") })
}

fn sha256_file(p: &Path) -> Result<String> {
    let mut f = std::fs::File::open(p)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn stamp(p: &Path) -> Option<String> {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata(p).ok()?;
    Some(format!("{} {} {} {}", m.len(), m.mtime(), m.mtime_nsec(), m.ino()))
}

/// Does `p` hash to the pin? Hashing 130 MB on every query would dominate
/// query latency, so a successful check is remembered in a sidecar file
/// keyed by the file's size, mtime and inode; any change re-hashes.
fn verified(p: &Path, f: &PinnedFile) -> bool {
    let marker = p.with_file_name(format!(".{}.verified", f.name));
    let Some(st) = stamp(p) else { return false };
    let expect = format!("{} {st}", f.sha256);
    if std::fs::read_to_string(&marker).is_ok_and(|m| m == expect) {
        return true;
    }
    if sha256_file(p).is_ok_and(|h| h == f.sha256) {
        let _ = std::fs::write(&marker, expect);
        return true;
    }
    false
}

/// Is every pinned file present with the right hash?
pub fn is_cached(spec: &ModelSpec, cache: &Path) -> bool {
    let dir = cache.join(spec.name);
    spec.files.iter().all(|f| verified(&dir.join(f.name), f))
}

/// Make sure the model is in `cache` (downloading if `allow_download`), then
/// load it. Refuses a cache directory inside `repo_root`, so model files are
/// never snapshotted along with the user's data.
pub fn load(name: &str, cache: &Path, repo_root: Option<&Path>, allow_download: bool, lazy: bool) -> Result<StaticEmbedder> {
    let spec = spec(name)?;
    if let Some(root) = repo_root {
        let c = cache.canonicalize().unwrap_or_else(|_| cache.to_path_buf());
        if c.starts_with(root) {
            bail!("model cache {} is inside the repository; choose a directory outside it (LEDGER_MODEL_DIR)", cache.display());
        }
    }
    let dir = cache.join(spec.name);
    for f in spec.files {
        let p = dir.join(f.name);
        if verified(&p, f) {
            continue;
        }
        if !allow_download {
            bail!("embedding model {} is not in {} (run `ledger index` once with network access)", spec.name, dir.display());
        }
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let url = format!("https://huggingface.co/{}/resolve/{}/{}", spec.hf_repo, spec.revision, f.name);
        let tmp = dir.join(format!("{}.part", f.name));
        eprintln!("ledger: downloading {} ({:.1} MB) from {url}", f.name, f.size as f64 / 1e6);
        let st = Command::new("curl")
            .args(["-fsSL", "--retry", "3", "-o"])
            .arg(&tmp)
            .arg(&url)
            .status()
            .context("running curl (needed to download the embedding model)")?;
        if !st.success() {
            let _ = std::fs::remove_file(&tmp);
            bail!("downloading {url} failed ({st})");
        }
        let got = sha256_file(&tmp)?;
        if got != f.sha256 {
            let _ = std::fs::remove_file(&tmp);
            bail!("{url}: sha256 {got} does not match the pinned {}", f.sha256);
        }
        std::fs::rename(&tmp, &p)?;
    }
    StaticEmbedder::load(format!("{}@{}", spec.name, &spec.revision[..7]), &dir, lazy)
}
