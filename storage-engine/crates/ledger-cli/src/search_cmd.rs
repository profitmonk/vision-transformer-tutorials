//! `ledger index` and `ledger search` (ledger-index crate).
//!
//! Both open the repository without its lock (`Repo::open_unlocked`), so a
//! long index run never delays a snapshot (SRCH-2); they only read objects.

use anyhow::{bail, Context, Result};
use clap::Args;
use ledger_core::repo::Repo;
use ledger_index::db::IndexDb;
use ledger_index::embed::{model, Embedder};
use ledger_index::search::{search, Mode, SearchOptions};
use ledger_index::{index, index_path, prune, stats, IndexOptions};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Args)]
pub struct IndexArgs {
    /// Index only this snapshot (default: every retained snapshot).
    #[arg(long)]
    commit: Option<String>,
    /// Remove entries for content no longer in any retained snapshot, then stop.
    #[arg(long)]
    prune: bool,
    /// Delete the index and build it from scratch.
    #[arg(long)]
    rebuild: bool,
    /// Keyword index only: no embedding model.
    #[arg(long)]
    keyword_only: bool,
    /// Embedding model (default: the one the index uses, else potion-retrieval-32M).
    #[arg(long)]
    model: Option<String>,
    /// Where embedding models are cached (default: $LEDGER_MODEL_DIR or the user cache dir).
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Never download a model.
    #[arg(long)]
    no_download: bool,
    /// Skip files larger than this many bytes.
    #[arg(long, default_value_t = 4 << 20)]
    max_file_size: u64,
    /// Stop after this many seconds; the next run continues.
    #[arg(long)]
    time_limit: Option<u64>,
    /// Also store int8 vectors for exact re-ranking (about 8x larger vector store).
    #[arg(long)]
    int8_vectors: bool,
    /// Show what the index holds and exit.
    #[arg(long)]
    stats: bool,
    #[arg(long, short)]
    quiet: bool,
}

#[derive(Args)]
pub struct SearchArgs {
    query: String,
    /// Search the folder as it was in this snapshot (default: HEAD).
    #[arg(long)]
    as_of: Option<String>,
    /// Only paths under this prefix, or matching this glob (repo-relative).
    #[arg(long)]
    path: Option<String>,
    /// Only these file extensions (repeatable, or comma-separated).
    #[arg(long = "type", value_delimiter = ',')]
    types: Vec<String>,
    /// Only files the session added or changed (as of its end, unless --as-of).
    #[arg(long)]
    session: Option<u64>,
    #[arg(long, conflicts_with = "semantic_only")]
    keyword_only: bool,
    #[arg(long)]
    semantic_only: bool,
    #[arg(short = 'n', default_value_t = 10)]
    limit: usize,
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Print timings to stderr.
    #[arg(long)]
    timing: bool,
}

fn human(n: u64) -> String {
    let mut v = n as f64;
    let units = ["B", "KB", "MB", "GB", "TB"];
    let mut u = 0;
    while v >= 1024.0 && u + 1 < units.len() {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 { format!("{n} B") } else { format!("{v:.1} {}", units[u]) }
}

fn remove_index(repo: &Repo) -> Result<()> {
    let p = index_path(repo);
    for suffix in ["", "-wal", "-shm"] {
        let f = PathBuf::from(format!("{}{suffix}", p.display()));
        match std::fs::remove_file(&f) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e).context(format!("removing {}", f.display())),
            _ => {}
        }
    }
    Ok(())
}

fn model_name_of(id: &str) -> &str {
    id.split('@').next().unwrap_or(id)
}

pub fn index_cmd(dir: &Path, a: IndexArgs) -> Result<()> {
    let repo = Repo::open_unlocked(dir)?;
    ledger_index::check_not_encrypted(&repo)?;
    if a.rebuild {
        remove_index(&repo)?;
    }
    let mut db = IndexDb::open(&index_path(&repo))?;
    if a.stats {
        let s = stats(&db)?;
        println!(
            "Index: {} contents ({} text), {} passages, {} vectors, {} on disk, model {}",
            s.docs, s.text_docs, s.passages, s.vectors, human(s.file_bytes), s.embedder.as_deref().unwrap_or("none")
        );
        return Ok(());
    }
    if a.prune {
        let r = prune(&repo, &mut db)?;
        println!("Index pruned: removed {} contents no longer in any retained snapshot; {} kept.", r.docs_removed, r.docs_kept);
        return Ok(());
    }
    let emb: Option<Box<dyn Embedder>> = if a.keyword_only {
        None
    } else {
        let name = a.model.clone().or(db.get("embedder")?.map(|s| model_name_of(&s).to_string()));
        let name = name.unwrap_or_else(|| model::DEFAULT_MODEL.to_string());
        let cache = match &a.model_dir {
            Some(d) => d.clone(),
            None => model::default_cache_dir()?,
        };
        let t = Instant::now();
        match model::load(&name, &cache, Some(repo.root()), !a.no_download, false) {
            Ok(m) => {
                if !a.quiet {
                    eprintln!("ledger: embedding model {} ({} dims) loaded in {:.2?}", m.id(), m.dim(), t.elapsed());
                }
                Some(Box::new(m))
            }
            Err(e) => {
                eprintln!("ledger: semantic search unavailable ({e:#}); building the keyword index only");
                None
            }
        }
    };
    let commit = a.commit.as_deref().map(|c| repo.resolve(c)).transpose()?;
    let opts = IndexOptions {
        commit,
        max_file_bytes: a.max_file_size,
        time_limit: a.time_limit.map(Duration::from_secs),
        int8_vectors: a.int8_vectors,
        ..Default::default()
    };
    let r = index(&repo, &mut db, emb.as_deref(), &opts)?;
    if !a.quiet {
        let mut skipped: Vec<String> = r.skipped.iter().map(|(k, v)| format!("{v} {k}")).collect();
        skipped.sort();
        println!(
            "Indexed {} new text file(s) into {} passages ({} of text, {} read from the store) in {:.2?}; {} already indexed of {} unique contents.",
            r.indexed_text,
            r.passages,
            human(r.text_bytes),
            human(r.bytes_read),
            r.elapsed,
            r.already_indexed,
            r.contents
        );
        if !skipped.is_empty() {
            println!("  not text: {}", skipped.join(", "));
        }
        if r.incomplete {
            println!("  stopped at the time limit; run `ledger index` again to continue.");
        }
    }
    for (p, e) in r.errors.iter().take(10) {
        eprintln!("  could not index {}: {e}", p.display());
    }
    if r.errors.len() > 10 {
        eprintln!("  … and {} more errors (they are retried on the next run)", r.errors.len() - 10);
    }
    Ok(())
}

pub fn search_cmd(dir: &Path, a: SearchArgs) -> Result<()> {
    let t0 = Instant::now();
    let repo = Repo::open_unlocked(dir)?;
    ledger_index::check_not_encrypted(&repo)?;
    let p = index_path(&repo);
    if !p.exists() {
        bail!("no search index yet; run `ledger index` first");
    }
    let db = IndexDb::open(&p)?;
    let mode = if a.keyword_only {
        Mode::Keyword
    } else if a.semantic_only {
        Mode::Semantic
    } else {
        Mode::Hybrid
    };
    let mut emb: Option<Box<dyn Embedder>> = None;
    let t_model = Instant::now();
    if mode != Mode::Keyword {
        match db.get("embedder")? {
            None => {
                if mode == Mode::Semantic {
                    bail!("the index has no embeddings; run `ledger index` without --keyword-only");
                }
            }
            Some(id) => {
                let cache = match &a.model_dir {
                    Some(d) => d.clone(),
                    None => model::default_cache_dir()?,
                };
                match model::load(model_name_of(&id), &cache, None, false, true) {
                    Ok(m) if m.id() == id => emb = Some(Box::new(m)),
                    Ok(m) => eprintln!("ledger: index was built with {id}, but {} is installed; keyword results only", m.id()),
                    Err(e) => {
                        if mode == Mode::Semantic {
                            return Err(e);
                        }
                        eprintln!("ledger: semantic search unavailable ({e:#}); keyword results only");
                    }
                }
            }
        }
    }
    let t_model = t_model.elapsed();
    let commit = a.as_of.as_deref().map(|c| repo.resolve(c)).transpose()?;
    let path = a.path.map(|p| {
        let pb = PathBuf::from(&p);
        match pb.strip_prefix(repo.root()) {
            Ok(rel) if pb.is_absolute() => rel.to_string_lossy().into_owned(),
            _ => p,
        }
    });
    let o = SearchOptions { commit, path, types: a.types, session: a.session, mode, limit: a.limit };
    let r = search(&repo, &db, emb.as_deref(), &a.query, &o)?;
    if r.hits.is_empty() {
        println!("No matches.");
    }
    for h in &r.hits {
        let also = if h.other_paths.is_empty() { String::new() } else { format!("  (+{} identical)", h.other_paths.len()) };
        println!("{}:{}  [{:.3}]{also}\n    {}", h.path.display(), h.line, h.score, h.snippet);
    }
    if r.unindexed_in_scope > 0 {
        eprintln!("ledger: {} file(s) in this snapshot are not indexed yet; run `ledger index`", r.unindexed_in_scope);
    }
    if a.timing {
        eprintln!(
            "timing: model {:.1?}, scope {:.1?} ({} files), keyword {:.1?}, semantic {:.1?}, snippets {:.1?}, total {:.1?}",
            t_model, r.scope_time, r.files_in_scope, r.keyword_time, r.semantic_time, r.snippet_time, t0.elapsed()
        );
    }
    Ok(())
}

/// After `ledger gc`: drop index entries for content gc made unreachable
/// (SRCH-3). The index is derived data, so a failure here is only a warning.
pub fn after_gc(repo: &Repo) {
    let p = index_path(repo);
    if !p.exists() {
        return;
    }
    let res = IndexDb::open(&p).and_then(|mut db| prune(repo, &mut db));
    match res {
        Ok(r) if r.docs_removed > 0 => println!("Search index: removed {} entries for pruned content.", r.docs_removed),
        Ok(_) => {}
        Err(e) => eprintln!("ledger: warning: pruning the search index failed ({e:#}); run `ledger index --prune`"),
    }
}

/// `--index` on snapshot/run: start `ledger index` as a separate background
/// process once the snapshot is committed. Its outcome never affects the
/// snapshot or this command's exit status (SRCH-2); output goes to
/// `index.log` in the store directory.
pub fn spawn_background_index(repo: &Repo) {
    let log_path = repo.ledger_dir().join("index.log");
    let res = (|| -> Result<()> {
        let exe = std::env::current_exe()?;
        let log = std::fs::File::create(&log_path)?;
        Command::new(exe)
            .arg("-C")
            .arg(repo.root())
            .args(["index", "--quiet"])
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .spawn()?;
        Ok(())
    })();
    match res {
        Ok(()) => eprintln!("ledger: indexing in the background (log: {})", log_path.display()),
        Err(e) => eprintln!("ledger: could not start background indexing: {e:#}"),
    }
}
