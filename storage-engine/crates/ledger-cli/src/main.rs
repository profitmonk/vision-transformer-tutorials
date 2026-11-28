use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use ledger_core::diff::{diff_trees, summarize, Summary};
use ledger_core::objects::{Author, EntryKind};
use ledger_core::repo::{Repo, SnapshotOptions};
use ledger_core::restore::{restore, RestoreOptions};
use ledger_core::{session, verify};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Parser)]
#[command(name = "ledger", version, about = "Snapshot folders, review what changed, undo anything.")]
struct Cli {
    /// Run as if started in this directory.
    #[arg(short = 'C', global = true, default_value = ".")]
    dir: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start protecting a folder.
    Init { path: Option<PathBuf> },
    /// Take a snapshot now.
    Snapshot {
        #[arg(short, long, default_value = "manual snapshot")]
        message: String,
        #[arg(long)]
        allow_empty: bool,
    },
    /// Show changes since the last snapshot.
    Status {
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// List snapshots, newest first.
    Log {
        #[arg(short = 'n', default_value_t = 20)]
        limit: usize,
    },
    /// Show one snapshot and what it changed.
    Show {
        commit: String,
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Compare two snapshots (or a snapshot with the current folder).
    Diff {
        from: Option<String>,
        to: Option<String>,
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Restore the folder, or selected paths, to a snapshot.
    Restore { commit: String, paths: Vec<PathBuf> },
    /// Print a file as it was in a snapshot.
    Cat { commit: String, path: PathBuf },
    /// Run a command (e.g. an AI agent) as a reviewable, undoable session.
    Run {
        #[arg(long)]
        name: Option<String>,
        #[arg(trailing_var_arg = true, required = true)]
        command: Vec<String>,
    },
    /// List agent sessions.
    Sessions,
    /// Review what a session changed.
    Review {
        id: u64,
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Keep a session's changes.
    Accept { id: u64 },
    /// Undo a session (all of it, or selected paths).
    Undo {
        id: u64,
        paths: Vec<PathBuf>,
        /// Undo even if the paths changed after the session ended.
        #[arg(long)]
        force: bool,
    },
    /// Verify every stored object and the event log.
    Verify,
    /// Storage usage, dedup and compression.
    Stats,
    /// Show the tamper-evident event log.
    Events {
        #[arg(short = 'n', default_value_t = 20)]
        limit: usize,
    },
}

fn human(n: u64) -> String {
    let units = ["B", "KB", "MB", "GB", "TB", "PB"];
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1024.0 && u + 1 < units.len() {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", units[u])
    }
}

fn print_summary(s: &Summary, limit: usize) {
    if s.lines.is_empty() && s.mtime_only == 0 {
        println!("No changes.");
        return;
    }
    let mut parts = vec![];
    for (n, w) in [(s.added, "added"), (s.modified, "modified"), (s.deleted, "deleted"), (s.renamed, "renamed")] {
        if n > 0 {
            parts.push(format!("{n} {w}"));
        }
    }
    if s.other > 0 {
        parts.push(format!("{} other", s.other));
    }
    if s.mtime_only > 0 {
        parts.push(format!("{} touched (content unchanged)", s.mtime_only));
    }
    println!(
        "{} files changed: {}   (+{} / −{})",
        s.added + s.modified + s.deleted + s.renamed,
        parts.join(", "),
        human(s.bytes_added),
        human(s.bytes_removed)
    );
    for f in &s.flags {
        println!("  ⚠  {f}");
    }
    for l in s.lines.iter().take(limit) {
        if l.detail.is_empty() {
            println!("  {}  {}", l.code, l.path);
        } else {
            println!("  {}  {}   ({})", l.code, l.path, l.detail);
        }
    }
    if s.lines.len() > limit {
        println!("  … {} more (use --limit)", s.lines.len() - limit);
    }
}

fn print_skipped(skipped: &[(PathBuf, String)]) {
    if skipped.is_empty() {
        return;
    }
    eprintln!("  {} path(s) could not be read and were left as previously recorded:", skipped.len());
    for (p, why) in skipped.iter().take(10) {
        eprintln!("    {}: {why}", p.display());
    }
}

fn user_name() -> String {
    std::env::var("USER").unwrap_or_else(|_| "user".into())
}

fn count_files(repo: &Repo, tree: &ledger_core::ObjectId) -> Result<u64> {
    let mut n = 0;
    for e in repo.read_tree(tree)?.entries {
        match e.kind {
            EntryKind::File => n += 1,
            EntryKind::Dir => n += count_files(repo, &e.object_id().unwrap())?,
            EntryKind::Symlink => {}
        }
    }
    Ok(n)
}

fn run(cli: Cli) -> Result<ExitCode> {
    let dir = cli.dir;
    if let Cmd::Init { path } = &cli.cmd {
        let p = path.clone().unwrap_or_else(|| dir.clone());
        let mut repo = Repo::init(&p)?;
        let snap = repo.snapshot(&SnapshotOptions::new("initial snapshot", Author::human(user_name())))?;
        println!(
            "Protecting {} ({} files, {}). Initial snapshot {}.",
            repo.root().display(),
            snap.stats.files,
            human(snap.stats.bytes_total),
            snap.commit.map(|c| c.short()).unwrap_or_default()
        );
        print_skipped(&snap.skipped);
        return Ok(ExitCode::SUCCESS);
    }
    let mut repo = Repo::open(&dir)?;
    match cli.cmd {
        Cmd::Init { .. } => unreachable!(),
        Cmd::Snapshot { message, allow_empty } => {
            let mut o = SnapshotOptions::new(message, Author::human(user_name()));
            o.allow_empty = allow_empty;
            let s = repo.snapshot(&o)?;
            let st = &s.stats;
            match s.commit {
                Some(c) => println!("Snapshot {}", c.short()),
                None => println!("No changes since the last snapshot."),
            }
            println!(
                "  {} files, {} total · rehashed {} files ({}) · {} new chunks ({} stored) · {} reused · {:.2?}",
                st.files,
                human(st.bytes_total),
                st.files_hashed,
                human(st.bytes_hashed),
                st.chunks_new,
                human(st.stored_bytes_new),
                st.chunks_reused,
                st.elapsed
            );
            print_skipped(&s.skipped);
        }
        Cmd::Status { limit } => {
            let head_tree = repo.head()?.map(|h| repo.read_commit(&h)).transpose()?.map(|c| c.tree_id());
            let probe = repo.snapshot(&SnapshotOptions::probe())?;
            let changes = diff_trees(&repo, head_tree, Some(probe.tree))?;
            let before = head_tree.map(|t| count_files(&repo, &t)).transpose()?;
            print_summary(&summarize(&changes, before), limit);
            print_skipped(&probe.skipped);
        }
        Cmd::Log { limit } => {
            for (id, c) in repo.log(None, limit)? {
                let sess = c.session.map(|s| format!(" [session {s}]")).unwrap_or_default();
                println!("{}  {}  {}:{}{}  {}", id.short(), c.time, c.author.kind.as_str(), c.author.name, sess, c.message);
            }
        }
        Cmd::Show { commit, limit } => {
            let id = repo.resolve(&commit)?;
            let c = repo.read_commit(&id)?;
            println!("commit  {id}\ntree    {}\nauthor  {}:{}\ntime    {}\nmessage {}", c.tree_id(), c.author.kind.as_str(), c.author.name, c.time, c.message);
            if let Some(s) = c.session {
                println!("session {s}");
            }
            for (k, v) in &c.meta {
                println!("meta    {k} = {v}");
            }
            let parent_tree = c.parent_ids().first().map(|p| repo.read_commit(p)).transpose()?.map(|p| p.tree_id());
            println!();
            let before = parent_tree.map(|t| count_files(&repo, &t)).transpose()?;
            print_summary(&summarize(&diff_trees(&repo, parent_tree, Some(c.tree_id()))?, before), limit);
        }
        Cmd::Diff { from, to, limit } => {
            let from_tree = repo.read_commit(&repo.resolve(from.as_deref().unwrap_or("HEAD"))?)?.tree_id();
            let to_tree = match to {
                Some(t) => repo.read_commit(&repo.resolve(&t)?)?.tree_id(),
                None => repo.snapshot(&SnapshotOptions::probe())?.tree,
            };
            let before = count_files(&repo, &from_tree)?;
            print_summary(&summarize(&diff_trees(&repo, Some(from_tree), Some(to_tree))?, Some(before)), limit);
        }
        Cmd::Restore { commit, paths } => {
            let target = repo.resolve(&commit)?;
            let out = restore(&mut repo, &RestoreOptions { target, paths, message: None, session: None })?;
            if out.applied == 0 {
                println!("Already matches {}.", target.short());
            } else {
                println!(
                    "Restored {} change(s) to match {}. {}",
                    out.applied,
                    target.short(),
                    if out.verified { "Verified." } else { "WARNING: verification found differences; run `ledger status`." }
                );
                if let Some(cp) = out.checkpoint {
                    println!("The previous state was saved as {}; `ledger restore {}` brings it back.", cp.short(), cp.short());
                }
            }
        }
        Cmd::Cat { commit, path } => {
            let c = repo.read_commit(&repo.resolve(&commit)?)?;
            let e = repo.lookup(&c.tree_id(), &path)?.with_context(|| format!("{} not in snapshot", path.display()))?;
            match (e.kind, e.object_id()) {
                (EntryKind::File, Some(m)) => {
                    repo.write_file_content(&m, &mut std::io::stdout().lock())?;
                }
                _ => bail!("{} is not a file in that snapshot", path.display()),
            }
        }
        Cmd::Run { name, command } => {
            let cmdline = command.join(" ");
            let name = name.unwrap_or_else(|| cmdline.clone());
            let agent = Path::new(&command[0]).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let st = session::start(&mut repo, &name, &cmdline)?;
            print_skipped(&st.skipped);
            eprintln!("ledger: session {} started (snapshot {}). Running: {cmdline}", st.id, st.start.short());
            let status = std::process::Command::new(&command[0])
                .args(&command[1..])
                .current_dir(&dir)
                .status()
                .with_context(|| format!("starting {}", command[0]))?;
            let fin = session::finish(&mut repo, st.id, &agent)?;
            eprintln!("\nledger: session {} ended ({status}). Changes:", st.id);
            let s = summarize(&fin.changes, Some(fin.files_before));
            print_summary(&s, 50);
            print_skipped(&fin.skipped);
            if !fin.changes.is_empty() {
                println!("\nKeep:  ledger accept {}\nUndo:  ledger undo {}    (or: ledger undo {} <paths>…)", st.id, st.id, st.id);
            }
            return Ok(if status.success() { ExitCode::SUCCESS } else { ExitCode::from(status.code().unwrap_or(1).clamp(1, 255) as u8) });
        }
        Cmd::Sessions => {
            for s in repo.meta.sessions()? {
                println!("{:>4}  {:<16}  {}  {}", s.id, s.status.as_str(), s.started, s.name);
            }
        }
        Cmd::Review { id, limit } => {
            let (changes, before) = session::review(&repo, id)?;
            print_summary(&summarize(&changes, Some(before)), limit);
        }
        Cmd::Accept { id } => {
            session::accept(&mut repo, id)?;
            println!("Session {id} accepted.");
        }
        Cmd::Undo { id, paths, force } => {
            let out = session::undo(&mut repo, id, paths, force)?;
            if out.applied == 0 {
                println!("Nothing to undo.");
            } else {
                println!(
                    "Undid session {id}: {} change(s) reverted. {}",
                    out.applied,
                    if out.verified { "Verified." } else { "WARNING: verification found differences; run `ledger status`." }
                );
                if let Some(c) = out.commit {
                    println!("The undo is itself a snapshot ({}); restore its parent to redo.", c.short());
                }
            }
        }
        Cmd::Verify => {
            let r = verify::verify(&repo)?;
            println!(
                "OK: {} commits, {} trees, {} manifests, {} chunks ({}) verified; event log intact ({} events); {} unreachable objects.",
                r.commits, r.trees, r.manifests, r.chunks, human(r.chunk_bytes), r.events, r.unreachable
            );
        }
        Cmd::Stats => {
            let s = verify::stats(&repo)?;
            println!("Snapshots:            {}", s.commits);
            println!("Latest snapshot:      {} files, {}", s.head_files, human(s.head_bytes));
            println!("All snapshots (full): {}", human(s.all_snapshots_bytes));
            println!("Stored on disk:       {} in {} objects", human(s.stored_bytes), s.stored_objects);
            if s.stored_bytes > 0 {
                println!("Effective ratio:      {:.1}× (dedup + compression)", s.all_snapshots_bytes as f64 / s.stored_bytes as f64);
            }
        }
        Cmd::Events { limit } => {
            let n = repo.meta.verify_events()?;
            let ev = repo.meta.events()?;
            for e in ev.iter().rev().take(limit).rev() {
                println!("{:>5}  {}  {:<14} {}", e.seq, e.time, e.kind, e.payload);
            }
            println!("(hash chain verified: {n} events)");
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ledger: error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
