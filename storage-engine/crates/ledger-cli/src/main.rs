use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use ledger_core::diff::{diff_trees, summarize, Summary};
use ledger_core::objects::{Author, EntryKind};
use ledger_core::platform::{self, PlaceholderRecord};
use ledger_core::repo::{EncryptOptions, InitOptions, Repo, SnapshotOptions, StorePlacement};
use ledger_core::restore::{restore, RestoreOptions};
use ledger_core::gc::{gc, GcOptions};
use ledger_core::keys::{self, KdfParams, Unlock};
use ledger_core::{session, sync, verify};
use notify::{RecursiveMode, Watcher};
use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
use signal_hook::iterator::exfiltrator::WithOrigin;
use signal_hook::iterator::SignalsInfo;
use signal_hook::low_level::siginfo::Cause;
use signal_hook::low_level::signal_name;
use std::os::unix::process::ExitStatusExt;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

mod search_cmd;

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
    ///
    /// In a folder synced by iCloud Drive, Dropbox, OneDrive or Google Drive
    /// the store is kept outside the folder automatically.
    Init {
        path: Option<PathBuf>,
        /// Keep the store outside the folder: in DIR, or (without DIR) in
        /// the per-machine data directory.
        #[arg(long, value_name = "DIR", num_args = 0..=1, conflicts_with = "store_inside")]
        store: Option<Option<PathBuf>>,
        /// Keep the store in the folder (`.ledger/`) even if the folder is
        /// synced by a cloud service. Not recommended.
        #[arg(long)]
        store_inside: bool,
        /// macOS: exclude the store from Time Machine backups (default: backed up).
        #[arg(long)]
        exclude_from_time_machine: bool,
        /// Encrypt the repository (passphrase from LEDGER_PASSPHRASE or a prompt).
        /// A recovery key is printed once.
        #[arg(long, conflicts_with = "join")]
        encrypt: bool,
        /// Join a repository through its remote (another machine): add it as
        /// a remote and fetch it. An encrypted one asks for its passphrase
        /// (or LEDGER_PASSPHRASE / LEDGER_RECOVERY_KEY). The folder is not
        /// touched; `ledger restore <remote>/main` checks the files out.
        #[arg(long, value_name = "URL")]
        join: Option<String>,
        /// Name for the joined remote.
        #[arg(long, default_value = "origin", requires = "join")]
        remote_name: String,
    },
    /// Reconnect a folder to its external store (after moving it to another disk).
    Attach {
        #[arg(long, value_name = "DIR")]
        store: PathBuf,
        path: Option<PathBuf>,
    },
    /// Manage the keys of an encrypted repository.
    Key {
        #[command(subcommand)]
        cmd: KeyCmd,
    },
    /// Take a snapshot now.
    Snapshot {
        #[arg(short, long, default_value = "manual snapshot")]
        message: String,
        #[arg(long)]
        allow_empty: bool,
        /// Afterwards, update the search index in a separate background process.
        #[arg(long)]
        index: bool,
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
    Restore {
        commit: String,
        paths: Vec<PathBuf>,
        /// Replace or delete files that are cloud placeholders (not downloaded).
        #[arg(long)]
        overwrite_cloud_placeholders: bool,
    },
    /// Print a file as it was in a snapshot.
    Cat {
        commit: String,
        path: PathBuf,
        /// Start at this byte (verified range read; only the chunks covering it are read).
        #[arg(long)]
        offset: Option<u64>,
        /// Print at most this many bytes (default: to the end of the file).
        #[arg(long)]
        length: Option<u64>,
    },
    /// Run a command (e.g. an AI agent) as a reviewable, undoable session.
    Run {
        #[arg(long)]
        name: Option<String>,
        /// Don't take checkpoint snapshots while the command runs.
        #[arg(long)]
        no_checkpoints: bool,
        /// Checkpoint after this many seconds without file changes.
        #[arg(long, default_value_t = 2)]
        quiet_secs: u64,
        /// After the session ends, update the search index in a separate background process.
        #[arg(long)]
        index: bool,
        #[arg(trailing_var_arg = true, required = true)]
        command: Vec<String>,
    },
    /// Close a session left running (e.g. if ledger was killed) by taking its end snapshot.
    End { id: u64 },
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
        /// Replace or delete files that are cloud placeholders (not downloaded).
        #[arg(long)]
        overwrite_cloud_placeholders: bool,
    },
    /// Verify every stored object and the event log.
    Verify,
    /// Delete unreferenced data and (optionally) prune old snapshots.
    Gc {
        /// Prune snapshots older than this many days (default: keep all history).
        #[arg(long)]
        keep_days: Option<f64>,
        /// Always keep at least this many recent snapshots.
        #[arg(long, default_value_t = 10)]
        keep_min: usize,
        /// Never delete data written in the last N seconds.
        #[arg(long, default_value_t = 600)]
        grace_secs: u64,
        /// Report what would be deleted without deleting anything.
        #[arg(long)]
        dry_run: bool,
    },
    /// Storage usage, dedup and compression.
    Stats,
    /// Build or update the search index (incremental; never touches the working folder).
    Index(search_cmd::IndexArgs),
    /// Search file contents: keywords and meaning, in HEAD or any retained snapshot.
    Search(search_cmd::SearchArgs),
    /// Show the tamper-evident event log.
    Events {
        #[arg(short = 'n', default_value_t = 20)]
        limit: usize,
    },
    /// Manage remotes (file:///dir or s3://bucket/prefix).
    Remote {
        #[command(subcommand)]
        cmd: RemoteCmd,
    },
    /// Upload local main to a remote, then move the remote's main (never forced).
    Push {
        #[arg(default_value = "origin")]
        remote: String,
        #[command(flatten)]
        sync: SyncArgs,
    },
    /// Download a remote's main into remotes/<remote>/main. Never touches the folder or main.
    Fetch {
        #[arg(default_value = "origin")]
        remote: String,
        #[command(flatten)]
        sync: SyncArgs,
    },
    /// Fetch, then report how local main relates to the remote (never touches the folder).
    Pull {
        #[arg(default_value = "origin")]
        remote: String,
        #[command(flatten)]
        sync: SyncArgs,
    },
    /// Move main (and the folder) to remotes/<remote>/main when main is its ancestor.
    FastForward {
        #[arg(default_value = "origin")]
        remote: String,
    },
    /// Transfer state.
    Sync {
        #[command(subcommand)]
        cmd: SyncCmd,
    },
}

#[derive(Subcommand)]
enum RemoteCmd {
    /// Add a remote. S3 endpoint, region and credentials come from AWS_* / LEDGER_S3_* variables.
    Add {
        name: String,
        url: String,
        /// Allow syncing a folder (or remote directory) managed by iCloud, Dropbox, OneDrive or Google Drive.
        #[arg(long)]
        allow_cloud_folder: bool,
    },
    /// List remotes.
    List,
    /// Remove a remote and its remote-tracking ref.
    Remove { name: String },
}

#[derive(Subcommand)]
enum SyncCmd {
    /// Per-object state of the running (or last) push or fetch.
    Status {
        /// Show every unfinished object, not just the first 50.
        #[arg(long)]
        all: bool,
    },
}

#[derive(clap::Args)]
struct SyncArgs {
    /// Transfers in flight.
    #[arg(long, default_value_t = 16)]
    jobs: usize,
    /// Allow syncing a folder managed by another sync engine (PLAT-4).
    #[arg(long)]
    allow_cloud_folder: bool,
    /// No progress lines on stderr.
    #[arg(long, short)]
    quiet: bool,
}

impl SyncArgs {
    fn options(&self) -> sync::SyncOptions {
        sync::SyncOptions {
            jobs: self.jobs.max(1),
            allow_cloud_folder: self.allow_cloud_folder,
            progress: !self.quiet && std::io::IsTerminal::is_terminal(&std::io::stderr()),
            ..Default::default()
        }
    }
}

#[derive(Subcommand)]
enum KeyCmd {
    /// Change the passphrase (unlock with the current one, or with
    /// LEDGER_RECOVERY_KEY; the new one comes from LEDGER_NEW_PASSPHRASE or a prompt).
    Passwd,
    /// Show whether the repository is encrypted.
    Status,
}

/// A new passphrase: `env` if set, else prompted twice.
fn new_passphrase(env: &str) -> Result<String> {
    if let Ok(p) = std::env::var(env) {
        return Ok(p);
    }
    let a = rpassword::prompt_password("New passphrase: ").context("reading the passphrase (or set the environment variable)")?;
    let b = rpassword::prompt_password("Repeat the passphrase: ")?;
    if a != b {
        bail!("the passphrases do not match");
    }
    Ok(a)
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

/// PLAT-2: files the cloud provider has not downloaded to this computer.
fn print_placeholders(ph: &[(PathBuf, PlaceholderRecord)]) {
    if ph.is_empty() {
        return;
    }
    let unrecorded: Vec<&PathBuf> = ph.iter().filter(|(_, r)| *r == PlaceholderRecord::NotRecorded).map(|(p, _)| p).collect();
    eprintln!(
        "  {} cloud placeholder(s) not downloaded on this computer were left unread (recorded as their last known version).",
        ph.len()
    );
    if !unrecorded.is_empty() {
        eprintln!("  {} of them have no earlier version and are not in this snapshot (not treated as deleted):", unrecorded.len());
        for p in unrecorded.iter().take(10) {
            eprintln!("    {}", p.display());
        }
    }
}

/// PLAT-5: label likely provider conflict copies (informational only).
fn print_conflict_hints(repo: &Repo, tree: &ledger_core::ObjectId, changes: &[ledger_core::diff::Change]) {
    let Ok(hints) = platform::conflict_copy_hints(repo, tree, changes) else { return };
    if hints.is_empty() {
        return;
    }
    println!("  Possible sync conflict copies (Ledger never merges or deletes these; compare and keep what you want):");
    for h in hints.iter().take(10) {
        println!("    ℹ  {h}");
    }
}

fn print_ignored(n: usize) {
    if n > 0 {
        println!("{n} path(s) left untouched because .ledgerignore excludes them.");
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

/// Turn paths as the user typed them (relative to `dir`, `./x`, absolute)
/// into paths relative to the repository root. A path naming the root itself
/// selects everything, which callers represent as an empty list.
fn repo_paths(repo: &Repo, dir: &Path, paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    let base = dir.canonicalize().with_context(|| format!("{} does not exist", dir.display()))?;
    let mut out = Vec::new();
    for p in paths {
        let mut abs = PathBuf::new();
        for c in base.join(&p).components() {
            match c {
                Component::CurDir => {}
                Component::ParentDir => {
                    abs.pop();
                }
                c => abs.push(c),
            }
        }
        let rel = abs
            .strip_prefix(repo.root())
            .with_context(|| format!("{} is outside the repository {}", p.display(), repo.root().display()))?;
        if rel.as_os_str().is_empty() {
            return Ok(vec![]);
        }
        out.push(rel.to_path_buf());
    }
    Ok(out)
}

fn run(cli: Cli) -> Result<ExitCode> {
    let dir = cli.dir;
    if let Cmd::Init { path, store, store_inside, exclude_from_time_machine, encrypt, join, remote_name } = &cli.cmd {
        let p = path.clone().unwrap_or_else(|| dir.clone());
        let placement = match (store, store_inside) {
            (Some(d), _) => StorePlacement::External(d.clone()),
            (None, true) => StorePlacement::Inside,
            (None, false) => StorePlacement::Auto,
        };
        let encryption = if *encrypt {
            Some(EncryptOptions { passphrase: new_passphrase(keys::PASSPHRASE_ENV)?, kdf: KdfParams::default() })
        } else {
            None
        };
        // Joining: read the remote first, so a bad URL creates nothing.
        let joined = match join {
            Some(url) => {
                let parsed = ledger_core::remote::RemoteUrl::parse(url)?;
                let remote = ledger_core::remote::open(&parsed)?;
                if !remote.check_marker(false)? {
                    bail!("{url} is not a ledger remote yet (nothing has been pushed to it)");
                }
                let keys = ledger_core::remote_keys::wrapped_keys(&remote)?;
                Some((url.clone(), remote, keys))
            }
            None => None,
        };
        let join_keys = joined.as_ref().and_then(|(_, _, k)| k.clone());
        let (mut repo, report) = Repo::init_with(&p, &InitOptions { placement, encryption, join_keys, ..Default::default() })?;
        if let Some(key) = &report.recovery_key {
            // ENC-6: shown once, never stored.
            println!("Encrypted repository. Recovery key (shown only once; store it somewhere safe):\n\n    {}\n", key.0.as_str());
            println!("Without the passphrase or this key, the snapshots cannot be recovered by anyone.");
        }
        if let (Some(s), true) = (&report.sync, report.external) {
            println!("{}.", s.describe());
            println!(
                "Keeping Ledger's store outside it, at {}, so it is never uploaded or synced to your other computers.",
                repo.ledger_dir().display()
            );
            println!("Nothing is added to the folder. Each computer that protects this folder keeps its own history.");
        } else if report.external {
            println!("Store: {}", repo.ledger_dir().display());
        }
        for w in &report.warnings {
            eprintln!("ledger: warning: {w}");
        }
        if *exclude_from_time_machine {
            platform::exclude_from_time_machine(&repo.ledger_dir())?;
            println!("Excluded the store from Time Machine.");
        }
        let snap = repo.snapshot(&SnapshotOptions::new("initial snapshot", Author::human(user_name())))?;
        println!(
            "Protecting {} ({} files, {}). Initial snapshot {}.",
            repo.root().display(),
            snap.stats.files,
            human(snap.stats.bytes_total),
            snap.commit.map(|c| c.short()).unwrap_or_default()
        );
        print_skipped(&snap.skipped);
        print_placeholders(&snap.placeholders);
        if let Some((url, remote, _)) = joined {
            sync::add_remote(&mut repo, remote_name, &url, false)?;
            let rep = sync::fetch(&mut repo, remote_name, &remote, &sync::SyncOptions { progress: true, ..Default::default() })?;
            let enc = if repo.is_encrypted() { " (encrypted)" } else { "" };
            println!("Joined {url}{enc}: fetched {} object(s).", rep.objects_received);
            // Into an empty folder, check the files out by fast-forwarding, so
            // this machine continues the same history and can push. Otherwise
            // leave the folder alone and say how (SYNC-6).
            match sync::fast_forward(&mut repo, remote_name) {
                Ok(ff) if ff.verified => println!("Checked out {} ({} change(s)). Verified.", ff.to.short(), ff.applied),
                Ok(ff) => println!("Checked out {}; WARNING: verification found differences; run `ledger status`.", ff.to.short()),
                Err(e) => println!(
                    "The folder was not touched ({e:#}). `ledger fast-forward` or `ledger restore {remote_name}/main` checks the files out."
                ),
            }
        }
        return Ok(ExitCode::SUCCESS);
    }
    if let Cmd::Attach { store, path } = &cli.cmd {
        let repo = Repo::attach(&path.clone().unwrap_or_else(|| dir.clone()), store, None)?;
        println!("{} now uses the store {}.", repo.root().display(), repo.ledger_dir().display());
        return Ok(ExitCode::SUCCESS);
    }
    if let Cmd::Run { name, no_checkpoints, quiet_secs, index, command } = cli.cmd {
        let code = run_session(&dir, name, command, !no_checkpoints, quiet_secs)?;
        if index {
            if let Ok(repo) = Repo::open_read_only(&dir) {
                search_cmd::spawn_background_index(&repo);
            }
        }
        return Ok(code);
    }
    // Search never takes the repository lock (SRCH-2).
    match cli.cmd {
        Cmd::Index(a) => return search_cmd::index_cmd(&dir, a).map(|_| ExitCode::SUCCESS),
        Cmd::Search(a) => return search_cmd::search_cmd(&dir, a).map(|_| ExitCode::SUCCESS),
        _ => {}
    }
    // Reads the status file without the repository lock, which a running
    // push or fetch holds.
    if let Cmd::Sync { cmd: SyncCmd::Status { all } } = &cli.cmd {
        let s = sync::read_status(&dir)?;
        let lines: Vec<&str> = s.lines().collect();
        let limit = if *all { usize::MAX } else { 54 };
        for l in lines.iter().take(limit) {
            println!("{l}");
        }
        if lines.len() > limit {
            println!("… {} more objects (use --all)", lines.len() - limit);
        }
        return Ok(ExitCode::SUCCESS);
    }
    let mut repo = Repo::open(&dir)?;
    match cli.cmd {
        Cmd::Init { .. } | Cmd::Attach { .. } | Cmd::Run { .. } | Cmd::Index(_) | Cmd::Search(_) | Cmd::Sync { .. } => unreachable!(),
        Cmd::Key { cmd: KeyCmd::Status } => {
            if repo.is_encrypted() {
                println!("Encrypted (XChaCha20-Poly1305, keyed BLAKE3 IDs; master key wrapped in .ledger/keys).");
            } else {
                println!("Not encrypted.");
            }
        }
        Cmd::Key { cmd: KeyCmd::Passwd } => {
            if !repo.is_encrypted() {
                bail!("this repository is not encrypted");
            }
            let new = new_passphrase("LEDGER_NEW_PASSPHRASE")?;
            repo.change_passphrase(&Unlock::Auto, &new, KdfParams::default())?;
            println!("Passphrase changed. The recovery key still works.");
        }
        Cmd::Snapshot { message, allow_empty, index } => {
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
            if st.ignored_by_rules > 0 {
                println!("  {} path(s) excluded by .ledgerignore", st.ignored_by_rules);
            }
            print_skipped(&s.skipped);
            print_placeholders(&s.placeholders);
            if index {
                search_cmd::spawn_background_index(&repo);
            }
        }
        Cmd::Status { limit } => {
            let head_tree = repo.head()?.map(|h| repo.read_commit(&h)).transpose()?.map(|c| c.tree_id());
            let probe = repo.snapshot(&SnapshotOptions::probe())?;
            let changes = diff_trees(&repo, head_tree, Some(probe.tree))?;
            let before = head_tree.map(|t| count_files(&repo, &t)).transpose()?;
            print_summary(&summarize(&changes, before), limit);
            print_conflict_hints(&repo, &probe.tree, &changes);
            print_skipped(&probe.skipped);
            print_placeholders(&probe.placeholders);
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
        Cmd::Restore { commit, paths, overwrite_cloud_placeholders } => {
            repo.platform.allow_placeholder_overwrite = overwrite_cloud_placeholders;
            let target = repo.resolve(&commit)?;
            let paths = repo_paths(&repo, &dir, paths)?;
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
            print_ignored(out.ignored);
        }
        Cmd::Cat { commit, path, offset, length } => {
            let c = repo.read_commit(&repo.resolve(&commit)?)?;
            let path = repo_paths(&repo, &dir, vec![path])?.pop().context("not a file path")?;
            let e = repo.lookup(&c.tree_id(), &path)?.with_context(|| format!("{} not in snapshot", path.display()))?;
            match (e.kind, e.object_id()) {
                (EntryKind::File, Some(m)) if offset.is_none() && length.is_none() => {
                    repo.write_file_content(&m, &mut std::io::stdout().lock())?;
                }
                (EntryKind::File, Some(m)) => {
                    let (offset, size) = (offset.unwrap_or(0), repo.read_manifest(&m)?.size);
                    if offset > size {
                        bail!("--offset {offset} is past the end of {} ({size} bytes)", path.display());
                    }
                    let len = length.map_or(size - offset, |l| l.min(size - offset));
                    repo.write_file_range(&m, offset, len, &mut std::io::stdout().lock())?;
                }
                _ => bail!("{} is not a file in that snapshot", path.display()),
            }
        }
        Cmd::End { id } => {
            let fin = session::finish(&mut repo, id, "unknown")?;
            print_summary(&summarize(&fin.changes, Some(fin.files_before)), 50);
            println!("\nSession {id} closed. Keep: ledger accept {id}   Undo: ledger undo {id}");
        }
        Cmd::Sessions => {
            for s in repo.meta.sessions()? {
                println!("{:>4}  {:<16}  {}  {}", s.id, s.status.as_str(), s.started, s.name);
            }
        }
        Cmd::Review { id, limit } => {
            let (changes, before) = session::review(&repo, id)?;
            print_summary(&summarize(&changes, Some(before)), limit);
            if let Some(end) = repo.meta.session(id)?.and_then(|s| s.end) {
                print_conflict_hints(&repo, &repo.read_commit(&end)?.tree_id(), &changes);
            }
            let commits = session::session_commits(&repo, id)?;
            if commits.len() > 1 {
                println!("\nCheckpoints during the session (restore any with `ledger restore <id>`):");
                for (cid, c) in commits {
                    println!("  {}  {}  {}", cid.short(), c.time, c.message);
                }
            }
        }
        Cmd::Accept { id } => {
            session::accept(&mut repo, id)?;
            println!("Session {id} accepted.");
        }
        Cmd::Undo { id, paths, force, overwrite_cloud_placeholders } => {
            repo.platform.allow_placeholder_overwrite = overwrite_cloud_placeholders;
            let paths = repo_paths(&repo, &dir, paths)?;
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
            print_ignored(out.ignored);
        }
        Cmd::Verify => {
            let r = verify::verify(&repo)?;
            println!(
                "OK: {} commits, {} trees, {} manifests, {} chunks ({}) verified; event log intact ({} events); {} unreachable objects.",
                r.commits, r.trees, r.manifests, r.chunks, human(r.chunk_bytes), r.events, r.unreachable
            );
            println!(
                "Range-read outboards: {} consistent with their chunks{}.",
                r.outboards,
                if r.outboards_missing > 0 {
                    format!("; {} older multi-frame chunks have none (range reads verify the whole chunk)", r.outboards_missing)
                } else {
                    String::new()
                }
            );
        }
        Cmd::Stats => {
            let s = verify::stats(&repo)?;
            println!(
                "Store:                {}{}",
                repo.ledger_dir().display(),
                if repo.binding().is_some() { " (outside the folder)" } else { "" }
            );
            println!("Snapshots:            {}", s.commits);
            println!("Latest snapshot:      {} files, {}", s.head_files, human(s.head_bytes));
            println!("All snapshots (full): {}", human(s.all_snapshots_bytes));
            println!("Stored objects:       {} ({} packs, {} loose)", human(s.stored_bytes), s.packs, s.loose_objects);
            println!("Disk space used:      {} (including metadata and filesystem overhead)", human(s.allocated_bytes));
            if s.allocated_bytes > 0 {
                println!("Effective ratio:      {:.1}× (all snapshots ÷ disk used)", s.all_snapshots_bytes as f64 / s.allocated_bytes as f64);
            }
        }
        Cmd::Gc { keep_days, keep_min, grace_secs, dry_run } => {
            let r = gc(&mut repo, &GcOptions { keep_days, keep_min, grace: Duration::from_secs(grace_secs), dry_run, ..Default::default() })?;
            let verb = if dry_run { "Would free" } else { "Freed" };
            if let Some(h) = r.new_horizon {
                println!("Retention: keeping {} snapshots back to {}; pruning {} older.", r.commits_kept, h.short(), r.commits_pruned);
            } else {
                println!("Retention: keeping all {} snapshots.", r.commits_kept);
            }
            if r.sessions_expired > 0 {
                println!("{} session(s) can no longer be undone (their start was pruned).", r.sessions_expired);
            }
            println!(
                "{verb} {}: {} loose objects, {} outboards, {} empty packs, {} packs compacted ({} objects moved). {} live objects.",
                human(r.bytes_freed), r.loose_deleted, r.outboards_deleted, r.packs_deleted, r.packs_compacted, r.objects_moved, r.live_objects
            );
            if !dry_run {
                search_cmd::after_gc(&repo);
            }
        }
        Cmd::Remote { cmd } => match cmd {
            RemoteCmd::Add { name, url, allow_cloud_folder } => {
                let u = sync::add_remote(&mut repo, &name, &url, allow_cloud_folder)?;
                println!("Added remote {name} → {u}. `ledger push {name}` uploads main; `ledger fetch {name}` downloads.");
            }
            RemoteCmd::List => {
                for (n, u) in sync::remotes(&repo)? {
                    let t = repo.meta.get_ref(&sync::tracking_ref(&n))?.map(|c| c.short()).unwrap_or_else(|| "-".into());
                    println!("{n}\t{u}\t(remotes/{n}/main: {t})");
                }
            }
            RemoteCmd::Remove { name } => {
                sync::remove_remote(&mut repo, &name)?;
                println!("Removed remote {name}.");
            }
        },
        Cmd::Push { remote, sync: a } => {
            let r = sync::open_remote(&repo, &remote)?;
            let rep = sync::push(&mut repo, &remote, &r, &a.options())?;
            if rep.up_to_date {
                println!("{remote} is already at {}.", rep.pushed.short());
            } else {
                println!(
                    "Pushed {} to {remote} ({} → {}): {} commit(s), {} object(s) sent ({} new pack(s) plus loose objects), {} already there, {} in {:.1}s ({:.1} MB/s).",
                    rep.pushed.short(),
                    rep.remote_before.map(|c| c.short()).unwrap_or_else(|| "empty".into()),
                    rep.pushed.short(),
                    rep.commits,
                    rep.objects_sent,
                    rep.packs_sent,
                    rep.objects_present,
                    human(rep.bytes_sent),
                    rep.elapsed.as_secs_f64(),
                    rep.bytes_sent as f64 / 1e6 / rep.elapsed.as_secs_f64().max(1e-3)
                );
            }
        }
        Cmd::Fetch { remote, sync: a } => fetch_cmd(&mut repo, &remote, &a, false)?,
        Cmd::Pull { remote, sync: a } => fetch_cmd(&mut repo, &remote, &a, true)?,
        Cmd::FastForward { remote } => {
            let ff = sync::fast_forward(&mut repo, &remote)?;
            if ff.applied == 0 && ff.from == Some(ff.to) {
                println!("main is already at {}.", ff.to.short());
            } else {
                println!(
                    "Fast-forwarded main {} → {}: {} change(s) applied to the folder. {}",
                    ff.from.map(|c| c.short()).unwrap_or_else(|| "(none)".into()),
                    ff.to.short(),
                    ff.applied,
                    if ff.verified { "Verified." } else { "WARNING: the folder differs from the snapshot; run `ledger status`." }
                );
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

fn fetch_cmd(repo: &mut Repo, remote: &str, a: &SyncArgs, pull: bool) -> Result<()> {
    let r = sync::open_remote(repo, remote)?;
    let rep = sync::fetch(repo, remote, &r, &a.options())?;
    let t = sync::tracking_ref(remote);
    match rep.tip {
        None => println!("{remote} has nothing pushed yet."),
        Some(tip) if rep.up_to_date => println!("{t} is up to date at {}.", tip.short()),
        Some(tip) => println!(
            "Fetched {t}: {} → {} ({} commit(s), {} object(s), {} in {:.1}s, {:.1} MB/s; {} already here). The folder was not touched.",
            rep.previous.map(|c| c.short()).unwrap_or_else(|| "(none)".into()),
            tip.short(),
            rep.commits,
            rep.objects_received,
            human(rep.bytes_received),
            rep.elapsed.as_secs_f64(),
            rep.bytes_received as f64 / 1e6 / rep.elapsed.as_secs_f64().max(1e-3),
            rep.objects_present
        ),
    }
    if pull {
        let head = repo.head()?;
        let head_empty = match head {
            Some(h) => repo.read_tree(&repo.read_commit(&h)?.tree_id())?.entries.is_empty(),
            None => true,
        };
        let rel = match sync::relation(repo, head, rep.tip)? {
            sync::Relation::Diverged if head_empty => sync::Relation::Behind,
            r => r,
        };
        match rel {
            sync::Relation::Same => println!("main matches {t}."),
            sync::Relation::Ahead => println!("main is ahead of {t}: `ledger push {remote}` uploads it."),
            sync::Relation::Behind => println!(
                "main is behind {t}: `ledger fast-forward {remote}` moves main and the folder to it (`ledger diff main {t}` shows what changes)."
            ),
            sync::Relation::Diverged => println!(
                "main and {t} have diverged (merging is not supported). `ledger restore {t}` takes its files as a new snapshot; your history is kept."
            ),
        }
    }
    Ok(())
}

/// Run a command as a session, checkpointing while it works (§8.1).
///
/// The repository lock is released while the command runs, so `ledger status`
/// etc. still work, and is re-taken briefly for each checkpoint.
fn run_session(dir: &Path, name: Option<String>, command: Vec<String>, checkpoints: bool, quiet_secs: u64) -> Result<ExitCode> {
    let cmdline = command.join(" ");
    let name = name.unwrap_or_else(|| cmdline.clone());
    let agent = Path::new(&command[0]).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let (id, root) = {
        let mut repo = Repo::open(dir)?;
        let st = session::start(&mut repo, &name, &cmdline)?;
        print_skipped(&st.skipped);
        eprintln!("ledger: session {} started (snapshot {}). Running: {cmdline}", st.id, st.start.short());
        (st.id, repo.root().to_path_buf())
    };

    let (tx, rx) = mpsc::channel::<()>();
    let watcher = if checkpoints {
        let w = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
            if let Ok(ev) = res {
                if ev.paths.iter().any(|p| !p.components().any(|c| c.as_os_str() == ".ledger")) {
                    let _ = tx.send(());
                }
            }
        });
        match w.and_then(|mut w| w.watch(&root, RecursiveMode::Recursive).map(|_| w)) {
            Ok(w) => Some(w),
            Err(e) => {
                eprintln!("ledger: file watching unavailable ({e}); checkpointing every 30 s instead");
                None
            }
        }
    } else {
        drop(tx);
        None
    };
    let poll = checkpoints && watcher.is_none();

    // Ctrl-C, `kill` and a terminal hangup must not kill ledger along with
    // the command: the session would be left "running" with no end snapshot.
    // Caught signals (unlike ignored ones) are reset on exec, so the command
    // keeps its default signal behaviour.
    let mut signals = SignalsInfo::<WithOrigin>::new([SIGINT, SIGTERM, SIGHUP]).context("installing signal handlers")?;
    // The command (an agent) must not inherit the repository's secrets.
    let mut child = match std::process::Command::new(&command[0])
        .args(&command[1..])
        .current_dir(dir)
        .env_remove(keys::PASSPHRASE_ENV)
        .env_remove(keys::RECOVERY_ENV)
        .env_remove("LEDGER_NEW_PASSPHRASE")
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            // Don't leave a session "running" for a command that never ran.
            session::finish(&mut Repo::open(dir)?, id, &agent)?;
            return Err(e).with_context(|| format!("starting {} (session {id} closed)", command[0]));
        }
    };
    let quiet = Duration::from_secs(quiet_secs);
    let max_wait = Duration::from_secs(10);
    let (mut dirty_since, mut last_event, mut last_poll) = (None::<Instant>, Instant::now(), Instant::now());
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        for sig in signals.pending() {
            // A signal from the terminal (Ctrl-C, hangup) already reached the
            // command through its process group; forwarding it would deliver
            // it twice, and agents treat a second Ctrl-C as "quit now".
            // Signals sent to ledger alone (`kill <pid>`) are passed on.
            if sig.cause != Cause::Kernel {
                // SAFETY: kill(2) has no memory-safety preconditions. The child
                // has not been reaped (try_wait just returned None), so its pid
                // cannot have been reused.
                unsafe { libc::kill(child.id() as libc::pid_t, sig.signal) };
            }
            let name = signal_name(sig.signal).unwrap_or("signal");
            eprintln!("ledger: {name}: waiting for {} to exit, then ending session {id}", command[0]);
        }
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(()) => {
                last_event = Instant::now();
                dirty_since.get_or_insert(last_event);
                while rx.try_recv().is_ok() {}
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => std::thread::sleep(Duration::from_millis(200)),
        }
        let due = match dirty_since {
            Some(since) => last_event.elapsed() >= quiet || since.elapsed() >= max_wait,
            None => poll && last_poll.elapsed() >= Duration::from_secs(30),
        };
        if due {
            let res = Repo::open(dir).and_then(|mut repo| session::checkpoint(&mut repo, id, &agent));
            match res {
                Ok(Some(c)) => eprintln!("ledger: checkpoint {} (session {id})", c.short()),
                Ok(None) => {}
                Err(e) => eprintln!("ledger: checkpoint failed, will retry: {e:#}"),
            }
            dirty_since = None;
            last_poll = Instant::now();
        }
    };
    drop(watcher);

    let mut repo = Repo::open(dir)?;
    let fin = session::finish(&mut repo, id, &agent)?;
    eprintln!("\nledger: session {id} ended ({status}). Changes:");
    print_summary(&summarize(&fin.changes, Some(fin.files_before)), 50);
    if let Ok(c) = repo.read_commit(&fin.end) {
        print_conflict_hints(&repo, &c.tree_id(), &fin.changes);
    }
    print_skipped(&fin.skipped);
    let n_checkpoints = session::session_commits(&repo, id)?.len().saturating_sub(1);
    if n_checkpoints > 0 {
        println!("({n_checkpoints} checkpoint(s) taken during the session; see `ledger review {id}`)");
    }
    if !fin.changes.is_empty() {
        println!("\nKeep:  ledger accept {id}\nUndo:  ledger undo {id}    (or: ledger undo {id} <paths>…)");
    }
    // Like a shell: a command killed by a signal exits with 128 + signal.
    let code = status.code().or_else(|| status.signal().map(|s| 128 + s)).unwrap_or(1);
    Ok(if status.success() { ExitCode::SUCCESS } else { ExitCode::from(code.clamp(1, 255) as u8) })
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    // Encrypted repositories without LEDGER_PASSPHRASE ask on the terminal.
    keys::set_prompt(|p| rpassword::prompt_password(p).context("reading the passphrase (or set LEDGER_PASSPHRASE)"));
    // Read-only commands behave like other Unix tools when their output pipe
    // closes (`ledger log | head`): exit quietly instead of panicking in
    // `println!`. Commands that change the repository keep SIGPIPE ignored,
    // so a closed pipe can never kill them halfway through a write.
    let read_only = matches!(
        cli.cmd,
        Cmd::Status { .. }
            | Cmd::Log { .. }
            | Cmd::Show { .. }
            | Cmd::Diff { .. }
            | Cmd::Cat { .. }
            | Cmd::Sessions
            | Cmd::Review { .. }
            | Cmd::Verify
            | Cmd::Stats
            | Cmd::Events { .. }
            | Cmd::Search(_)
    );
    if read_only {
        // SAFETY: restores the default disposition before any threads start.
        unsafe { libc::signal(libc::SIGPIPE, libc::SIG_DFL) };
    }
    // `println!` panics if stdout can't be written (e.g. a full disk). By the
    // time ledger prints, its work is done and durable, so report the failed
    // output as an ordinary error instead of a crash with a backtrace.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = info
            .payload()
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| info.payload().downcast_ref::<&str>().copied())
            .unwrap_or("");
        if msg.starts_with("failed printing to std") {
            let _ = std::io::Write::write_all(&mut std::io::stderr(), format!("ledger: error: {msg}\n").as_bytes());
            std::process::exit(1);
        }
        default_hook(info);
    }));
    match run(cli) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ledger: error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
