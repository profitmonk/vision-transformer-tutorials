//! Agent sessions: snapshot before, snapshot after, review, accept or undo (§8.1).

use crate::diff::{diff_trees, Change};
use crate::id::ObjectId;
use crate::meta::SessionStatus;
use crate::objects::Author;
use crate::repo::{Repo, SnapshotOptions};
use crate::restore::{restore, RestoreOptions, RestoreOutcome};
use anyhow::{anyhow, bail, Result};
use std::path::PathBuf;

pub struct Started {
    pub id: u64,
    pub start: ObjectId,
    pub skipped: Vec<(PathBuf, String)>,
}

pub struct Finished {
    pub end: ObjectId,
    pub changes: Vec<Change>,
    pub files_before: u64,
    pub skipped: Vec<(PathBuf, String)>,
}

fn count_files(repo: &Repo, tree: &ObjectId) -> Result<u64> {
    let mut n = 0;
    for e in repo.read_tree(tree)?.entries {
        match e.kind {
            crate::objects::EntryKind::File => n += 1,
            crate::objects::EntryKind::Dir => n += count_files(repo, &e.object_id().unwrap())?,
            _ => {}
        }
    }
    Ok(n)
}

pub fn start(repo: &mut Repo, name: &str, command: &str) -> Result<Started> {
    let mut opts = SnapshotOptions::new(format!("session start: {name}"), Author::system());
    opts.allow_empty = repo.head()?.is_none();
    opts.meta = vec![("command".into(), command.into())];
    let snap = repo.snapshot(&opts)?;
    let start = match snap.commit {
        Some(c) => c,
        None => repo.head()?.ok_or_else(|| anyhow!("no starting snapshot"))?,
    };
    let id = repo.meta.create_session(name, command, start)?;
    repo.meta.append_event("session-start", &format!("session={id} start={start} name={name:?} command={command:?}"))?;
    Ok(Started { id, start, skipped: snap.skipped })
}

pub fn finish(repo: &mut Repo, id: u64, agent: &str) -> Result<Finished> {
    let s = repo.meta.session(id)?.ok_or_else(|| anyhow!("no session {id}"))?;
    let mut opts = SnapshotOptions::new(format!("session end: {}", s.name), Author::agent(agent));
    opts.session = Some(id);
    opts.meta = vec![("command".into(), s.command.clone())];
    let snap = repo.snapshot(&opts)?;
    let end = match snap.commit {
        Some(c) => c,
        None => repo.head()?.ok_or_else(|| anyhow!("no snapshot"))?,
    };
    repo.meta.finish_session(id, end)?;
    repo.meta.append_event("session-end", &format!("session={id} end={end}"))?;
    let (changes, files_before) = review(repo, id)?;
    Ok(Finished { end, changes, files_before, skipped: snap.skipped })
}

/// Take a checkpoint snapshot during a running session (§8.1). Returns the new
/// commit, or None if nothing changed since the last snapshot.
pub fn checkpoint(repo: &mut Repo, id: u64, agent: &str) -> Result<Option<ObjectId>> {
    let s = repo.meta.session(id)?.ok_or_else(|| anyhow!("no session {id}"))?;
    let mut opts = SnapshotOptions::new(format!("checkpoint: {}", s.name), Author::agent(agent));
    opts.session = Some(id);
    let snap = repo.snapshot(&opts)?;
    if let Some(c) = snap.commit {
        repo.meta.append_event("session-checkpoint", &format!("session={id} commit={c}"))?;
    }
    Ok(snap.commit)
}

/// Commits recorded during a session (checkpoints and end), oldest first.
pub fn session_commits(repo: &Repo, id: u64) -> Result<Vec<(ObjectId, crate::objects::Commit)>> {
    let s = repo.meta.session(id)?.ok_or_else(|| anyhow!("no session {id}"))?;
    let mut out = Vec::new();
    for (cid, c) in repo.log(s.end, usize::MAX)? {
        if cid == s.start {
            break;
        }
        if c.session == Some(id) {
            out.push((cid, c));
        }
    }
    out.reverse();
    Ok(out)
}

/// Changes made during a finished session, plus the file count before it.
pub fn review(repo: &Repo, id: u64) -> Result<(Vec<Change>, u64)> {
    let s = repo.meta.session(id)?.ok_or_else(|| anyhow!("no session {id}"))?;
    let end = s.end.ok_or_else(|| anyhow!("session {id} is still running"))?;
    let start_tree = repo.read_commit(&s.start)?.tree_id();
    let end_tree = repo.read_commit(&end)?.tree_id();
    Ok((diff_trees(repo, Some(start_tree), Some(end_tree))?, count_files(repo, &start_tree)?))
}

pub fn accept(repo: &mut Repo, id: u64) -> Result<()> {
    let s = repo.meta.session(id)?.ok_or_else(|| anyhow!("no session {id}"))?;
    if s.end.is_none() {
        bail!("session {id} is still running");
    }
    repo.meta.set_session_status(id, SessionStatus::Accepted)?;
    repo.meta.append_event("session-accept", &format!("session={id}"))?;
    Ok(())
}

/// Undo a session: restore its starting state (optionally only some paths).
///
/// Refuses (unless `force`) if the selected paths changed after the session
/// ended, because undo would silently discard those later edits. A three-way
/// merge that keeps later edits is planned (ARCHITECTURE.md §8.1).
pub fn undo(repo: &mut Repo, id: u64, paths: Vec<PathBuf>, force: bool) -> Result<RestoreOutcome> {
    let s = repo.meta.session(id)?.ok_or_else(|| anyhow!("no session {id}"))?;
    let end = s.end.ok_or_else(|| anyhow!("session {id} is still running"))?;
    if s.status == SessionStatus::Expired {
        bail!("session {id} expired: its starting snapshot was pruned by `ledger gc`");
    }
    if !force {
        let probe = repo.snapshot(&SnapshotOptions::probe())?;
        let end_tree = repo.read_commit(&end)?.tree_id();
        let later: Vec<Change> = diff_trees(repo, Some(end_tree), Some(probe.tree))?
            .into_iter()
            .filter(|c| paths.is_empty() || paths.iter().any(|p| c.path == *p || c.path.starts_with(p)))
            .filter(|c| c.kind != crate::diff::ChangeKind::MtimeOnly)
            .collect();
        if !later.is_empty() {
            bail!(
                "{} path(s) changed after session {id} ended (first: {}). Undo would discard those edits too. \
                 Undo specific paths, or pass --force.",
                later.len(),
                later[0].path.display()
            );
        }
    }
    let partial = !paths.is_empty();
    let out = restore(
        repo,
        &RestoreOptions {
            target: s.start,
            paths,
            message: Some(format!("undo session {id}: {}", s.name)),
            session: Some(id),
        },
    )?;
    repo.meta.set_session_status(id, if partial { SessionStatus::PartiallyUndone } else { SessionStatus::Undone })?;
    Ok(out)
}
