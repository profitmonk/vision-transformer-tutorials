//! Parallel transfers with per-object state, retry and backoff
//! (SYNC-4, SYNC-5, SYNC-7; ARCHITECTURE.md §11).
//!
//! A [`Pool`] runs jobs on its own threads (not rayon's: they block on
//! network I/O). A job that fails is re-queued with exponential backoff and
//! its objects show `retrying(reason)`; the worker moves on to other jobs, so
//! one bad object never holds up the rest. After the last attempt the job is
//! `failed(reason)` and the caller decides (push and fetch then refuse to
//! move any ref). Every object's state is in a [`Status`], which is written
//! to a file that `ledger sync status` reads while the transfer runs.

use anyhow::Result;
use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObjState {
    Queued,
    Transferring,
    Retrying { attempt: u32, reason: String },
    Failed(String),
    Done,
    /// Already present at the destination: nothing sent.
    Present,
}

impl ObjState {
    fn label(&self) -> &'static str {
        match self {
            ObjState::Queued => "queued",
            ObjState::Transferring => "transferring",
            ObjState::Retrying { .. } => "retrying",
            ObjState::Failed(_) => "failed",
            ObjState::Done => "done",
            ObjState::Present => "present",
        }
    }
}

#[derive(Default)]
struct StatusInner {
    /// Objects not yet finished (queued, transferring, retrying, failed).
    open: BTreeMap<String, ObjState>,
    done: u64,
    present: u64,
    bytes: u64,
    phase: String,
}

/// Per-object transfer state, shared by the workers.
pub struct Status {
    pub operation: String,
    started: Instant,
    inner: Mutex<StatusInner>,
    file: Option<PathBuf>,
    /// Print a progress line to stderr about once a second.
    progress: bool,
}

/// A snapshot of [`Status`] counts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub queued: u64,
    pub transferring: u64,
    pub retrying: u64,
    pub failed: u64,
    pub done: u64,
    pub present: u64,
    pub bytes: u64,
}

impl Status {
    pub fn new(operation: impl Into<String>, file: Option<PathBuf>) -> Self {
        Self { operation: operation.into(), started: Instant::now(), inner: Mutex::default(), file, progress: false }
    }

    pub fn with_progress(mut self, on: bool) -> Self {
        self.progress = on;
        self
    }

    pub fn set_phase(&self, phase: &str) {
        self.inner.lock().unwrap().phase = phase.into();
        self.write_file(false);
    }

    pub fn set(&self, name: &str, st: ObjState) {
        let mut i = self.inner.lock().unwrap();
        match st {
            ObjState::Done => {
                i.open.remove(name);
                i.done += 1;
            }
            ObjState::Present => {
                i.open.remove(name);
                i.present += 1;
            }
            other => {
                i.open.insert(name.to_string(), other);
            }
        }
    }

    /// An object reported done is being transferred again (it failed a
    /// check after its batch finished).
    pub fn reopen(&self, name: &str) {
        let mut i = self.inner.lock().unwrap();
        i.done = i.done.saturating_sub(1);
        i.open.insert(name.to_string(), ObjState::Queued);
    }

    pub fn add_bytes(&self, n: u64) {
        self.inner.lock().unwrap().bytes += n;
    }

    pub fn counts(&self) -> Counts {
        let i = self.inner.lock().unwrap();
        let mut c = Counts { done: i.done, present: i.present, bytes: i.bytes, ..Default::default() };
        for s in i.open.values() {
            match s {
                ObjState::Queued => c.queued += 1,
                ObjState::Transferring => c.transferring += 1,
                ObjState::Retrying { .. } => c.retrying += 1,
                ObjState::Failed(_) => c.failed += 1,
                _ => {}
            }
        }
        c
    }

    /// Objects that failed for good, with the reason.
    pub fn failures(&self) -> Vec<(String, String)> {
        let i = self.inner.lock().unwrap();
        i.open
            .iter()
            .filter_map(|(k, s)| match s {
                ObjState::Failed(r) => Some((k.clone(), r.clone())),
                _ => None,
            })
            .collect()
    }

    pub fn state_of(&self, name: &str) -> Option<ObjState> {
        self.inner.lock().unwrap().open.get(name).cloned()
    }

    /// One-line progress summary.
    pub fn line(&self) -> String {
        let c = self.counts();
        let phase = self.inner.lock().unwrap().phase.clone();
        let secs = self.started.elapsed().as_secs_f64().max(1e-3);
        format!(
            "{} [{phase}]: {} done, {} already there, {} transferring, {} queued, {} retrying, {} failed; {:.1} MB at {:.1} MB/s",
            self.operation,
            c.done,
            c.present,
            c.transferring,
            c.queued,
            c.retrying,
            c.failed,
            c.bytes as f64 / 1e6,
            c.bytes as f64 / 1e6 / secs
        )
    }

    /// Render the status file: a summary, then one line per unfinished object.
    pub fn render(&self, state: &str) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "operation\t{}", self.operation);
        let _ = writeln!(s, "state\t{state}");
        let _ = writeln!(s, "updated\t{}", crate::meta::now());
        let _ = writeln!(s, "summary\t{}", self.line());
        let i = self.inner.lock().unwrap();
        for (k, st) in &i.open {
            let reason = match st {
                ObjState::Retrying { attempt, reason } => format!("attempt {attempt}: {reason}"),
                ObjState::Failed(r) => r.clone(),
                _ => String::new(),
            };
            let _ = writeln!(s, "{}\t{k}\t{reason}", st.label());
        }
        s
    }

    /// Best effort: status is advisory and must never fail a transfer.
    pub fn write_file(&self, finished: bool) {
        self.write_state(if finished { "finished" } else { "running" });
    }

    pub fn write_state(&self, state: &str) {
        if let Some(p) = &self.file {
            let tmp = p.with_extension("tmp");
            if std::fs::write(&tmp, self.render(state)).is_ok() {
                let _ = std::fs::rename(&tmp, p);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct RetryPolicy {
    pub attempts: u32,
    pub base: Duration,
    pub max: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self { attempts: 5, base: Duration::from_millis(200), max: Duration::from_secs(10) }
    }
}

impl RetryPolicy {
    pub fn delay(&self, attempt: u32) -> Duration {
        self.base.saturating_mul(1 << attempt.min(16)).min(self.max)
    }

    /// Run `f` with retries on the calling thread (for the few sequential
    /// steps, such as reading a ref or walking commits).
    pub fn run<T>(&self, mut f: impl FnMut() -> Result<T>) -> Result<T> {
        let mut attempt = 0;
        loop {
            match f() {
                Ok(v) => return Ok(v),
                Err(e) if attempt + 1 >= self.attempts => return Err(e),
                Err(_) => {
                    std::thread::sleep(self.delay(attempt));
                    attempt += 1;
                }
            }
        }
    }
}

/// What a job did.
pub enum JobDone {
    /// Sent or received this many bytes.
    Transferred(u64),
    /// Nothing to do: the destination already had it.
    Present,
}

pub type JobFn<'a> = Box<dyn Fn() -> Result<JobDone> + Send + Sync + 'a>;

pub struct Job<'a> {
    /// The objects this job moves (one, or several for a coalesced range).
    pub names: Vec<String>,
    pub run: JobFn<'a>,
    /// Holds a large buffer (a pack): limited by [`Pool::submit_heavy`].
    heavy: bool,
}

impl<'a> Job<'a> {
    pub fn new(names: Vec<String>, run: impl Fn() -> Result<JobDone> + Send + Sync + 'a) -> Self {
        Self { names, run: Box::new(run), heavy: false }
    }
}

struct Queued<'a> {
    job: Job<'a>,
    attempt: u32,
    not_before: Instant,
}

struct PoolState<'a> {
    queue: VecDeque<Queued<'a>>,
    running: usize,
    heavy: usize,
    closed: bool,
}

pub struct Pool<'a> {
    state: Mutex<PoolState<'a>>,
    cv: Condvar,
    status: &'a Status,
    policy: RetryPolicy,
    max_heavy: usize,
}

impl<'a> Pool<'a> {
    /// Run `f` with a pool of `threads` workers; returns once `f` has
    /// returned and every submitted job has finished (done or failed).
    pub fn scope<R>(threads: usize, status: &'a Status, policy: RetryPolicy, f: impl FnOnce(&Pool<'a>) -> R) -> R {
        let pool = Pool {
            state: Mutex::new(PoolState { queue: VecDeque::new(), running: 0, heavy: 0, closed: false }),
            cv: Condvar::new(),
            status,
            policy,
            max_heavy: threads.max(2),
        };
        let stop_ticker = AtomicBool::new(false);
        std::thread::scope(|s| {
            for _ in 0..threads.max(1) {
                s.spawn(|| pool.work());
            }
            // Status file refresher.
            s.spawn(|| {
                let mut ticks = 0u32;
                while !stop_ticker.load(Ordering::Relaxed) {
                    status.write_file(false);
                    ticks += 1;
                    if status.progress && ticks.is_multiple_of(2) {
                        eprintln!("{}", status.line());
                    }
                    for _ in 0..10 {
                        if stop_ticker.load(Ordering::Relaxed) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
            });
            // Close the pool even if `f` panics, or the workers never exit.
            struct Closer<'p, 'a>(&'p Pool<'a>);
            impl Drop for Closer<'_, '_> {
                fn drop(&mut self) {
                    self.0.state.lock().unwrap().closed = true;
                    self.0.cv.notify_all();
                }
            }
            let r = {
                let _c = Closer(&pool);
                f(&pool)
            };
            // Wait for the queue to drain, then stop the ticker.
            let mut st = pool.state.lock().unwrap();
            while !(st.queue.is_empty() && st.running == 0) {
                st = pool.cv.wait(st).unwrap();
            }
            drop(st);
            stop_ticker.store(true, Ordering::Relaxed);
            r
        })
    }

    /// Wait until every job submitted so far has finished (done or failed).
    pub fn wait_idle(&self) {
        let mut st = self.state.lock().unwrap();
        while !(st.queue.is_empty() && st.running == 0) {
            st = self.cv.wait(st).unwrap();
        }
    }

    pub fn submit(&self, job: Job<'a>) {
        for n in &job.names {
            self.status.set(n, ObjState::Queued);
        }
        let mut st = self.state.lock().unwrap();
        st.queue.push_back(Queued { job, attempt: 0, not_before: Instant::now() });
        drop(st);
        self.cv.notify_one();
    }

    /// Submit a job holding a large buffer. Blocks while too many such jobs
    /// are queued or running, so a producer can't outrun the uploads and
    /// buffer a whole push in memory.
    pub fn submit_heavy(&self, mut job: Job<'a>) {
        job.heavy = true;
        let mut st = self.state.lock().unwrap();
        while st.heavy >= self.max_heavy {
            st = self.cv.wait(st).unwrap();
        }
        st.heavy += 1;
        drop(st);
        self.submit(job);
    }

    fn work(&self) {
        let mut st = self.state.lock().unwrap();
        loop {
            let now = Instant::now();
            if let Some(pos) = st.queue.iter().position(|q| q.not_before <= now) {
                let q = st.queue.remove(pos).unwrap();
                st.running += 1;
                drop(st);
                let requeue = self.run_one(q);
                st = self.state.lock().unwrap();
                st.running -= 1;
                if let Some(q) = requeue {
                    st.queue.push_back(q);
                }
                self.cv.notify_all();
                continue;
            }
            if st.closed && st.queue.is_empty() && st.running == 0 {
                self.cv.notify_all();
                return;
            }
            let wait = st.queue.iter().map(|q| q.not_before.saturating_duration_since(now)).min().unwrap_or(Duration::from_millis(100));
            st = self.cv.wait_timeout(st, wait.max(Duration::from_millis(1))).unwrap().0;
        }
    }

    /// Run a job once. Returns it if it should be retried.
    fn run_one(&self, mut q: Queued<'a>) -> Option<Queued<'a>> {
        for n in &q.job.names {
            self.status.set(n, ObjState::Transferring);
        }
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (q.job.run)()))
            .unwrap_or_else(|_| Err(anyhow::anyhow!("transfer job panicked")));
        match r {
            Ok(done) => {
                let st = match done {
                    JobDone::Transferred(b) => {
                        self.status.add_bytes(b);
                        ObjState::Done
                    }
                    JobDone::Present => ObjState::Present,
                };
                for n in &q.job.names {
                    self.status.set(n, st.clone());
                }
                self.release_heavy(&q.job);
                None
            }
            Err(e) => {
                let reason = format!("{e:#}");
                q.attempt += 1;
                if q.attempt >= self.policy.attempts {
                    for n in &q.job.names {
                        self.status.set(n, ObjState::Failed(reason.clone()));
                    }
                    self.release_heavy(&q.job);
                    None
                } else {
                    for n in &q.job.names {
                        self.status.set(n, ObjState::Retrying { attempt: q.attempt, reason: reason.clone() });
                    }
                    q.not_before = Instant::now() + self.policy.delay(q.attempt - 1);
                    Some(q)
                }
            }
        }
    }

    fn release_heavy(&self, job: &Job<'a>) {
        if job.heavy {
            self.state.lock().unwrap().heavy -= 1;
            self.cv.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn failing_job_is_retried_and_does_not_block_others() {
        let status = Status::new("test", None);
        let flaky = AtomicU32::new(0);
        let policy = RetryPolicy { attempts: 3, base: Duration::from_millis(5), max: Duration::from_millis(20) };
        Pool::scope(4, &status, policy, |pool| {
            pool.submit(Job::new(vec!["bad".into()], || anyhow::bail!("disk on fire")));
            pool.submit(Job::new(vec!["flaky".into()], || {
                if flaky.fetch_add(1, Ordering::SeqCst) < 1 {
                    anyhow::bail!("timeout")
                }
                Ok(JobDone::Transferred(10))
            }));
            for i in 0..50 {
                pool.submit(Job::new(vec![format!("ok{i}")], || Ok(JobDone::Transferred(1))));
            }
            pool.submit(Job::new(vec!["there".into()], || Ok(JobDone::Present)));
        });
        let c = status.counts();
        assert_eq!((c.done, c.present, c.failed, c.bytes), (51, 1, 1, 60));
        assert_eq!(status.failures(), vec![("bad".to_string(), "disk on fire".to_string())]);
        assert!(status.render("finished").contains("failed\tbad\tdisk on fire"));
    }
}
