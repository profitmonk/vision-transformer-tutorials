# Ledger — storage engine (prototype)

A content-addressed snapshot engine. Today it does one thing for a person: **run an AI agent on a folder, see exactly what it changed, and undo it.** The same engine is designed to grow into agent workspaces and large-scale AI data (see [`ARCHITECTURE.md`](ARCHITECTURE.md)).

Status: **M0 (format spec), M1/M2 (core, CLI, sessions), packfiles, durable writes, GC/retention and in-session checkpoints.** Runs on Linux; should also run on macOS, which hasn't been tested yet.

## Try it

```sh
cargo build --release
alias ledger=$PWD/target/release/ledger

cd ~/some-folder
ledger init                                  # start protecting this folder
ledger run --name "tidy receipts" -- claude  # run any command as a session
ledger review 1                              # what did it change?
ledger undo 1                                # put everything back (verified)
ledger undo 1 receipts/                      # …or only some paths
ledger accept 1                              # …or keep the changes
```

While a session runs, Ledger watches the folder and takes a **checkpoint** once files have been quiet for 2 s (at most every 10 s while busy). You can then rewind to the moment before an agent's mistake instead of all the way to the start:

```sh
ledger review 1             # lists the checkpoints
ledger restore k_hmce4prr   # keep the good steps, drop the bad one
```

Housekeeping:

```sh
ledger gc                           # delete unreferenced data, keep all history
ledger gc --keep-days 30            # also prune snapshots older than 30 days
ledger gc --keep-days 30 --dry-run  # show what would go
ledger end 3                        # close a session left running (e.g. if ledger was killed)
```

Other commands: `snapshot`, `status`, `log`, `show`, `diff`, `cat`, `sessions`, `verify`, `stats`, `events`. Run `ledger --help` for the full list.

Example session review:

```
43 files changed: 1 added, 41 modified, 1 renamed   (+8 B / −0 B)
  ⚠  bulk rewrite: 41 files overwritten (95% of files)
  ⚠  file emptied: docs/plan.md (308894 bytes → 0)
  A  SUMMARY.md
  M  docs/plan.md   (308894 → 0 bytes)
  R  src/main.rs -> src/app.rs
  …
Keep:  ledger accept 1
Undo:  ledger undo 1    (or: ledger undo 1 <paths>…)
```

## What's implemented

- **Content-defined chunking** (FastCDC), with chunks named by their BLAKE3 hash, so identical chunks are stored only once.
- **Frame-based chunk format** whose frames decode independently, for random-access reads.
- **Compression pipeline:** zstd, plus byte grouping for tensors. Compression is skipped when it doesn't pay.
- **Two chunking profiles:** `doc` for documents and code, `large` for video, checkpoints and datasets, chosen by file type and size.
- **Deterministic CBOR objects:** manifest, tree and commit. Huge files get a tree of manifests.
- **Incremental snapshots:** a scan cache skips unchanged files and guards against edits made within the same timestamp tick ("racy git"). Hashing runs in parallel.
- **Safe failure handling:** files that can't be read keep their previous version and are never recorded as deleted. Files changing while being read are retried.
- **Diff that skips identical subtrees,** with rename detection and destructive-change flags: bulk delete, bulk rewrite, folder deleted, file emptied.
- **Restore:**
  - takes a checkpoint first;
  - writes through temp files and atomic renames;
  - restores permissions and modification times;
  - can restore selected paths only;
  - verifies the result against the target;
  - records itself as a new commit, so it can be undone.
- **Sessions:** `run`, then `review`, then `accept` or `undo`. Undo refuses if files changed after the session ended, unless forced.
- **Hash-chained event log** that detects tampering, and `verify`, which re-hashes every reachable object.
- **Packfiles:** objects under 1 MiB go into about 32 MiB immutable packs with a checksummed index. A damaged pack is reported, not fatal.
- **Durable writes:** objects are fsynced before the scan cache or a ref can point at them. An exclusive repository lock prevents two processes writing at once.
- **GC and retention:**
  - prune snapshots older than N days, always keeping the newest K;
  - never prune a session still under review;
  - delete unreferenced loose objects and empty packs;
  - compact packs that are less than half live (the new pack is written and synced before the old one is deleted);
  - `--dry-run` shows what would be removed.
- **Checkpoints during a session:** triggered by file-change events (inotify on Linux, FSEvents on macOS via `notify`), falling back to polling every 30 s. The lock is released while the agent runs, so other `ledger` commands still work.

## Benchmarks (this cloud VM: 4 cores, Linux, release build)

Synthetic data from [`bench/gen.py`](bench/gen.py). Real data will differ.

| Test | Result | Target (ARCHITECTURE.md) |
|---|---|---|
| First snapshot, 100k small files (193 MB) | 6.3 s | — |
| Re-snapshot, 100k files, nothing changed | **0.52 s** | < 1 s ✅ |
| Re-snapshot, 100k files, 10 changed | **0.52 s**, 10 new chunks | < 1 s ✅ |
| First snapshot, 1 GB (video, logs, bf16 checkpoint) | 2.4 s (~440 MB/s) | — |
| Append 1 MB to a 512 MB video | 1 new chunk, 154 reused | ✅ dedup works |
| Fine-tuned copy of a 256 MB checkpoint | 183.6 MB new (dedup finds nothing) | expected; see delta below |

**With packfiles** (same 100k-file dataset, after 7 snapshots):

| | Before packfiles | With packfiles |
|---|---|---|
| Disk used by `.ledger` after the first snapshot | 823 MB | **~100 MB** |
| First snapshot, 100k files | 6.3 s | **3.2 s** |
| Re-snapshot, 10 changed | 0.52 s | 0.61 s (includes fsync) |
| 7 snapshots of 193 MB, disk used | — | 105.7 MB (12.8× vs full copies) |
| `gc --keep-days 0 --keep-min 2` | — | 0.7 s, pruned 5 snapshots |
| `verify` (re-hash all 193 MB) | — | 3.4 s |

Compression probe (`cargo run --release --example codec_probe -- <file> [base]`):

| Data | zstd(3) | byte_group(2)+zstd(3) | zstd(19) | XOR delta vs base + bg + zstd |
|---|---|---|---|---|
| bf16 weights (synthetic) | 1.28× | **1.40×** | 1.28× | — |
| Fine-tuned bf16 weights | 1.28× | 1.40× | — | **2.28×** (39% smaller than storing it alone) |
| Structured logs | 4.32× | 3.95× (worse) | **5.67×** | — |

What this confirms:
- **Byte grouping helps tensors and hurts text,** so a per-file-type compression policy is right.
- **Background recompaction at zstd 19** is worth about 24% on logs and nothing on weights, so it should run only on compressible data.
- **The delta transform** for fine-tuned checkpoints is worth building.

## Known gaps (honest list)

- **Not implemented yet:**
  - the `delta` transform for fine-tuned checkpoints (next);
  - Bao range verification;
  - encryption;
  - remote backends and sync;
  - the search index;
  - prolly-tree splitting for huge directories;
  - three-way merge for undo when files changed after a session;
  - "daily snapshot" thinning in retention (today it's a single age cutoff);
  - incremental GC marking across runs.
- **GC leaves some garbage** inside packs that are still more than half live (by design). Repeated GCs reclaim it as packs thin out.
- **Signals during `ledger run`:** Ctrl-C, `kill` (SIGTERM) and terminal hangup now reach the agent, and ledger still takes the end snapshot and shows the review. Signals from the terminal already reach the agent through its process group, so ledger doesn't forward them again (agents treat a second Ctrl-C as "quit now"); signals sent to ledger alone are forwarded. If ledger itself is killed with SIGKILL, the session stays "running" and `ledger end <id>` closes it.
- **Damaged packs:**
  - `verify` fails if any pack is damaged, but still checks every snapshot and says whether they are intact without it. A pack torn by a crash before it was synced holds nothing a snapshot refers to.
  - Damaged packs are never deleted automatically; remove the file once `verify` says the snapshots are intact.
  - If the damaged pack held the latest commit, `log` and `HEAD~N` can't walk past it, because history is a chain of commits. New snapshots still work and store the lost content again. Older snapshots can still be restored or `cat` by full id (ids are in `ledger events`). `gc` refuses to run until then. Recovering the chain from the event log is not implemented.
- **What a snapshot records, and what it doesn't:**
  - **Hard links** are not preserved: each name is stored as its own file, and restore writes separate files. No content is lost, and restoring one name never writes through to another.
  - **Sparse files** restore with their holes written out as zeros.
  - **FIFOs, sockets and devices** are not recorded, and restore leaves them alone.
  - **Not recorded:** ownership, xattrs/ACLs and directory mtimes. File mtimes outside 1677–2262 are clamped, because v1 stores i64 nanoseconds.
  - **Nested `.ledger`:** a `.ledger` in a subfolder (a nested repository) is protected as ordinary data, so deleting that subfolder can be undone with its history. Only the top-level `.ledger` is excluded. Restoring over a nested repository while another ledger process is using it is not coordinated with that repository's lock.
  - **Consistency while files change:** a file overwritten in place without changing its size or timestamp tick while it is being read can be recorded with mixed content, since there is no filesystem snapshot. It stays outside the scan cache and is re-read by the next snapshot. Files that are appended to, replaced or deleted during a snapshot are retried, or keep their previous version.
- **Restore and symlinks:** restore replaces a symlinked parent with the recorded directory before writing into it, for partial restores too. But if a parent is swapped for a symlink *during* a restore, after its safety checkpoint, restore doesn't re-check it.
- **Racy-timestamp safety:** files written less than 2 s before a snapshot are re-read on the next snapshot instead of trusted to the cache. That's correct, but it shows up as extra rehashing right after bulk writes.
- **Platforms:**
  - Linux has been tested; macOS should build, but hasn't been run. The Mac app and the FSEvents watcher need a Mac.
  - Root ignores permissions, so the permission-denied tests drop to `nobody` with `setpriv` (`crates/ledger-cli/tests/process_safety.rs`). The older in-process unreadable-file test is still skipped as root.
- **Attribution:** changes are attributed by session boundary. Anything that changes the folder during `ledger run` is attributed to that session, including your own edits.

## Layout

```
ARCHITECTURE.md        design (v0.2)
specs/formats.md       byte-level format spec with test vectors (frozen v1)
crates/ledger-core     engine library: id, objects, frame, chunker, store, meta, repo,
                       diff, restore, session, verify, gc
crates/ledger-cli      `ledger` binary
bench/gen.py           benchmark data generator
```

Tests: `cargo test` runs 74 tests in about 30 s: unit, end-to-end, pinned format vectors, plus adversarial suites:

- `model.rs`: randomized model-based snapshot/restore/undo, comparing contents, modes, symlinks and mtimes, including partial restores;
- `decoders.rs`: fuzzing every decoder of untrusted bytes, under an allocation guard;
- `filesystem_edges.rs` and `edge_cases.rs`: awkward names, depth, hard links, sparse files, races, special files;
- `process_safety.rs`: signals, concurrent processes, SIGKILL mid-snapshot, torn packs, unprivileged runs;
- `cli_paths.rs`: how CLI paths resolve.

The heavier variants are `#[ignore]`d: `cargo test -- --ignored` runs 200 model seeds and a 200k-entry directory.
