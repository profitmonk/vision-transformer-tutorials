# Ledger — storage engine (prototype)

A content-addressed snapshot engine. Today it does one thing for a person: **run an AI agent on a folder, see exactly what it changed, and undo it.** The same engine is designed to grow into agent workspaces and large-scale AI data (see [`ARCHITECTURE.md`](ARCHITECTURE.md)).

Status: **M0 (format spec) and M1/M2 (core, CLI, sessions) prototype**, running on Linux, and in principle on macOS, which hasn't been tested yet.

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

Other commands: `snapshot`, `status`, `log`, `show`, `diff`, `restore`, `cat`, `sessions`, `verify`, `stats`, `events`. Run `ledger --help` for the full list.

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

- **Packfiles are the top priority.** 100k small files take 80.5 MB of objects but 812 MB on disk, because every tiny object uses a full filesystem block. Packing (ARCHITECTURE.md §5.1) fixes this.
- **Durability:** objects aren't fsynced individually yet (the SQLite metadata is, with `synchronous=FULL`). A crash during a snapshot could leave a ref pointing at objects that never reached the disk. Planned fix: a batched sync before the ref update.
- **Not implemented yet:**
  - Bao range verification;
  - encryption;
  - garbage collection and retention;
  - remote backends and sync;
  - the search index;
  - the `delta` transform;
  - prolly-tree splitting for huge directories;
  - three-way merge for undo when files changed after a session;
  - checkpoints during a session (only start and end snapshots for now).
- **Platforms:**
  - Linux has been tested; macOS should build, but hasn't been run. The Mac app and the FSEvents watcher need a Mac.
  - The unreadable-file test is skipped when running as root, because root ignores permissions. This VM runs as root.
- **Attribution:** changes are attributed by session boundary. Anything that changes the folder during `ledger run` is attributed to that session, including your own edits.

## Layout

```
ARCHITECTURE.md        design (v0.2)
specs/formats.md       byte-level format spec with test vectors (frozen v1)
crates/ledger-core     engine library: id, objects, frame, chunker, store, meta, repo,
                       diff, restore, session, verify
crates/ledger-cli      `ledger` binary
bench/gen.py           benchmark data generator
```

Tests: `cargo test` runs 34 tests: unit, end-to-end and pinned format vectors.
