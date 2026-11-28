# Ledger — storage engine (prototype)

A content-addressed snapshot engine. Today it does one thing for a person: **run an AI agent on a folder, see exactly what it changed, and undo it.** The same engine is designed to grow into agent workspaces and large-scale AI data (see [`ARCHITECTURE.md`](ARCHITECTURE.md)).

Status: **M0 (format spec), M1/M2 (core, CLI, sessions), packfiles, durable writes, GC/retention, in-session checkpoints and delta compression for fine-tuned checkpoints.** Runs on Linux; should also run on macOS, which hasn't been tested yet.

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
ledger end 3                        # close a session left running (e.g. after Ctrl-C)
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
- **Three chunking profiles,** chosen by file type and size: `doc` for documents and code, `large` for video and datasets (both content-defined), and `tensor` for model weights (`*.safetensors`, `*.bin`, `*.pt`, `*.pth`, `*.ckpt`, `*.gguf`, `*.npy`): fixed 4 MiB chunks anchored at the start of the tensor data, so a fine-tune lines up with its base model.
- **Delta compression for fine-tuned checkpoints:** a tensor file's chunks are stored as XOR deltas against the matching chunks of a base file (the previous version of the same path, else a same-size tensor file), then byte-grouped and zstd-compressed. A delta is kept only if it saves at least 10%; chains are capped at 4 hops. Reads verify every base in the chain; GC keeps bases alive.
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
| Fine-tuned copy of a 256 MB checkpoint | 183.6 MB new without delta (dedup finds nothing); **112.2 MB** with delta | ✅ see below |

**With delta compression** (`bench/gen.py large`, then `bench/gen.py finetune`; the fine-tune is a new file of the same size, so it finds `model.safetensors` as its base):

| | Without delta | With delta |
|---|---|---|
| Stored for the fine-tuned 256 MB checkpoint | 183.4 MB (1.46×) | **112.2 MB (2.39×), 39% smaller** |
| Snapshot of the fine-tune | 2.0 s | 3.4 s (both encodings tried per chunk, plus decoding the base) |
| First snapshot, 1 GB (video, logs, bf16 checkpoint; nothing to delta against) | 2.4 s (before this change) | 2.6 s |
| `gc` mark with delta bases | — | 0.01 s (one 128-byte header read per live chunk ≥ 1 MiB) |
| `verify` (1.3 GB, through delta chains) | — | 1.7 s |

Restoring the fine-tune through its delta chain is byte-identical (checked by SHA-256), and the base's chunks survive `gc --keep-days 0` after the base file is deleted. Timings are noisy: other jobs shared the VM.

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
| Fine-tuned bf16 weights | 1.28× | 1.40× | — | **2.28×** (39% smaller than storing it alone; 2.39× as implemented, above) |
| Structured logs | 4.32× | 3.95× (worse) | **5.67×** | — |

What this confirms:
- **Byte grouping helps tensors and hurts text,** so a per-file-type compression policy is right.
- **Background recompaction at zstd 19** is worth about 24% on logs and nothing on weights, so it should run only on compressible data.
- **The delta transform** for fine-tuned checkpoints was worth building; it is now implemented.

## Known gaps (honest list)

- **Not implemented yet:**
  - Bao range verification;
  - encryption;
  - remote backends and sync;
  - the search index;
  - prolly-tree splitting for huge directories;
  - three-way merge for undo when files changed after a session;
  - "daily snapshot" thinning in retention (today it's a single age cutoff);
  - incremental GC marking across runs.
- **Delta compression limits:**
  - a fine-tune finds its base only by path or by identical file size, so one with a resized vocabulary, say, gets no delta unless it replaces the base at the same path;
  - chunks align on the tensor data start only for safetensors; GGUF and pickle (`.pt`, `.bin`) files align on absolute offsets, which works when base and fine-tune have headers of the same length (usual for the same architecture);
  - fixed-size chunks don't survive insertions the way content-defined ones do (rare for checkpoints);
  - a range read of a delta chunk decodes the whole chunk and its chain.
- **GC leaves some garbage** inside packs that are still more than half live (by design). Repeated GCs reclaim it as packs thin out.
- **Ctrl-C during `ledger run`** stops ledger along with the agent and leaves the session "running". `ledger end <id>` closes it. Signal forwarding is planned.
- **Racy-timestamp safety:** files written less than 2 s before a snapshot are re-read on the next snapshot instead of trusted to the cache. That's correct, but it shows up as extra rehashing right after bulk writes.
- **Platforms:**
  - Linux has been tested; macOS should build, but hasn't been run. The Mac app and the FSEvents watcher need a Mac.
  - The unreadable-file test is skipped when running as root, because root ignores permissions. This VM runs as root.
- **Attribution:** changes are attributed by session boundary. Anything that changes the folder during `ledger run` is attributed to that session, including your own edits.

## Layout

```
ARCHITECTURE.md        design (v0.2)
specs/formats.md       byte-level format spec with test vectors (frozen v1)
crates/ledger-core     engine library: id, objects, frame, chunker, delta, store, meta,
                       repo, diff, restore, session, verify, gc
crates/ledger-cli      `ledger` binary
bench/gen.py           benchmark data generator
```

Tests: `cargo test` runs 57 tests: unit, end-to-end (including delta compression) and pinned format vectors.
