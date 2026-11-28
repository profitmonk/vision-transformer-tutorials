# Ledger — storage engine (prototype)

A content-addressed snapshot engine. Today it does one thing for a person: **run an AI agent on a folder, see exactly what it changed, and undo it.** The same engine is designed to grow into agent workspaces and large-scale AI data (see [`ARCHITECTURE.md`](ARCHITECTURE.md)).

Status: **M0 (format spec), M1/M2 (core, CLI, sessions), packfiles, durable writes, GC/retention, in-session checkpoints, delta compression for fine-tuned checkpoints, verified range reads, `.ledgerignore` and optional encryption at rest. Tested on real data: see [`testing/RESULTS.md`](testing/RESULTS.md).** Runs on Linux; should also run on macOS, which hasn't been tested yet.

## Try it

```sh
cargo build --release
alias ledger=$PWD/target/release/ledger

cd ~/some-folder
ledger init                                  # start protecting this folder (store goes outside it if iCloud/Dropbox/… sync it)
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

Search what's in the folder, now or in any retained snapshot, by keywords or by meaning:

```sh
ledger index                                   # incremental; first run downloads a 130 MB model
ledger search "remove old receipts"            # hybrid: keywords + meaning
ledger search kmalloc_array --keyword-only --path drivers/ -n 20
ledger search "lighthouse meeting" --as-of HEAD~3   # as the folder was then
ledger search "config parsing" --session 4 --type rs  # only files session 4 changed
```

Other commands: `snapshot`, `status`, `log`, `show`, `diff`, `cat`, `sessions`, `verify`, `stats`, `events`, `attach`, `key`, `index`, `search`. Run `ledger --help` for the full list.

Encrypted repository (contents, names and structure are encrypted at rest):

```sh
ledger init --encrypt        # asks for a passphrase (or reads LEDGER_PASSPHRASE); prints a recovery key ONCE
ledger log                   # every command asks again, or uses LEDGER_PASSPHRASE
LEDGER_RECOVERY_KEY=… ledger key passwd   # lost the passphrase: set a new one with the recovery key
```

Another machine joins an encrypted repository through its remote; the remote holds only sealed objects plus the key file wrapped by your passphrase:

```sh
ledger remote add origin s3://bucket/ledger && ledger push    # first machine
ledger init --join s3://bucket/ledger                          # second machine: asks for the passphrase, fetches, checks out
```


Read part of a big file from a snapshot, verified against its hashes without reading the rest:

```sh
ledger cat HEAD data/episode_0001.mp4 --offset 1000000000 --length 65536 > clip.bin
```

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

## Sync between machines (push / fetch)

```
ledger remote add origin file:///mnt/nas/ledger/project     # a directory used as a bucket
ledger remote add origin s3://my-bucket/project             # S3-compatible; AWS_ENDPOINT_URL, AWS_REGION,
                                                            # AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
ledger push                 # upload main's history, then move the remote's main (never forced)
ledger fetch                # download into remotes/origin/main; the folder and main are untouched
ledger pull                 # fetch, then say whether main is ahead, behind or diverged
ledger fast-forward         # behind: move main and the folder to remotes/origin/main
ledger restore origin/main  # diverged: take the remote's files as a new snapshot (history kept)
ledger sync status          # per-object state of the running or last transfer
```

- The remote holds the same immutable packs, objects and outboards as the local store, plus one small ref per branch; no server is needed. Refs are updated by compare-and-swap: S3 conditional writes (`If-Match` / `If-None-Match`), or a lock plus atomic rename for `file://`. If someone else pushed first, `push` refuses and nothing is overwritten.
- Every received object is verified before it is stored. Transfers run in parallel (`--jobs`, default 16); a failed object is retried with backoff and reported, and a rerun skips everything that already arrived.
- `ledger gc` keeps everything `remotes/*/main` needs. Remote GC is not implemented.
- Sync refuses folders (and `file://` remotes) that iCloud, Dropbox, OneDrive or Google Drive manage, unless `--allow-cloud-folder`.
- Tested against a local S3 server: `testing/s3-local.sh` (moto, no cloud account).

## Using Ledger with iCloud, Dropbox, OneDrive or Google Drive

Ledger is designed to sit next to your sync service without interfering with it.

- **Just run `ledger init`.** If the folder is in iCloud Drive (including Desktop & Documents), Dropbox, OneDrive, Google Drive or Box, Ledger says so and keeps its store **outside the folder**, in `~/Library/Application Support/Ledger/` (on Linux `~/.local/share/ledger/`). Nothing is added to your folder, so nothing of Ledger's is ever uploaded or synced. `ledger stats` shows where the store is.
- **Two Macs, one iCloud folder:** run `ledger init` on each Mac. Each keeps its own history on its own disk. Edits made on the other Mac show up as ordinary changes when they arrive. Undo on one Mac changes the files, and iCloud delivers those changes to the other Mac like any edit.
- **Files that are "in the cloud" only** (iCloud's "Optimise Mac Storage", Dropbox/OneDrive online-only files) are never opened by Ledger, so a snapshot never downloads them. Ledger records the last version it saw; a file it has never seen downloaded isn't recorded until you download it. Ledger never treats such a file as deleted, and a restore that would replace or delete one stops and lists them. Download them first (Finder: *Download Now*), or pass `--overwrite-cloud-placeholders` if you really mean it.
- **Conflict copies** your sync service makes (`report 2.docx`, `report (conflicted copy …).docx`) are shown as ordinary new files, with a hint that they look like conflict copies. Ledger never merges or deletes them; compare them and keep what you want.
- **Restoring onto a Mac** a snapshot made on Linux: if it holds names that a Mac treats as the same (`README` and `readme`, or two Unicode spellings of `Café`), the restore stops before changing anything and lists them.
- **Finder tags and other extended attributes** are not recorded in v1. Files a restore doesn't rewrite keep theirs; files it rewrites lose them.
- **Spotlight** never indexes the store. **Time Machine** backs it up by default (so your history survives a lost disk); `ledger init --exclude-from-time-machine` opts out, or later `tmutil addexclusion <store>`.
- **Don't** keep the store inside a synced folder. `ledger init --store-inside` allows it, with a warning, and Ledger then refuses to open that store on any other computer. **Don't** use Ledger's own sync on a folder another service syncs: `push` and `fetch` refuse unless `--allow-cloud-folder`.
- **Moved the folder?** Renaming or moving it on the same disk is detected automatically. After copying it to another disk, run `ledger attach --store <store dir>` in the new location.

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
- **`.ledgerignore`** (root file, `.gitignore` syntax, including `!` negation): matching paths are never snapshotted, and **restore and undo never write or delete them**, even when an older snapshot still contains them. Ignored means "not managed by ledger", so restoring can't overwrite a build directory or a file that became ignored later. Typical: `target/`, `node_modules/`, `.venv/`, `*.log`, and optionally `.git/`. The rules file itself is always tracked.
- **Verified range reads (Bao outboards):** each multi-frame (large-profile) chunk gets a BLAKE3/Bao outboard at 16 KiB granularity (0.39% of the chunk). A byte range is verified against the chunk ID by reading only the frames that cover it and the outboard nodes on its path to the root. `Repo::read_file_range` maps a file offset through the manifests (including child manifests); `ledger cat --offset --length` uses it. Chunks without an outboard (doc profile, or written before outboards existed) are verified whole. GC deletes the outboards of dead chunks; `verify` rebuilds and compares every outboard.
- **Encryption at rest** (`ledger init --encrypt`, optional per repository): keyed BLAKE3 object IDs (equal content in two repositories has unrelated IDs), every frame and pipeline sealed with XChaCha20-Poly1305 using synthetic nonces (a keyed PRF of the exact bytes encrypted, so a nonce never repeats for different data whatever zstd or the delta encoder emits), keyed and encrypted Bao outboards so verified range reads still work frame by frame, delta compression unchanged (the XOR runs on plaintext before sealing). The random master key is wrapped by an Argon2id passphrase and a recovery key shown once; a macOS keychain backend is planned. The backend sees ciphertext, keyed IDs, object kinds, sizes and access patterns, never names, contents, structure or unkeyed hashes ([`specs/formats.md`](specs/formats.md) §10). `meta.db` (scan cache, refs, events) stays local and unencrypted.
- **Hash-chained event log** that detects tampering, and `verify`, which re-hashes every reachable object.
- **Packfiles:** objects under 1 MiB go into about 32 MiB immutable packs with a checksummed index. A damaged pack is reported, not fatal.
- **Durable writes:** objects are fsynced before the scan cache or a ref can point at them. An exclusive repository lock prevents two processes writing at once.
- **GC and retention:**
  - prune snapshots older than N days, always keeping the newest K;
  - never prune a session still under review;
  - delete unreferenced loose objects and empty packs;
  - compact packs that are less than half live (the new pack is written and synced before the old one is deleted);
  - `--dry-run` shows what would be removed.
- **Search (`ledger index`, `ledger search`; crate `ledger-index`):**
  - the index is derived data in `.ledger/index.db`, keyed by content (manifest) hash, so identical content in a thousand snapshots is indexed once; delete the file and `ledger index` rebuilds it;
  - indexing is incremental, reads content only from the object store (never the working folder, so it can't hydrate cloud placeholders), and runs without the repository lock, so it never delays a snapshot. `--index` on `snapshot`/`run` starts it as a separate background process;
  - text files (UTF-8, UTF-16, mostly-UTF-8) are split into ~1.5 KB passages with line numbers; binaries, media and files over 4 MiB are skipped. PDF/OCR/audio extractors would plug in behind the `Extractor` trait;
  - keyword search: SQLite FTS5 (contentless, Porter stemming, BM25). Semantic search: [Model2Vec](https://github.com/MinishLab/model2vec) `potion-retrieval-32M` static embeddings (MIT, 512 dims), run in pure Rust with no Python or ONNX, pinned by SHA-256 and cached outside the repository (`$LEDGER_MODEL_DIR`, default `~/.cache/ledger/models`). Vectors are stored as sign bits (Hamming prefilter) plus int8 (re-rank). Hybrid ranking fuses both by reciprocal rank;
  - results are paths in the chosen snapshot (default HEAD; `--as-of` any retained one), with filters for path prefix or glob, file type and session. `ledger gc` drops index entries for pruned content;
  - encrypted repositories are refused until the index itself can be encrypted.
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

**Verified range reads** (`cargo run --release --example range_bench -- <repo> <paths>…`). Data: `bench/gen.py large <dir> 512` (1 GB: 512 MiB video, 256 MiB logs, 256 MiB bf16 checkpoint, all large profile). The repository was on tmpfs because the VM's disk was full, so these are warm-cache numbers; the VM was shared with other jobs (load ~3 on 4 cores), so the ranges are from two runs (a third, under heavier load, was 15–30% slower across the board).

| | video (raw frames) | logs (zstd) | bf16 checkpoint (bg+zstd) |
|---|---|---|---|
| Outboard size | 2.10 MB (0.39%) | 1.05 MB (0.39%) | 1.05 MB (0.39%) |
| Random 64 KiB, unverified | 4,500–4,850 reads/s | 2,160–2,490 reads/s | 1,415–1,575 reads/s |
| Random 64 KiB, **verified** | **4,530–4,850 reads/s** (0%) | **2,180–2,250 reads/s** (0 to −10%) | **1,450–1,580 reads/s** (0%) |
| Random 64 KiB, verified, no outboard (whole chunk) | 248 reads/s | 143 reads/s | — |
| Sequential 1 MiB reads, unverified | 730–750 MB/s | 650–660 MB/s | 360–420 MB/s |
| Sequential 1 MiB reads, **verified** | **590–650 MB/s** (−14 to −19%) | **560–580 MB/s** (−12 to −15%) | **380 MB/s** (−11 to +6%) |
| Whole file, `ledger cat` (whole-chunk verification) | 1,750–1,920 MB/s | 700–730 MB/s | 480–510 MB/s |

- **Verification is nearly free for random reads.** A 64 KiB read decodes one or two 256 KiB frames (4–8× read amplification) and hashes only 64–80 KiB, so decoding dominates. Outboards make verified random reads **16–18× faster** than verifying the whole chunk.
- **Sequential reads** pay 10–20% for hashing. Small sequential requests are slower than `cat` because each one re-reads the chunk header and decodes whole frames; a streaming reader should cache headers and read whole frames.
- **Write cost: none measurable.** Multi-frame chunks are hashed once, by building the outboard (which yields the BLAKE3 root). First snapshot of the 1 GB: 1.77–1.90 s with outboards vs 1.77–1.88 s before.
- Opening the commit, tree and manifests on every `read_file_range` call costs another 0–20% for 64 KiB reads; a data loader should resolve the manifest once.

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

**Encryption overhead** (release build, `bench/gen.py`, two alternating rounds each; the VM was shared and heavily loaded, load average 15–17 on 4 cores, so treat these as rough):

| Dataset | Snapshot, plain → encrypted | Verify, plain → encrypted | Stored size |
|---|---|---|---|
| `large 384` (768 MB: video-like, logs, bf16 weights) | 8.5–9.4 s → 10.3–11.5 s (+~20%) | 1.5 s → 2.5–2.9 s | +0.02% |
| `small 20000` (79 MB in 20k files) | 3.3–3.7 s → 3.5–3.9 s (+~5%) | 1.3–1.5 s → 1.9–2.0 s | +17% (40 bytes of nonce and tag per sealed field, two per object) |

Each encrypted command also runs Argon2id once to unlock (about 0.1 s). The cost is XChaCha20-Poly1305 plus one more keyed-BLAKE3 pass per frame for the synthetic nonce.

### Sync (release build; 240 MB folder: 4,000 text files plus 3 × 64 MiB random video, 200 MB stored)

| Remote | First push | First fetch | Incremental push / fetch (1 new file) |
|---|---|---|---|
| `file://` (same disk) | 1.5 s, 140 MB/s | 1.3 s, 162 MB/s | – |
| S3 (local moto server) | 1.7 s, 120 MB/s | 1.6 s, 135 MB/s | 0.1 s each, 4 objects |

Small objects go up as two new packs, so the first push is about 30 PUTs (loose 1+ MiB chunks and their outboards) instead of 8,000. moto is a Python server; real S3 is limited by bandwidth and per-request latency instead, which the 16 parallel transfers are there to hide.

## Known gaps (honest list)

- **Not implemented yet:**
  - the macOS keychain key backend (passphrase and recovery key only), and encrypting refs and events for sync (`RepoKeys::seal_blob` exists; `meta.db` stays local plaintext);
  - merge (sync offers fast-forward, or restore of the remote state as a new snapshot), remote GC, and branches other than `main`;
  - an encrypted search index (search refuses on encrypted repositories), and PDF/OCR/audio text extraction;
  - prolly-tree splitting for huge directories;
  - three-way merge for undo when files changed after a session;
  - "daily snapshot" thinning in retention (today it's a single age cutoff);
  - incremental GC marking across runs.
- **Delta compression limits:**
  - a fine-tune finds its base only by path or by identical file size, so one with a resized vocabulary, say, gets no delta unless it replaces the base at the same path;
  - chunks align on the tensor data start only for safetensors; GGUF and pickle (`.pt`, `.bin`) files align on absolute offsets, which works when base and fine-tune have headers of the same length (usual for the same architecture);
  - fixed-size chunks don't survive insertions the way content-defined ones do (rare for checkpoints);
  - a range read of a delta chunk decodes the whole chunk and its chain.
- **Range reads:**
  - large-profile chunks stored before outboards existed don't get one when re-snapshotted (dedup skips the write). Their range reads still verify, but read the whole chunk; `verify` counts them;
  - 256 KiB frames make 64 KiB random reads decode 4–8× more than they return (open question 8 in `ARCHITECTURE.md`);
  - each call re-reads the chunk header and outboard nodes; there is no header or node cache yet;
  - outboards are one small file per chunk (4–64 KiB), not packed.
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
  - **Not recorded:** ownership, xattrs/ACLs and directory mtimes. Restore keeps the xattrs of files it doesn't rewrite; rewritten files lose them. File mtimes outside 1677–2262 are clamped, because v1 stores i64 nanoseconds.
  - **Nested `.ledger`:** a `.ledger` in a subfolder (a nested repository) is protected as ordinary data, so deleting that subfolder can be undone with its history. Only the top-level `.ledger` is excluded. Restoring over a nested repository while another ledger process is using it is not coordinated with that repository's lock.
  - **Consistency while files change:** a file overwritten in place without changing its size or timestamp tick while it is being read can be recorded with mixed content, since there is no filesystem snapshot. It stays outside the scan cache and is re-read by the next snapshot. Files that are appended to, replaced or deleted during a snapshot are retried, or keep their previous version.
- **Restore and symlinks:** restore replaces a symlinked parent with the recorded directory before writing into it, for partial restores too. But if a parent is swapped for a symlink *during* a restore, after its safety checkpoint, restore doesn't re-check it.
- **Racy-timestamp safety:** files written less than 2 s before a snapshot are re-read on the next snapshot instead of trusted to the cache. That's correct, but it shows up as extra rehashing right after bulk writes.
- **Platforms:**
  - Linux has been tested; macOS type-checks (`cargo check --target aarch64-apple-darwin`) but hasn't been run. The Mac app, the FSEvents watcher, the `SF_DATALESS` probe and the APFS filename probe need a Mac; their decision logic is tested on Linux through simulation hooks.
  - Root ignores permissions, so the permission-denied tests drop to `nobody` with `setpriv` (`crates/ledger-cli/tests/process_safety.rs`). The older in-process unreadable-file test is still skipped as root.
- **Attribution:** changes are attributed by session boundary. Anything that changes the folder during `ledger run` is attributed to that session, including your own edits.

## Layout

```
ARCHITECTURE.md        design (v0.3)
specs/formats.md       byte-level format spec with test vectors (frozen v1)
crates/ledger-core     engine library: id, objects, frame, chunker, delta, store, outboard, meta,
                       repo, diff, restore, session, verify, gc, crypto, keys, platform
                       (sync engines, placeholders, filename rules), location (external stores, registry),
                       remote (file:// and S3 remotes, ref CAS), sync (push/fetch), transfer
crates/ledger-index    search: extraction, chunking, FTS5, static embeddings, hybrid ranking
crates/ledger-cli      `ledger` binary
bench/gen.py           benchmark data generator
```

Tests: `cargo test` runs 203 tests (a few minutes on a busy 4-core VM; the encryption suite is the slowest, since it re-reads objects after every tampered byte): unit, end-to-end, delta compression, range reads, encryption, platform safety, pinned format vectors, plus adversarial suites:

- `model.rs`: randomized model-based snapshot/restore/undo, comparing contents, modes, symlinks and mtimes, including partial restores;
- `decoders.rs`: fuzzing every decoder of untrusted bytes, under an allocation guard;
- `filesystem_edges.rs` and `edge_cases.rs`: awkward names, depth, hard links, sparse files, races, special files;
- `process_safety.rs`: signals, concurrent processes, SIGKILL mid-snapshot, torn packs, unprivileged runs;
- `cli_paths.rs`: how CLI paths resolve;
- `sync.rs` and `sync_cli.rs`: two repositories syncing through `file://` (and S3 when `testing/s3-local.sh` runs them), interrupted push and fetch, concurrent pushes, corrupted remote objects, GC on both sides;
- `platform.rs` and `platform_cli.rs`: external stores (two machines sharing a synced folder, moved folders), cloud placeholders, filename collisions, xattrs, conflict copies.
- `encryption.rs` and `encryption_cli.rs`: round trips, wrong secrets, byte-by-byte tampering, a scan of the whole store for leaked names, contents and unkeyed hashes, keyed IDs across repositories, verified ranges, delta and GC on encrypted repositories; `model.rs` also runs against encrypted repositories.

The heavier variants are `#[ignore]`d: `cargo test -- --ignored` runs 200 model seeds and a 200k-entry directory.
