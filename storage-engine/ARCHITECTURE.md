# Storage Engine — Architecture

Status: **Draft v0.3** · Working name: **Ledger** (engine and first product)

> **v0.3 changes:** first prototype built (see `README.md`). The byte-level contract is now `specs/formats.md`.
> - Chunk IDs are plain BLAKE3 with no kind byte, so Bao verification works (§3.1).
> - CBOR objects are positional arrays (§3.2).
> - Prototype findings and reprioritization are in §19.

> **v0.2 changes:** heavy-data review. Verifiable range reads with BLAKE3 tree hashing (§3.1). Chunks become sequences of independently compressed and encrypted frames (§4.1). A full compression architecture (§5.4). Location hints instead of a global location table (§5.1). The data plane never touches the metadata database (§6). Scoped dedup index (§5.5). GC at scale (§13). Integrity and provenance without a blockchain (§9.1).

This document defines the core engine shared by three products:

| Product | What it is | Engine features it needs |
|---|---|---|
| **2B: Change ledger** (first) | Snapshot folders before an AI agent session, show every change as a diff, undo the whole session in one click | Local chunk store, snapshots, diff, restore, session log |
| **2A: Agent filesystem API** (later) | Forkable, audited workspaces for agents in any sandbox, reachable over MCP and an SDK | Remote backends, sync, forks, scoped tokens |
| **Part 1: Physical-AI data layer** (later) | Version robot and video datasets, search them by content, stream the subset you need to GPUs on any cloud | Large-chunk profile, cache tiers, streaming reader, placement |

The rule: **design every format and interface for petabyte-scale data, but build only what the current product needs.** Formats are hard to change later; implementations are easy to change.

---

## 1. Design principles

1. **Content-addressed and immutable.** Every stored object is named by the hash of its content and never modified. Mutation happens only by moving a *ref* (a named pointer) from one root hash to another.
2. **Snapshots are free.** A snapshot is one root hash. Forking means copying a pointer. Cost does not grow with data size.
3. **Every change is attributed.** Each commit records who or what made it (person, device, agent, session), when, and why.
4. **Nothing blocks everything.** Transfers are per-chunk, parallel and resumable. One bad file is isolated and reported; it never stalls the queue. (This directly fixes the stuck-sync failure that motivated the project.)
5. **Always say why.** Every pending, failed or skipped item has a machine-readable state and a human-readable reason.
6. **Backends are dumb.** Object storage only needs `put / get / get_range / exists / list / delete`. All intelligence lives in the engine, so any S3-compatible bucket works.
7. **Derived data is keyed by content.** Extracted text, embeddings and thumbnails are keyed by content hash, so identical content is never processed twice.
8. **Local-first.** Each device holds a complete metadata store and works offline; servers are peers with more storage, not authorities.
9. **Undo is itself undoable.** Restore creates a new commit; history is never rewritten by normal operations.

---

## 2. System overview

```
┌────────────────────────────────────────────────────────────────────┐
│ ACCESS     CLI · Mac app (Swift) · MCP server · SDK (Rust/Python)  │
│            mount (FUSE / NFS / macOS File Provider) · S3 gateway   │
│            streaming dataset reader                                │
├────────────────────────────────────────────────────────────────────┤
│ POLICY     scoped capability tokens · guardrails · approvals       │
├────────────────────────────────────────────────────────────────────┤
│ LEDGER     commits (DAG) · refs/branches · sessions · hash-chained │
│            signed event log                                        │
├────────────────────────────────────────────────────────────────────┤
│ INDEX      text extraction · embeddings · metadata · search        │
│            (async, keyed by content hash)                          │
├────────────────────────────────────────────────────────────────────┤
│ TREES      file manifests (chunk lists) · directory trees          │
├────────────────────────────────────────────────────────────────────┤
│ CHUNKS     content-defined chunking · BLAKE3 · zstd · encryption   │
│            packfiles                                               │
├────────────────────────────────────────────────────────────────────┤
│ BACKENDS   local disk · S3/R2/Tigris/B2/GCS · cache tiers (later)  │
└────────────────────────────────────────────────────────────────────┘
   METADATA STORE (refs, log, sessions, scan cache, index state):
   SQLite per device → Postgres for hosted service → distributed KV at scale
   TRANSFER: have/want negotiation, parallel, resumable, on-demand fetch
```

---

## 3. Data model

All objects are immutable and addressed by an **Object ID**.

| Object | Contents | Notes |
|---|---|---|
| **Chunk** | A byte range of file data, compressed and optionally encrypted | Leaf of everything |
| **Manifest** | Ordered list of `(chunk_id, length)` for one file's content | Large files use a tree of manifests (§5.3) |
| **Tree** | Sorted directory entries: name → (type, mode, size, object_id, metadata) | A directory; root tree = whole snapshot |
| **Commit** | Root tree, parents, author, session, timestamp, message, signature | A snapshot in history |

Mutable state, kept only in the metadata store:

| Record | Contents |
|---|---|
| **Ref** | Name → commit ID (e.g. `workspaces/docs/main`, `sessions/482`). Updated by atomic compare-and-swap |
| **Session** | ID, actor (agent name, version, command), start commit, end commit, status, policy |
| **Event** | Append-only, hash-chained log entry for every ref move, restore, approval and policy decision |
| **Scan cache** | Path → (inode, size, mtime, ctime, manifest_id), used to avoid rehashing unchanged files (like Git's index) |

### 3.1 Object IDs

- Algorithm: **BLAKE3-256**. It's fast, parallelizable and has a keyed mode.
- Encoded form: `<type-prefix>_<base32-lowercase hash>`, e.g. `c_…` chunk, `m_…` manifest, `t_…` tree, `k_…` commit.
- **Unencrypted repositories:**
  - **Chunks:** `id = BLAKE3(plaintext)`, with no type byte. Bao outboards verify ranges against the *standard* BLAKE3 root, so a domain prefix would break range verification. (Found while building the prototype; fixed in v0.3.)
  - **Structured objects:** `id = BLAKE3(type_byte ‖ encoding)`.
  - Chunks and objects can't be confused, because the type is carried in the ID prefix and storage key.
- **Encrypted repositories:** `id = BLAKE3-keyed(repo_id_key, plaintext)`, using the same no-prefix rule for chunks. Dedup works within a repository, but IDs reveal nothing to the storage provider or to other repositories (§9). Keyed Bao works: `outboard.rs` builds and verifies outboards in BLAKE3 keyed mode through `blake3::hazmat` (same tree shape, keyed IV), and the outboard nodes are additionally encrypted at rest (`specs/formats.md` §11.5).
- The hash covers the **plaintext before compression**, so changing compression settings never changes identity. Cold data can be recompressed harder later, or a better codec adopted, without touching a single manifest.
- **Verifiable range reads.** BLAKE3 is internally a Merkle tree over 1 KiB blocks. For large-profile chunks the engine stores a **Bao outboard** (the interior tree hashes, about 6% of chunk size at 1 KiB granularity, or about 0.4% at 16 KiB granularity) next to the chunk. A reader fetching any byte range of a 16 MiB chunk can then verify those bytes against the chunk ID **without downloading the whole chunk**. Training data loaders and lazy mounts depend on this. It is the one hashing decision that cannot be retrofitted cheaply, so it is in v1.

### 3.2 Serialization

- Manifests, trees and commits use **deterministic CBOR** encoded as **positional arrays, never maps**. There is then no key-ordering rule to get wrong, the encoding is more compact, and shortest-form integers plus definite lengths make it canonical. The same logical object always produces the same bytes and hence the same ID. Exact layouts are in `specs/formats.md`.
- Every object starts with a 1-byte **format version**. Readers reject versions they don't know rather than guessing.

---

## 4. Object formats (v1)

### 4.1 Stored chunk: header, frame table, frames

A chunk is stored as a sequence of **independently decodable frames**. A reader can fetch, decrypt, decompress and verify any frame without touching the rest of the chunk. Without this, a 16 MiB compressed chunk would have to be fully downloaded and decompressed to read 64 KiB from its middle.

```
header
  magic          4 B    "LGC2"
  version        1 B
  flags          1 B    bit0 encrypted, bit1 has_outboard
  frame_size     u32    plaintext bytes per frame (last frame may be shorter)
                        doc profile: frame = whole chunk; large profile: 256 KiB
  raw_len        u64    total plaintext length
  pipeline       var    codec chain, applied in order (see §5.4), e.g.
                        [byte_group(2), zstd(level 3, dict d_…)]
  frame_count    u32
frame table      frame_count × (stored_offset u64, stored_len u32)
frames           each = [transforms → entropy codec](plaintext slice)
                        then, if encrypted, XChaCha20-Poly1305 per frame
                        (synthetic nonce = keyed PRF of the frame's AAD and bytes,
                        stored with the frame; tag per frame; pipeline sealed too)
```

- The **pipeline is a list, not a single codec byte**, so new transforms (§5.4) never need a format change.
- **Per-frame encryption**, not per-chunk, so encrypted data still supports random access.
- The Bao outboard (§3.1) is stored alongside as `<loose key of the chunk>.obao` (`specs/formats.md` §9). The prototype does **not** set the `has_outboard` flag: frames are immutable, so chunks written before outboards could never carry it, and readers must probe for the outboard anyway. The outboard's presence is the only signal, and a missing one only costs speed (the reader verifies the whole chunk).
- Compression is skipped (`pipeline = []`) when a sample of the chunk shows it would save less than about 5%: already-compressed video, JPEG, zip.

### 4.2 Manifest

```
{ v: 1,
  size: u64,                      // total file length
  profile: "doc" | "large" | …,   // chunking profile used (§5)
  chunks: [ [chunk_id, len, hint?], … ]   // or, for huge files:
  children: [ [manifest_id, len], … ] }

hint = { pack: pack_id, off: u64, len: u32 }   // optional location hint (§5.1)
```

Hints are **not part of identity**. They are excluded from the bytes hashed for the manifest ID: the ID is computed over the manifest with hints stripped, and hints travel in a sidecar. Repacking data never changes any ID.

### 4.3 Tree

```
{ v: 1,
  entries: [   // sorted by name, byte order
    { name, kind: "file" | "dir" | "symlink",
      mode, size, id,             // manifest_id or tree_id or link target
      mtime?,                     // optional; excluded in "content-only" mode
      xattrs?: { … } } ] }
```

Large directories (over 10k entries) split into a balanced tree keyed by name ranges, a **prolly tree** (as in Dolt). Diffs and edits then stay proportional to the change, even in folders with millions of files, such as dataset shards.

### 4.4 Commit

```
{ v: 1,
  tree: tree_id,
  parents: [commit_id, …],
  author: { kind: "human" | "agent" | "device" | "system",
            id, name, version? },
  session?: session_id,
  time: RFC3339,
  message: str,
  meta?: { … },                   // e.g. agent command line, model run id
  sig?: ed25519 signature over the canonical bytes without sig }
```

---

## 5. Chunking

**Content-defined chunking** with **FastCDC**. Chunk boundaries depend on content, not offsets, so inserting bytes near the start of a file only changes nearby chunks.

| Profile | Min | Avg | Max | Used for |
|---|---|---|---|---|
| `doc` | 16 KiB | 64 KiB | 256 KiB | Documents, code, config: default for the change ledger |
| `large` | 1 MiB | 4 MiB | 16 MiB | Video, images at scale, dataset shards |
| `tensor` | 4 MiB | 4 MiB | 4 MiB | Model weights and raw arrays (`*.safetensors`, `*.bin`, `*.pt`, `*.pth`, `*.ckpt`, `*.gguf`, `*.npy`). **Fixed-size**, anchored at the start of the tensor data, so a fine-tune's chunks align with its base's for XOR deltas (§5.4) |
| `whole` | — | — | — | Small files under 16 KiB are stored as a single chunk |

- The profile is chosen per path with rules, e.g. `*.mp4, *.mcap → large`, `*.safetensors → tensor`, and recorded in the manifest so readers never need to know the rules.
- Changing a profile only affects new writes; old manifests stay valid.

### 5.1 Packfiles

Object stores charge per request and handle millions of tiny objects poorly. Chunks under 1 MiB are therefore packed:

- **Pack:** concatenated chunk frames up to about 64 MiB, plus a trailing index.
- **Pack index:** sorted `(chunk_id, offset, length)` plus a footer, so one ranged GET fetches any chunk.
- **Locating chunks: hints first, index second.** A global chunk → location table would hold 10¹⁰ or more rows at petabyte scale and sit on every read. Instead:
  1. Manifests carry **location hints** (§4.2), so a reader goes manifest → direct ranged GET with no lookup.
  2. If a hint is stale (after repacking), the reader falls back to the **pack index files** in object storage, found through a small per-repository list of packs and their key ranges.
  3. The local metadata store keeps a *cache* of locations, never the source of truth.
- Large-profile chunks are stored as individual objects keyed by ID, so their location is computable and needs no hint. That suits ranged reads and CDNs.

### 5.2 Scan performance

- Rehashing everything on every snapshot does not scale. The **scan cache** skips files whose `(inode, size, mtime, ctime)` haven't changed.
- Files are hashed in parallel across cores, since BLAKE3 is itself parallel.
- Target: re-snapshotting a 100k-file folder with 10 changed files takes **under 1 second** on a recent Mac.

### 5.3 Huge files

A 1 TiB file with 4 MiB chunks has about 262k chunk entries, an 8 MiB manifest. Manifests over about 1 MiB split into a two-level tree (`children`), so appending to a huge file rewrites only the last leaf manifest.

### 5.4 Compression architecture

Compression happens at four levels, in this order. Each is independent, so any can be improved later without a format change.

| Level | What it does | Typical gain | Where |
|---|---|---|---|
| **1. Dedup** | Identical chunks stored once: across versions, files, devices and (unencrypted) repositories | Largest by far for versioned data: 10 snapshots of a folder cost about 1× plus the changes | Chunking (§5) |
| **2. Transforms** | Reorder or delta-encode bytes so the entropy coder finds patterns | 10–30% extra on model weights and numeric arrays | Pipeline stage, per chunk |
| **3. Entropy coding** | General-purpose compression | 2–5× on text, code, logs and JSON; about 1× on media | Pipeline stage, per frame |
| **4. Derived representations** | Smaller *alternative* forms kept alongside the original: embeddings, proxies, summaries | Very large for search and preview; the original is always kept | Index layer (§10) |

**Level 2, transforms (registry, extensible):**
- `byte_group(n)`: split n-byte values into byte planes, so the high bytes of bf16/fp16/fp32 tensors (sign and exponent) group together and compress well. Hugging Face Xet reports useful gains on safetensors with this approach. Used for `*.safetensors`, `*.npy` and checkpoint shards.
- `delta(base_chunk_id)`: XOR or subtract against a base chunk, then entropy-code. This is for **fine-tuned checkpoints**. Fine-tuning shifts nearly every weight slightly, so content-defined dedup finds almost nothing, but the difference from the base model is mostly small numbers that compress very well. Rules:
  - The base must be in the same repository.
  - The delta chain depth is capped at 4, as in Git, to bound read latency.
  - GC treats bases as reachable whenever any delta references them.
  - *Implemented (v0.3):* XOR only, against the chunk at the same offset of a base file chosen as the previous version of the path, else a same-size tensor file in the parent or current snapshot. Requires the fixed-size `tensor` chunking profile (§5). A delta is kept only if it saves ≥ 10%, and only for chunks ≥ 1 MiB. Byte layout and decoding rules: `specs/formats.md` §3.1.
- `columnar` is **not** a transform here. Time-series sensor data (joint states, IMU, timestamps) compresses best with delta and dictionary encoding *per column*, which Parquet and Lance already do. Recommend storing robot logs in those formats rather than reimplementing them.

**Level 3, entropy codec:** **zstd** throughout.
- **Ingest uses level 1–3**, which is fast and never the bottleneck.
- A **background recompactor** raises cold data, untouched for 30 days or more, to level 19. Chunk IDs are over plaintext, so this changes nothing visible.
- **Trained dictionaries** for small-file-heavy repositories (JSON, logs, code) often give 2× or more over plain zstd on files under 16 KiB. Dictionaries are content-addressed objects (`d_…`) referenced from the pipeline, so a dictionary can never go missing or change underneath a chunk.
- **Skip detection** samples the first frame. If compression saves under 5%, the chunk is stored raw.

**Media (video, JPEG, audio) is never losslessly recompressed;** there is nothing to gain. The only lever for media is level 4:
- Low-resolution **proxies** for browsing and curation.
- **Pre-decoded tensor shards** for training (§12). These are *larger* than the source, a deliberate trade of storage for GPU time. They are derived data, so they can be deleted and regenerated at any time.

**"Compressed intelligence" is level 4.** Embeddings (quantized to int8 or binary: 768 floats ≈ 3 KiB → 96 bytes binary), extracted text and summaries are derived objects keyed by source content hash. A device can carry the index for a whole repository even when it holds almost none of the data.

### 5.5 Dedup index at scale

Checking "do we already have this chunk?" against a single global table of every chunk ever stored doesn't scale, and leaks information across users. Dedup is therefore **scoped**:
1. **Within the current commit's parent tree:** free, since it comes from the diff.
2. **Within the repository:** a compact local index (an xor filter plus a sorted hash file), refreshed from pack indexes.
3. **Across repositories** (unencrypted, same account or organisation only): a **sampled** global index that records only chunks whose hash has its low k bits zero (k ≈ 8, so about 1 in 256). When a sampled chunk matches, the engine fetches that pack's index and dedups against its neighbours too. This is the same idea Hugging Face Xet uses: neighbouring chunks usually come along together.

---

## 6. Storage backends

```rust
trait Backend {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<()>;        // idempotent
    async fn get(&self, key: &str) -> Result<Bytes>;
    async fn get_range(&self, key: &str, range: Range<u64>) -> Result<Bytes>;
    async fn exists(&self, key: &str) -> Result<bool>;
    async fn list(&self, prefix: &str) -> Result<Stream<String>>;
    async fn delete(&self, key: &str) -> Result<()>;                  // GC only
}
```

- **v1:** local filesystem (`~/.ledger/store/`, sharded by hash prefix).
- **Next:** S3-compatible backends via **OpenDAL** (S3, R2, Tigris, B2, GCS, Azure).
- **Later:** a **tiered** backend that wraps others: RAM LRU, then local NVMe, then a regional cache node, then object storage (§12).
- Key layout: `chunks/ab/cd/<id>`, `packs/<id>.pack`, `objects/<id>` (manifests, trees, commits).
- Objects are immutable, so caching is trivially correct: a cache hit is always valid.
- **The data plane never touches the metadata database.** Reading a file at any scale is:
  1. resolve the ref (once per session);
  2. fetch the tree and manifest objects (cacheable forever);
  3. make direct ranged GETs to chunks and packs.

  No per-chunk database lookup happens on the read path, so read throughput scales with the object store and caches, not with Postgres. Writes touch the database only once per commit, for the ref compare-and-swap.
- **Key layout spreads load.** Keys begin with hash characters, so writes and reads spread evenly across object-store partitions. S3 and others scale request rates per key prefix.
- **Durability is delegated** to the backend (S3-class stores replicate and erasure-code internally). Caches hold no unique data. **Placement policies** can mirror a repository to a second backend or region for disaster recovery.

### 6.1 Where the store lives: folders other sync engines manage

Ledger's first users keep their work in iCloud Drive, Dropbox, OneDrive or Google Drive. A store inside such a folder would be uploaded (gigabytes of packs), its SQLite database could be corrupted by sync, and provider conflict copies (`meta 2.db`) would break it. So (REQUIREMENTS §11, `src/platform.rs`, `src/location.rs`):

- **Detection** (`platform::sync_engine_for`, the one predicate shared with sync and search): `~/Library/Mobile Documents/` (iCloud Drive), `~/Library/CloudStorage/*` (File Provider: Dropbox, OneDrive, Google Drive, Box, others), legacy `~/Dropbox*`, `~/OneDrive*`, `~/Google Drive`, Dropbox folders listed in `~/.dropbox/info.json`, and `~/Desktop`/`~/Documents` when iCloud "Desktop & Documents" is on. That setting can't be read reliably, so unless iCloud Drive shows Desktop/Documents entries they count as *possibly* synced, which is treated as synced.
- **External store.** `ledger init` in a synced folder puts the store in the per-machine data directory (`~/Library/Application Support/Ledger/stores/<repo-id>` on macOS), never inside a synced location. `--store <dir>` chooses the place; `--store-inside` keeps `.ledger/` in the folder, with a warning.
- **A registry, not a pointer file.** Each machine keeps `repos/<repo-id>.binding` (folder path, folder `dev:ino`, store path) in its data directory. Nothing is written into the folder. The alternative, a `.ledger` pointer file in the folder, fails the case that matters most: **two Macs protecting the same iCloud folder**. The pointer would sync to the other Mac, where it names a store that doesn't exist (or, with the same user name, a path that holds a different repository); the second Mac's `init` would overwrite it and sync back, or iCloud would make `.ledger 2`. With a per-machine registry, each Mac has its own repository id, store and history, and the shared folder carries no Ledger state at all. Each Mac sees the other's edits as ordinary changes arriving in the folder (L-2), and a restore on one Mac reaches the other only as ordinary file changes through iCloud.
- **Moves.** A folder renamed or moved on the same volume keeps its `dev:ino`, so `open` finds it and updates the registry. A copy to another volume needs `ledger attach --store <dir>`.
- **Machine binding.** A store that must not travel carries `MACHINE` (this machine's random id from the data directory). External stores and in-folder stores created in synced folders get one; opening it on another machine is refused, because a store reached through sync is never safe to write from two machines. Ordinary in-folder stores stay portable.

**Placeholders (PLAT-2).** Providers evict content and leave *dataless* files (`SF_DATALESS` in `st_flags`; pre-Sonoma iCloud left `.name.icloud` stubs). The snapshot walk checks the flag on the lstat it already has and never opens such a file: it uses the scan cache if the stat still matches, else the previous snapshot's entry, else leaves it out of this snapshot. It is never recorded as deleted. Dataless directories are not entered. Restore refuses, before writing anything, to replace, delete or write inside a placeholder unless the user passes `--overwrite-cloud-placeholders`.

**Filename collisions (RES-10).** APFS and HFS+ are case-insensitive and Unicode-normalisation-insensitive by default; a snapshot taken on Linux can hold `README` and `readme`, or NFC and NFD spellings of `Café`. Before writing, restore probes the destination filesystem (a temp file with an NFC `é`, looked up case-flipped and as NFD) and checks, for every directory it creates names in, that the resulting names don't collide under those rules. It also asks the filesystem directly whether a created name already resolves to a different entry. Any collision fails the restore with the paths listed.

**Extended attributes (PLAT-9).** v1 records none. Restore changes modes and mtimes in place, so untouched files keep Finder tags and quarantine flags; a file whose content is rewritten is a new file without them.

---

## 7. Metadata store

The only mutable state. Behind one `MetaStore` interface:

| Phase | Implementation |
|---|---|
| v1 (single device) | **SQLite** (WAL mode) |
| Hosted service | **Postgres** (refs with row-level compare-and-swap, log partitioned by repository) |
| Very large scale | A distributed key-value store, e.g. FoundationDB, only if needed |

Tables (v1): `refs`, `sessions`, `events`, `scan_cache`, `chunk_locations`, `index_jobs`, `index_entries`.

**Ref updates** are atomic compare-and-swap: `UPDATE refs SET commit = new WHERE name = ? AND commit = expected`. This is the only concurrency primitive the engine needs.

---

## 8. Ledger: commits, sessions, events

### 8.1 Sessions (the core of product 2B)

A **session** wraps an agent run:

```
ledger run --name "tidy receipts" -- claude
```

1. **Start:** snapshot the watched folders and record `start_commit`, actor and command.
2. **During:** FSEvents (macOS) or inotify (Linux) trigger **checkpoint snapshots**, debounced to about 2 s and also forced before any guarded operation is allowed. Checkpoints form a chain, so you can rewind to any point in the session, not just the start.
3. **End:** take a final snapshot, compute the diff, and show the review screen.
4. **Review:** accept, which keeps the changes and closes the session; undo all; or undo selected files or folders.

Attribution comes from the **session boundary**: everything that changes in the watched folders during the session is attributed to it. FSEvents doesn't report which process made a change, and system-wide process attribution needs Apple's Endpoint Security entitlement, so that is deferred (§15). An optional MCP proxy mode records each tool call alongside the changes it produced.

**Concurrent human edits** in the same folder during a session are possible. Restore uses a three-way merge (base = start commit, ours = current, theirs = target) and lists conflicts instead of silently overwriting the human's work.

### 8.2 Event log

- Every ref move, session start or end, restore, approval and policy decision is appended as an event.
- `event_hash = BLAKE3(prev_event_hash ‖ canonical_event)`, so the log is tamper-evident: altering any past event breaks the chain.
- Events are signed with the device or agent **Ed25519** key.
- Periodically, the head hash can be anchored remotely (written to a second backend) so a compromised device can't silently rewrite its own history.

### 8.3 Diff

`diff(tree_a, tree_b)` walks both trees together and **skips any subtree whose ID matches**. Cost grows with the number of changes, not the size of the data. Output entries are `added | deleted | modified | renamed | mode_changed`, each with paths, sizes and object IDs. Rename detection is cheap: a deleted path and an added path with the same manifest ID.

Destructive-change flags for review:
- more than N files deleted
- whole folders deleted
- files truncated to zero
- binary files rewritten
- changes outside the agent's declared scope

### 8.4 Restore

1. Compute the target tree (whole session, or a selected subset applied to the current tree).
2. Write files to a staging directory, then atomically rename them into place. On APFS, use `clonefile` where possible for instant copies.
3. Record the result as a **new commit** with `author.kind = system` and a message such as `undo session 482`. The undo can itself be undone.

---

## 9. Security and encryption

### Key hierarchy (encrypted repositories)

```
Account root key (from passphrase via Argon2id, or device keychain / Secure Enclave)
   └─ Repository master key (random 256-bit, wrapped per device)
        ├─ id_key      → keyed BLAKE3 for object IDs
        ├─ enc_key     → XChaCha20-Poly1305 for chunk and object payloads
        └─ index_key   → encrypts index entries (embeddings, extracted text)
```

- Storage providers see only opaque IDs and ciphertext.
- Cross-repository dedup is deliberately given up in encrypted mode. Plain convergent encryption would let anyone with the file confirm you hold a given file.
- **Implemented** (`crypto.rs`, `keys.rs`; bytes in `specs/formats.md` §10). Subkeys come from the master key by `BLAKE3-derive_key` with one context string each. The master key is wrapped by a passphrase (Argon2id, 64 MiB, t = 3) and by a recovery key printed once at `ledger init --encrypt`; a macOS keychain wrapping (non-synchronizable by default, PLAT-6) is a planned third `KeyBackend`. Frames are sealed *after* the codec pipeline, so delta (XOR on plaintext) and compression are unchanged, and the pipeline field itself is sealed, hiding delta bases.
- **Nonces are synthetic:** `nonce = BLAKE3-keyed(nonce_key, aad ‖ frame_bytes)[..24]`. A nonce derived from `(chunk_id, frame_index)` alone was the v0.2 plan and is unsafe: the same chunk can legitimately be encoded to different bytes (another zstd version, a delta against another base after GC), which would reuse a nonce for a different message. With synthetic nonces, equal inputs give equal ciphertexts (harmless) and different inputs collide only with probability about q²/2¹⁹³, with no counter state across processes or devices.
- **What leaks** to the storage provider: object kinds, counts and sizes (plaintext length, stored frame lengths), pack sizes and times, and the access pattern and timing. Not: contents, names, structure, delta relationships or any unkeyed hash (`specs/formats.md` §11.8). `meta.db` stays local and plaintext (REQUIREMENTS L-8).

### Agent-specific threats

| Threat | Mitigation in this design | Not solved by this design |
|---|---|---|
| Agent deletes or corrupts files | Snapshots, review, undo | — |
| Agent changes files outside its task | Declared scope with flags at review; enforced scope via tokens (2A) | Enforcement for agents not launched through the ledger |
| Prompt injection makes the agent **send files out** | Event log shows what was read, in MCP proxy mode | **Undo cannot recall leaked data.** Needs network-egress controls; a separate later feature |
| Compromised device rewrites history | Hash chain, signatures, remote anchoring | — |

The product must be honest that undo protects against **destruction**, not **leaks**.

### 9.1 Integrity and provenance: why not a blockchain

The guarantees we need, and how the design provides them:

| Guarantee | Mechanism |
|---|---|
| Data hasn't been altered or corrupted | Every object is named by its hash. Any change to the bytes changes the name, and every read is verified (§3.1) |
| A snapshot is exactly what it claims | The root hash commits to every byte beneath it (a Merkle tree) |
| History hasn't been rewritten | The hash-chained event log (§8.2): altering any past entry breaks every later hash |
| Who made a change | Ed25519 signatures by device, agent or person keys |
| History can't be quietly rewritten even by us, the operator | **Anchor** the event log head into an independent, append-only **transparency log**, the technique behind Certificate Transparency and Sigstore's Rekor. Customers or auditors can verify inclusion and consistency proofs themselves |

A blockchain adds one thing beyond this: **agreement among parties who don't trust each other and have no shared operator**. We don't have that problem. Every repository has a clear owner, and we only need others to be able to *detect* tampering, not to vote on history. A blockchain would cost us:
- **Throughput and latency:** consensus is orders of magnitude slower than a compare-and-swap.
- **Money:** per transaction fees.
- **Privacy:** public ledgers expose metadata.
- **The ability to delete:** GDPR erasure and retention policies conflict with an immutable public chain.

**Where it could matter later:** multi-company data exchange, for example robot-data marketplaces that license datasets between companies. Even there the efficient design is the same: keep the data and logs in this system, and optionally publish a **daily root hash** to a public chain, a few cents a day, as an independent timestamp. That's a 50-line add-on, not an architectural foundation, and the format needs nothing extra to support it.

---

## 10. Index (search and intelligence)

Runs **asynchronously** and never on the write path.

```
new manifest → index_job(content_hash, mime)
   → extractor (text, PDF, OCR, audio transcript, video keyframes)
   → embedder (small on-device model by default)
   → index_entries keyed by content hash
```

- Keyed by content hash, so the same content in a thousand snapshots is indexed once.
- **Search:** hybrid. SQLite FTS5 for keywords, a vector index for meaning (sqlite-vec in v1, a dedicated ANN index such as LanceDB at scale), and metadata filters (path, time, session, author).
- **Time travel:** a search can be scoped to a commit ("what did this folder contain before the agent ran?").
- Not needed for the 2B MVP beyond optional text diffs; designed in now so it isn't bolted on later.

### 10.1 Implementation (v0.4, `crates/ledger-index`)

What was built, and where it departs from the sketch above:

- **Store.** `index.db` (SQLite, WAL) in the store directory (`Repo::ledger_dir()`, so it follows an external store), separate from `meta.db`. Tables: `docs` (one row per manifest hash: status, encoding, embedder id), `passages` (byte range + first line), `fts` (contentless FTS5, Porter + unicode61, `contentless_delete=1`), `vec_bin` (sign bits), optional `vec_q8` (int8), and `commit_files` (file lists of the 8 most recently searched commits). **No path and no text is stored per content**: paths come from the commit's tree at query time, and snippets are re-read from the object store. Deleting `index.db` loses nothing.
- **No separate job queue.** `ledger index` walks the trees of every retained commit (shared subtrees once), diffs the manifest set against `docs`, and processes only new contents, in parallel batches of ≤ 2,048 files / 64 MB, each committed in one transaction (interruptible, resumable; `--time-limit`). It opens the repository **without the lock** (`Repo::open_unlocked`), so it never delays a snapshot; it reads only immutable objects. `--index` on `snapshot`/`run` spawns it as a separate background process after the commit.
- **Content** is read by manifest id from the store, verified, never from the working folder (no placeholder hydration). The current `.ledgerignore` is applied again at index and query time, so a file snapshotted before a rule was added is hidden too.
- **Extraction** (`Extractor` trait): the text extractor sniffs the first 8 KiB (NUL bytes, control-character ratio, UTF-8 validity; UTF-16 BOM), skips media/archive/weights extensions and files > 4 MiB, and accepts mostly-UTF-8 files lossily. PDF, OCR, audio and keyframe extractors are future implementations of the same trait. Passages are ~1.5 KB, cut at line breaks, with ~190 B overlap.
- **Embeddings** (`Embedder` trait): Model2Vec `minishlab/potion-retrieval-32M` (MIT; 63k-token WordPiece vocabulary × 512 dims, 129 MB of f32), a *static* model distilled from `bge-base-en-v1.5`: embedding is tokenization plus a mean of matrix rows, so it runs in pure Rust on CPU at index throughput, with no Python or ONNX. The WordPiece tokenizer is implemented in the crate and checked against the reference `tokenizers` output. Model files are pinned by revision and SHA-256, downloaded once with the system `curl` into `$LEDGER_MODEL_DIR` (default `~/.cache/ledger/models`, refused if inside the folder); queries read only the ~10 matrix rows they need. `potion-base-8M` (30 MB, 256 dims) is the smaller alternative. Changing the embedder re-embeds.
- **Vectors.** Sign bits only by default (64 B per passage): a Hamming scan of the scope's passages keeps the 1,000 nearest, which are re-ranked by the float query against their sign vectors. `--int8-vectors` also stores int8 vectors (8× more space) for exact re-ranking. Brute force is fine at this scale (1.15 M passages scanned in ~170–250 ms); an ANN index is the next step beyond a few million passages.
- **Ranking.** Keyword: FTS5 BM25 over the words of the query as quoted terms (user input is never FTS syntax), AND first, then OR without stopwords if AND found less than a page. Hybrid: reciprocal rank fusion (k = 60) of the top 200 of each, after dropping semantic candidates below half the best cosine; one result per content (best passage), listing other paths with identical content.
- **GC.** `ledger gc` prunes index rows whose manifest is no longer reachable from a retained commit; search refuses commits outside the retained set.
- **Encryption.** Not supported yet: indexing and search refuse on an encrypted repository (`check_not_encrypted`). The index holds terms and embeddings of content, so it must be encrypted with the repository (e.g. SQLCipher or page-level AEAD keyed from the repository key) and never synced in plaintext.

**Real data (Linux v6.11 → v6.12, 4-core VM shared with other jobs, release build):**

| | v6.11 (85,744 files, 1.4 GB) | + v6.12 (incremental) |
|---|---|---|
| Contents indexed | 85,188 text (34 too large, 13 binary/media/empty) | +12,606 new contents |
| Passages | 904,266 | 1,153,517 total |
| Index time | 125 s (≈ 11 MB/s, 680 files/s, embedding included) | 45 s |
| No-op `ledger index` | 0.7 s | |
| `index.db` | 973 MB with int8 vectors | 1.31 GB with int8; **630 MB** sign bits only (vs 1.4 GB of source text per version, 400 MB object store) |

Query latency (whole `ledger search` process, 20 queries × 3, sign-bit vectors, load average ≈ 16 on 4 cores, so these are upper bounds): keyword p50 0.59–0.66 s / p95 1.2–1.3 s; semantic p50 0.8 s / p95 1.1 s; hybrid p50 0.95 s / p95 1.3 s. Typical breakdown: open repository and pack indexes ~0.25 s, scope (cached file list + docs) ~0.18 s, keyword 0.06–0.5 s (natural-language OR queries are the slow case), semantic scan 0.17–0.3 s, snippets ~1 ms. A search in a commit not searched recently adds a tree walk (~0.4 s).

---

## 11. Transfer and sync protocol

**Implemented (v1 sync):** `ledger push` / `fetch` / `pull` / `fast-forward` against `file://` directories and `s3://` buckets. The byte-level protocol, ref CAS and consistency assumptions are in `specs/formats.md` §12; this section keeps the design sketch. Decisions:

- **No server.** A remote is plain object storage holding the local store's own keys (packs, loose objects, outboards) plus small ref objects. Clients do the walking; the "server" steps below are GET/HEAD/ranged GET.
- **Ref CAS on object storage:** S3 conditional writes (`If-None-Match: *` to create, `If-Match: <etag>` to replace; probed once per remote, refused if the server ignores them); `file://` uses `flock` + atomic rename. No lock service, no DynamoDB table.
- **Closure invariant:** commits are written last, so "remote has commit" means "remote has its closure". Push and fetch stop walking history there, and diff each new tree against its parent's tree, so incremental transfers cost what changed.
- **S3 client: Apache OpenDAL** (as planned in §6), behind the sync `Backend` trait: each call blocks on a shared tokio runtime, and a thread pool (`transfer.rs`) keeps many requests in flight. The local path is untouched (no async, no new locks). OpenDAL over the AWS SDK: smaller, one API for S3/R2/GCS/Azure later, and first-class conditional writes; over a hand-written signer: SigV4, retries of streaming bodies, and virtual-host/path-style quirks are not worth owning.
- **Packs on push:** small objects are re-packed into new ~32 MiB packs (one PUT each) rather than copying local packs, which hold objects the remote may already have (or garbage). Fetch reads remote pack indexes and coalesces ranged GETs.
- **Never touches the folder:** fetch moves only `remotes/<name>/main`. Applying is `ledger restore remotes/<name>/main` (a new local commit, all RES guarantees) or `ledger fast-forward` when `main` is an ancestor and the folder is clean. Merge is out of scope.
- **GC:** remote-tracking refs are GC roots locally. There is no remote GC yet (constraints in `specs/formats.md` §12.8).

The original sketch:


```
client → server:  WANT ref "workspaces/docs/main"
server → client:  HAVE commit k_…, root tree t_…
client:           walk tree; collect object IDs not present locally
client → server:  BATCH GET [ids…]    (parallel, many in flight)
server → client:  objects / pack ranges
client:           verify hash of every object on receipt
client:           CAS local ref when the commit's full closure is present
```

- Push is the mirror image: upload missing objects in parallel, then CAS the remote ref. If the CAS fails, someone else pushed first: fetch, merge or branch, then retry.
- **Resumable by construction:** received objects are kept, so restarting only fetches what's missing.
- **No head-of-line blocking:** a failed object is retried with backoff and reported with its reason. Other objects continue.
- **On-demand:** a tree can be checked out *lazily* (metadata only) and file contents fetched when opened. Through the File Provider or FUSE mount this gives online-only files without the opacity.
- **Status API:** every object in flight has a state (`queued | transferring | retrying(reason) | failed(reason) | done`) for the "sync you can see" UI.

---

## 12. Heavy-data path (Part 1, later)

| Need | Design |
|---|---|
| Data next to rented GPUs on any cloud | **Tiered backend**: RAM, local NVMe, then a regional cache node, then the origin bucket. Immutable objects mean no cache invalidation |
| Avoid egress fees | Pick origins with free egress (R2, Tigris, some neoclouds) and warm caches once per region, not once per job |
| Keep GPUs fed | A **streaming reader** (Python, PyTorch `IterableDataset` / `DataLoader` integration) with ranged reads, read-ahead driven by the sampler's index order, and many parallel fetches |
| Video decode bottleneck | Optional **pre-decoded tensor shards** stored as derived data keyed by source content hash plus decode parameters: decode once, reuse forever. Hardware decode (NVDEC) in the reader as an alternative |
| Robot-to-cloud upload | Same push protocol over unreliable links: resumable, with priority classes (metadata first, then flagged episodes) and bandwidth caps so teleop isn't disrupted |
| Dataset lineage | A training run records the commit ID it read. "Model X ← dataset commit k_…" is exact and permanent |
| Curation | Index layer over episodes (embeddings of keyframes and text) → query → **virtual commit** of matching subset, without copying data |
| Table formats | Store Parquet and Lance files as ordinary content. Their own indexes serve queries; the engine provides versioning, sync and caching |

None of this changes the formats in §3–5. It adds backends, readers and derived data.

---

## 13. Retention and garbage collection

- **Retention policy** per repository, e.g. keep all session snapshots for 30 days, keep daily snapshots for a year, keep refs forever.
- **GC** (mark and sweep): mark everything reachable from refs and retained commits, then delete unmarked objects older than a grace period (default 24 h, so in-flight uploads are never collected).
- **Pack compaction:** rewrite packs that are mostly garbage.
- GC is the only operation that deletes from backends. It runs with an exclusive lease in the metadata store.
- **At petabyte scale a full mark pass is too slow**, with billions of objects. Two changes keep it bounded:
  - **Incremental marking:** a tree whose ID was already marked in the previous GC epoch is not walked again, the same subtree-skipping as diff. Mark cost grows with *new* data since the last GC, not total data.
  - **Per-pack live counts:** each pack tracks its live bytes. Compaction targets only packs below 50% live, and large-profile chunks (one object each) are deleted directly.
- Delta bases (§5.4) and dictionaries are marked through their referencing chunks.

---

## 14. Code layout

The prototype keeps store and meta as modules inside `ledger-core`. They split into their own crates when the remote backends (M4) arrive. Planned layout:

```
storage-engine/
  crates/
    ledger-core/      object model, IDs, CBOR, chunking, diff, restore   [exists]
    ledger-store/     Backend trait, local + OpenDAL backends, packfiles  [module today]
    ledger-meta/      MetaStore trait, SQLite impl                        [module today]
    ledger-index/     extraction, embeddings, search (later)
    ledger-sync/      transfer protocol (later)
    ledger-cli/       `ledger` binary: init, snapshot, log, diff, restore, run
  apps/
    mac/              Swift UI calling ledger-core via a C ABI (uniffi)
  python/
    ledger-data/      streaming dataset reader (later)
  specs/
    formats.md        byte-level object format spec (from §3–4)
    protocol.md       sync protocol (from §11)
```

Language: **Rust** for the engine (performance, memory safety, single static binary, good FUSE, S3 and crypto libraries). **Swift** for the Mac app. **Python** bindings for ML users.

Dependencies to reuse rather than reinvent: `fastcdc`, `blake3`, `bao-tree` (verified ranges), `zstd`, `chacha20poly1305`, `ed25519-dalek`, `ciborium` (CBOR), `rusqlite`, `opendal`, `notify` (FS events), `uniffi`.

---

## 15. Scope: v1 non-goals

To keep the first product small, v1 (product 2B) **does not** include:

- remote backends or sync between devices
- encryption by default, since everything stays on the local disk (optional per repository: `ledger init --encrypt`)
- the search index
- system-wide process attribution via Endpoint Security
- network-egress controls against data leaks
- Windows support

v1 **does** include: the local store, snapshot, checkpoints, sessions, diff with destructive-change flags, review UI, full and partial undo, the hash-chained event log, retention and GC, and the CLI.

---

## 16. Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | **Format spec** frozen for v1 (`specs/formats.md`) | Reviewed; test vectors for IDs and encodings |
| M1 | **Core + CLI**: `init`, `snapshot`, `log`, `diff`, `restore` on local folders | Round-trip tests on 100k files and 50 GB; re-snapshot under 1 s with few changes |
| M2 | **Sessions**: `ledger run`, checkpoints, destructive-change flags, undo all/partial | Survives `rm -rf` of the watched folder mid-session; restores byte-identically |
| M3 | **Mac app**: menu-bar app, review screen, notifications | 20–30 test users for two weeks (the validation test from the research) |
| M4 | **Remote backends + sync** | Two devices sync a workspace; kill the network mid-transfer and it resumes |
| M5 | **Agent API + MCP server** (2A) | An agent in a cloud sandbox forks, works on and returns a workspace |
| M6 | **Heavy data** (Part 1): large profile at scale, tiered cache, streaming reader | GPU utilization on a LeRobot-style video dataset is measurably above the baseline loader |

---

## 17. Open questions

1. **Snapshot mechanism on macOS:** use our own chunk store only, or also use APFS snapshots or `clonefile` for faster local checkpoints? APFS local snapshots are volume-wide and need privileges, so the current lean is our own store plus `clonefile` for restore.
2. **Watched-folder scale:** what's the largest folder an agent session should cover before checkpoints become too slow? Needs benchmarking (M1).
3. **Metadata in trees:** include `mtime` and xattrs by default (more faithful restores, less dedup), or a content-only mode?
4. **Large files edited in place** (e.g. SQLite databases inside watched folders): snapshot them consistently or flag them as unsafe?
5. **MCP proxy:** is recording each tool call worth the setup cost for users, or is the session boundary enough?
6. **Licensing:** open-source the core engine (trust, adoption) and charge for the app and hosted service?
7. ~~**Bao granularity**~~: decided, 16 KiB groups (0.39% overhead) for multi-frame (large-profile) chunks, no outboard for single-frame chunks. Verification cost is small next to frame decoding (README benchmarks), so finer granularity would buy nothing.
8. **Large-profile frame size:** 256 KiB is the proposal. It needs benchmarking against real data-loader access patterns (M6), but the frame table makes it a per-chunk choice, so it isn't a lock-in.
9. **Delta compression for checkpoints:** how to pick the base automatically (same tensor names and shapes in the previous commit?), and when a delta isn't worth it.
10. **Transparency log:** run our own (Trillian/Tessera-style) or anchor into a public one such as Sigstore Rekor?

### Decisions that are hard to change later (the ones that must be right in v1)

1. Object IDs: BLAKE3 over plaintext, keyed in encrypted mode, Bao-verifiable (§3.1).
2. Stored chunk layout: frames, frame table, codec pipeline, per-frame AEAD (§4.1).
3. Location hints outside identity (§4.2, §5.1).
4. Deterministic CBOR and version bytes on every object (§3.2).
5. Tree layout that splits large directories into prolly trees (§4.3).
6. Event log hash chaining and signatures (§8.2).

Everything else (backends, caches, codecs, dedup scope, GC strategy, index, UI) can be changed without migrating stored data.

---

## 18. Prior art to study

- **Git**: object model, packfiles, index/scan cache.
- **restic / borg**: content-defined chunking, encrypted dedup, pruning.
- **Hugging Face Xet**: chunk dedup for large ML files.
- **Dolt**: prolly trees.
- **lakeFS**: Git-like branches over object storage.
- **Turso AgentFS**: copy-on-write plus an operation log for agents.
- **Perkeep, IPFS**: content addressing.
- **Syncthing**: block exchange and conflict handling.

---

## 19. Prototype findings (v0.3)

Measured on a 4-core Linux VM with synthetic data; details are in `README.md`.

| Finding | Consequence |
|---|---|
| Re-snapshotting 100k files takes 0.52 s whether nothing or 10 files changed | The scan-cache design meets the < 1 s target. Keep it |
| 100k tiny objects take 80 MB logically but **812 MB on disk** (one filesystem block each) | **Packfiles (§5.1) move from "later" to the next milestone.** This is not just an object-store cost issue; it also affects the local disk |
| A fine-tuned checkpoint gets **no dedup** from content-defined chunking; an XOR delta against the base compresses 2.28× vs 1.40× stored on its own | The **`delta` transform (§5.4) is worth building** before heavy-data work |
| `byte_group(2)` improves bf16 weights (1.28× → 1.40×) and **hurts** text logs (4.32× → 3.95×) | The per-file-type pipeline policy is correct; never apply transforms globally |
| zstd 19 gains 24% on logs and nothing on weights | The background recompactor should target compressible data only, chosen from the observed ratio |
| Domain-prefixed chunk IDs would break Bao range verification | Chunk IDs are plain BLAKE3 (§3.1) |
| Session attribution by time window also catches the user's own edits during a run | Expected (§8.1). An MCP proxy or process attribution would sharpen it |
| XOR deltas need byte-aligned chunks, and content-defined chunking of a fine-tune cuts in different places than of its base | Tensor files use a **fixed-size `tensor` profile** (§5) aligned to the tensor data start, which survives header-length changes in safetensors |
| A delta chunk can be shared by a manifest of any profile (identical bytes under another name) | GC finds bases by peeking at the header of **every** live chunk ≥ 1 MiB, not only tensor-profile ones; deltas are never written for smaller chunks, so document folders cost nothing extra |
| Verified 64 KiB random reads with 16 KiB Bao groups run at the same rate as unverified ones (decoding a 256 KiB frame dominates), and 16–18× faster than verifying the whole chunk; outboards cost 0.39% of space and no measurable write time | Keep 16 KiB groups. Frame size (§17 q8), not hashing, is the lever for random-read throughput |

**Revised next steps (status):**
1. ~~Packfiles~~: done. 100k files now use about 100 MB on disk instead of 823 MB, and the first snapshot is 2× faster.
2. ~~Batched fsync before ref updates~~: done (`specs/formats.md` §7), plus a repository lock.
3. ~~GC and retention~~: done. Age cutoff with a minimum to keep, protection for sessions under review, and compaction that writes before it deletes.
4. ~~Checkpoints during sessions~~: done. Triggered by file events, with a polling fallback.
5. ~~The `delta` transform~~: done (XOR against a base chunk, then `byte_group(2)` + zstd). A fine-tuned 256 MB bf16 checkpoint now stores 112 MB instead of 183 MB (39% smaller, 2.39× vs 1.46×). It needed a new **`tensor` chunking profile**: fixed 4 MiB chunks anchored at the start of the tensor data, because a fine-tune's content-defined cut points don't line up with its base's. Base: the previous version of the path, else a same-size tensor file. Chains are capped at 4 hops; deltas must save ≥ 10%. Snapshotting a fine-tune costs about 70% more CPU (both encodings are tried per chunk).
6. ~~Bao outboards~~: done. Verified range reads (store, `Repo::read_file_range`, `ledger cat --offset --length`), GC and `verify` support, pinned format vector.
7. Then remote backends (M4).
