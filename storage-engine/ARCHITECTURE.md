# Storage Engine — Architecture

Status: **Draft v0.1** · Working name: **Ledger** (engine and first product)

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
- **Unencrypted repositories:** `id = BLAKE3(type_byte ‖ plaintext)`.
- **Encrypted repositories:** `id = BLAKE3-keyed(repo_id_key, type_byte ‖ plaintext)`. Dedup works within a repository but IDs reveal nothing to the storage provider or to other repositories (§9).
- The hash covers the **plaintext before compression**, so changing compression settings never changes identity.

### 3.2 Serialization

- Manifests, trees and commits use **deterministic CBOR** (RFC 8949 §4.2: canonical key order, shortest encodings). The same logical object must always produce the same bytes and hence the same ID.
- Every object starts with a 1-byte **format version**. Readers reject versions they don't know rather than guessing.

---

## 4. Object formats (v1)

### 4.1 Chunk frame (as stored)

```
magic       4 bytes   "LGC1"
version     1 byte
flags       1 byte    bit0 compressed, bit1 encrypted
codec       1 byte    0 = none, 1 = zstd
reserved    1 byte
raw_len     u32       plaintext length
payload     …         [zstd]( plaintext ), then [XChaCha20-Poly1305] if encrypted
                      nonce (24 B) precedes ciphertext; tag (16 B) follows
```

Compression is skipped when it saves less than about 5% (already-compressed video, JPEG, zip).

### 4.2 Manifest

```
{ v: 1,
  size: u64,                      // total file length
  profile: "doc" | "large" | …,   // chunking profile used (§5)
  chunks: [ [chunk_id, len], … ]  // or, for huge files:
  children: [ [manifest_id, len], … ] }
```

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
| `large` | 1 MiB | 4 MiB | 16 MiB | Video, images at scale, model checkpoints, dataset shards |
| `whole` | — | — | — | Small files under 16 KiB are stored as a single chunk |

- The profile is chosen per path with rules, e.g. `*.mp4, *.mcap, *.safetensors → large`, and recorded in the manifest so readers never need to know the rules.
- Changing a profile only affects new writes; old manifests stay valid.

### 5.1 Packfiles

Object stores charge per request and handle millions of tiny objects poorly. Chunks under 1 MiB are therefore packed:

- **Pack:** concatenated chunk frames up to about 64 MiB, plus a trailing index.
- **Pack index:** sorted `(chunk_id, offset, length)` plus a footer, so one ranged GET fetches any chunk.
- **Location map:** chunk → (pack_id, offset, len), held in the metadata store and rebuildable by scanning pack indexes.
- Large-profile chunks are stored as individual objects, which suits ranged reads and CDNs.

### 5.2 Scan performance

- Rehashing everything on every snapshot does not scale. The **scan cache** skips files whose `(inode, size, mtime, ctime)` haven't changed.
- Files are hashed in parallel across cores, since BLAKE3 is itself parallel.
- Target: re-snapshotting a 100k-file folder with 10 changed files takes **under 1 second** on a recent Mac.

### 5.3 Huge files

A 1 TiB file with 4 MiB chunks has about 262k chunk entries, an 8 MiB manifest. Manifests over about 1 MiB split into a two-level tree (`children`), so appending to a huge file rewrites only the last leaf manifest.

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

### Agent-specific threats

| Threat | Mitigation in this design | Not solved by this design |
|---|---|---|
| Agent deletes or corrupts files | Snapshots, review, undo | — |
| Agent changes files outside its task | Declared scope with flags at review; enforced scope via tokens (2A) | Enforcement for agents not launched through the ledger |
| Prompt injection makes the agent **send files out** | Event log shows what was read, in MCP proxy mode | **Undo cannot recall leaked data.** Needs network-egress controls; a separate later feature |
| Compromised device rewrites history | Hash chain, signatures, remote anchoring | — |

The product must be honest that undo protects against **destruction**, not **leaks**.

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

---

## 11. Transfer and sync protocol (post-MVP)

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

---

## 14. Code layout (proposed)

```
storage-engine/
  crates/
    ledger-core/      object model, IDs, CBOR, chunking, diff, restore
    ledger-store/     Backend trait, local + OpenDAL backends, packfiles
    ledger-meta/      MetaStore trait, SQLite impl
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

Dependencies to reuse rather than reinvent: `fastcdc`, `blake3`, `zstd`, `chacha20poly1305`, `ed25519-dalek`, `ciborium` (CBOR), `rusqlite`, `opendal`, `notify` (FS events), `uniffi`.

---

## 15. Scope: v1 non-goals

To keep the first product small, v1 (product 2B) **does not** include:

- remote backends or sync between devices
- encryption, since everything stays on the local disk (the format supports it from day one)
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
