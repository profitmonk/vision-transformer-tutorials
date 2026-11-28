# Ledger on-disk formats — v1

Status: **Frozen for v1 (M0).** Any change to the bytes described here needs a format version bump and a migration. The test vectors at the end are enforced by `crates/ledger-core/tests/format_vectors.rs`.

Design rationale lives in [`../ARCHITECTURE.md`](../ARCHITECTURE.md). This file is only the byte-level contract.

---

## 1. Object IDs

| Kind | Prefix | Kind byte | ID computation |
|---|---|---|---|
| Chunk | `c` | 1 | `BLAKE3(plaintext)` (no kind byte, so Bao outboards verify against it) |
| Manifest | `m` | 2 | `BLAKE3(0x02 ‖ cbor)` |
| Tree | `t` | 3 | `BLAKE3(0x03 ‖ cbor)` |
| Commit | `k` | 4 | `BLAKE3(0x04 ‖ cbor)` |

- Hash output: 32 bytes.
- **Text form:** `<prefix>_<base32>`. The base32 is RFC 4648, lowercase, no padding, 52 characters, so a full ID is 54 characters.
- **Short form:** the first 14 characters. Display only; never stored.
- **Encrypted repositories** (not in v1) will use keyed BLAKE3 for all kinds. They will be distinguished by the chunk flags bit and the repository config, not by a different ID format.

## 2. Structured object encoding

CBOR (RFC 8949) with these restrictions, which make encoding deterministic:

- **Positional arrays only.** No maps anywhere.
- Definite lengths only.
- Integers in shortest form.
- Byte strings for hashes and names; text strings for human text.
- **Element 0 of every object is the format version (`1`).** Readers must reject unknown versions.

### Manifest: 5-element array

| # | Field | Type |
|---|---|---|
| 0 | version | uint (1) |
| 1 | size | uint (total file bytes) |
| 2 | profile | text (`"doc"` or `"large"`) |
| 3 | chunks | array of `[hash: bytes(32), len: uint]` |
| 4 | children | array of `[manifest_hash: bytes(32), len: uint]` |

- At most one of `chunks` and `children` is non-empty. Both are empty for an empty file.
- A manifest holds at most **16,384** refs. Larger files use child manifests, recursively.
- Location hints (`ARCHITECTURE.md` §4.2) are **not** part of this encoding. They will live in a sidecar.

### Tree: 2-element array

| # | Field | Type |
|---|---|---|
| 0 | version | uint (1) |
| 1 | entries | array of entry |

Entry, a 6-element array:

| # | Field | Type |
|---|---|---|
| 0 | name | bytes (raw filename, no `/`, not `.` or `..`) |
| 1 | kind | uint: 0 file, 1 directory, 2 symlink |
| 2 | mode | uint: permission bits (`st_mode & 0o7777`) |
| 3 | size | uint: file size; 0 for dirs and symlinks |
| 4 | target | bytes: manifest hash (file), tree hash (dir) or link target (symlink) |
| 5 | mtime_ns | int (ns since epoch) for files; null for dirs and symlinks |

- Entries are sorted by `name` in byte order, strictly increasing. Readers must reject unsorted or duplicate entries.
- *Reserved:* splitting large directories into prolly trees (`ARCHITECTURE.md` §4.3) will use a new version number. v1 trees are single nodes.

### Commit: 9-element array

| # | Field | Type |
|---|---|---|
| 0 | version | uint (1) |
| 1 | tree | bytes(32) |
| 2 | parents | array of bytes(32) |
| 3 | author | `[kind: uint (0 human, 1 agent, 2 device, 3 system), id: text, name: text, version: text or null]` |
| 4 | session | uint or null |
| 5 | time | text (RFC 3339, UTC) |
| 6 | message | text |
| 7 | meta | array of `[key: text, value: text]`, sorted by key, then value |
| 8 | signature | null in v1 (reserved for Ed25519) |

## 3. Stored object frame

Chunks **and** structured objects are stored in this frame. Structured objects use the pipeline `[zstd(3)]`. All integers are little-endian.

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `"LGC2"` |
| 4 | 1 | version = 1 |
| 5 | 1 | flags: bit0 encrypted (must be 0 in v1), bit1 has Bao outboard, other bits 0 |
| 6 | 2 | reserved = 0 |
| 8 | 4 | `frame_size`: plaintext bytes per frame |
| 12 | 8 | `raw_len`: total plaintext bytes |
| 20 | 2 | `pipe_len` |
| 22 | `pipe_len` | pipeline: CBOR array of `[name: text, param: int]` |
| … | 4 | `frame_count` = ceil(`raw_len` / `frame_size`), or 0 if `raw_len` = 0 |
| … | 12 × count | frame table: `(offset: u64, stored_len: u32)`, offsets from data start |
| … | … | frame data |

- **Encoding a frame:** apply the pipeline stages in order to that frame's plaintext slice.
- **Decoding a frame:** apply the inverse stages in reverse order.
- Each frame decodes independently, which is what allows range reads.

### Pipeline stages (v1)

| Name | Param | Transform |
|---|---|---|
| `"bg"` | n (1–16) | Byte grouping. The first ⌊L/n⌋·n bytes are rearranged into n planes (plane p = bytes p, p+n, p+2n, …); the remaining L mod n bytes are appended unchanged |
| `"zstd"` | level (−7…22) | A zstd frame (RFC 8878) holding exactly the frame's bytes |

**Writer policy (not part of the format):**
- Doc-profile chunks are a single frame. Large-profile chunks use 256 KiB frames.
- If the pipeline would save less than 5% on the first frame, the writer stores an empty pipeline.

## 4. Pack files

Stored frames under **1 MiB** are packed. Larger frames are stored loose (§5). A pack is immutable, and its key is `packs/<BLAKE3 of the whole pack, 64 hex chars>.pack`. All integers are little-endian.

| Part | Contents |
|---|---|
| header (8 B) | magic `"LGP1"`, version `1`, 3 reserved zero bytes |
| data | stored frames (§3), concatenated |
| index | `count: u32`, then `count` × 45-byte entries: `kind: u8` (§1 kind byte), `hash: [32]`, `offset: u64` (from start of pack), `len: u32` |
| footer (48 B) | `index_offset: u64`, `index_len: u32`, `index_hash: [32]` = BLAKE3(index bytes), magic `"LGPE"` |

- Index entries are sorted by (kind byte, hash).
- **Readers must check:**
  - the footer magic;
  - that `index_offset + index_len + 48 == file size`;
  - `index_hash`.

  A pack that fails these checks is reported and skipped, never fatal to the repository.
- Each object read from a pack is still verified against its own ID (§1).
- The same object may appear in more than one pack (after compaction). Any copy is valid.
- **Writer policy:** target pack size 32 MiB.

## 5. Repository layout (local backend)

```
<folder>/.ledger/
  FORMAT              "1\n"
  lock                exclusive advisory lock held by any process using the repository
  meta.db             SQLite: refs, events, scan_cache, sessions, settings (e.g. horizon)
  objects/packs/<64 hex chars>.pack            packed small objects (§4)
  objects/<hh>/<62 hex chars>.<prefix>         loose large objects
```

- `hh` is the first two hex characters of the hash.
- Objects are immutable and written by temp-file plus atomic rename.

## 6. Event log hash chain

```
event_hash(n) = BLAKE3( event_hash(n-1) ‖ utf8("{seq}\n{time}\n{kind}\n{payload}") )
event_hash(0) = 32 zero bytes
```

`seq` starts at 1 with no gaps. Verification recomputes the whole chain; any edited, inserted or removed event fails.

## 7. Durability rules

Writers must follow this order. A crash at any point then leaves every ref, and every scan-cache entry, pointing at data that is on disk.

1. Write the objects, then **sync** them (fsync files and their directories, or the backend's equivalent).
2. Only then update the scan cache, or move a ref by compare-and-swap.
3. **GC compaction:** write and sync the new pack **before** deleting the old one.

Retention never rewrites commits. The oldest retained commit (the *horizon*) is stored in `settings`, and readers treat its parents as pruned.

## 8. Test vectors

| Input | Output |
|---|---|
| Chunk `b"hello"` | `c_5khrmpntq2bjexseshc6ldklwnig56gbj23yvbxjbdcwestheahq` (hex `ea8f163db38682925e4491c5e58d4bb3506ef8c14eb78a86e908c5624a67200f`, the standard BLAKE3 of "hello") |
| Manifest {size 5, "doc", [hello, 5]} CBOR | `85010563646f6381825820ea8f163d…67200f0580` |
| ↳ ID | `m_6lx6z423w53l4imn7l432gvtv42teedrsq2ipr6cypsyrgzrscpq` |
| Tree {hello.txt, file, 0644, 5, manifest above, mtime 1.7e18} ID | `t_xdnsjckxnka6kxz3vxkvwjwztae5s5v3tbeohmed7dj44iwmqo3q` |
| Commit {tree above, no parents, human alice, "2026-01-01T00:00:00.000Z", "first"} ID | `k_sb27nz4njzqbuonjuxtxn7oxqqgvnvsdc5mngveo2uof75vie4ra` |
| Frame of `b"hello"`, requested `[zstd(3)]` (dropped: too small) | `4c474332 01 00 0000 05000000 0500000000000000 0100 80 01000000 0000000000000000 05000000 68656c6c6f` |

The full hex for every vector is in `tests/format_vectors.rs`.
