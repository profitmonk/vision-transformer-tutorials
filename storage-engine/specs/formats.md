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
- **Encrypted repositories** use keyed BLAKE3 for all kinds (§11.3). They are distinguished by the frame flags bit and `FORMAT`, not by a different ID format.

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
| 2 | profile | text (`"doc"`, `"large"` or `"tensor"`; see §3.2) |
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
| 5 | 1 | flags: bit0 encrypted (0 in unencrypted repositories; see §11.4), bit1 reserved for "has Bao outboard" (v1 writers leave it 0; see §9), other bits 0 |
| 6 | 2 | reserved = 0 |
| 8 | 4 | `frame_size`: plaintext bytes per frame |
| 12 | 8 | `raw_len`: total plaintext bytes. Readers must reject values over 2³² (4 GiB); no writer produces objects near that size |
| 20 | 2 | `pipe_len` |
| 22 | `pipe_len` | pipeline: CBOR array of `[name: text, param: int]` (`param` is bytes(32) for `"xor"`, §3.1) |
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
| `"xor"` | base: **bytes(32)**, a chunk hash | Delta against a base chunk (§3.1). Byte i of the frame is XORed with byte i of the base chunk's plaintext at the same chunk offset; where the base is shorter, bytes are unchanged (XOR with 0) |

The stage list is a registry: adding a stage is not a format change. Readers that don't know a stage must reject the chunk (they do: `"xor"` was added after `"bg"` and `"zstd"`, and older readers fail on it rather than misdecode).

**Writer policy (not part of the format):**
- Doc-profile chunks are a single frame. Large- and tensor-profile chunks use 256 KiB frames.
- If the pipeline would save less than 5% on the first frame, the writer stores an empty pipeline. For a delta pipeline this drops the `xor` stage too.

### 3.1 Delta chunks

A chunk whose pipeline starts with `["xor", base]` is a **delta chunk**; `base` is the 32-byte hash of another chunk (ID kind `c`). Example pipeline, 52 bytes of CBOR:

```
83                                         array(3)
   82 63 786f72 5820 <32-byte base hash>   ["xor", h'…']
   82 62 6267 02                           ["bg", 2]
   82 64 7a737464 03                       ["zstd", 3]
```

Rules:

1. `"xor"` may only be the **first** stage, and appears at most once. Readers reject it anywhere else, or with a param that is not exactly 32 bytes.
2. **Decoding frame i** (plaintext offset `s = i · frame_size`, length `L`): undo the other stages as usual, then XOR the result with base plaintext bytes `[s, s+L)`, clipped to the base's length.
3. The reader obtains the base's plaintext by decoding the base chunk (recursively, if it is itself a delta) and **verifies it against the base hash before using it**. The decoded delta chunk is then verified against its own ID, as for every chunk.
4. **Chain depth** is the number of delta hops from a chunk to a chunk without `"xor"`. It is at most **4**. Writers never create a deeper chain (they store the chunk without delta instead); readers refuse to follow more than 4 hops. This bounds read amplification and rules out cycles.
5. A delta chunk's plaintext is at least **1 MiB** (1,048,576 bytes). GC and verify rely on this: to find delta bases, they read the header of every live chunk of at least 1 MiB, whatever the profile of the manifest that references it (identical bytes in another file share the stored delta chunk). The header's first 128 bytes always contain the whole pipeline for the stages above (the longest prefix, `[xor, bg, zstd]`, is 74 bytes), so this is one small ranged read.
6. A base is **reachable** whenever a reachable delta chunk names it. GC must never delete it.

**Writer policy (not part of the format):** deltas are only written for tensor-profile files (§3.2), against the chunk at the same offset from the data origin in a *base file*: the previous version of the same path, else a tensor-profile file of the same size in the parent snapshot, else one in the current snapshot. A delta is kept only if it is at least 10% smaller than the same chunk encoded without delta.

### 3.2 Tensor-profile chunking (writer policy)

Manifests with profile `"tensor"` were cut into **fixed 4 MiB chunks**, not content-defined ones, so that a fine-tune's chunks line up byte for byte with its base model's. Boundaries are at `origin + k · 4 MiB` (k may be negative), clipped to `[0, size]`:

- For `*.safetensors`, `origin` = 8 + the little-endian u64 in the first 8 bytes (the start of the tensor data), provided that value is at most 100,000,000, `origin ≤ size`, and byte 8 is `{`. The JSON header is then its own chunk(s), and data chunks align even if a fine-tune's header has a different length.
- Otherwise `origin` = 0.

Readers never need this rule: a manifest lists its chunks and their lengths. Only base selection uses it, to find which base chunk lines up with which chunk.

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
<folder>/.ledger/     (or an external store directory, §10)
  FORMAT              "1\n" ("1+enc\n" for an encrypted repository, §11)
  keys                wrapped master key of an encrypted repository (§11.2)
  lock                exclusive advisory lock held by any process using the repository
  meta.db             SQLite: refs, events, scan_cache, sessions, settings (e.g. horizon)
  .metadata_never_index   empty; tells Spotlight not to index the store (PLAT-7)
  MACHINE             optional: id of the only machine allowed to open this store (§10)
  BINDING             external stores only: copy of the registry entry (§10)
  tmp/                restore staging and the filename-rules probe; emptied by restore
  objects/packs/<64 hex chars>.pack            packed small objects (§4)
  objects/<hh>/<62 hex chars>.<prefix>         loose large objects
  objects/<hh>/<62 hex chars>.c.obao           Bao outboard of a multi-frame chunk (§9)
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
| Delta base: 64 bytes `(7·i) mod 256`, i = 0…63 | `c_sgdz5pu4xqnqhz6rj3vqkkwohml4mzsbmcmlkrpswbymqyslzffa` |
| Delta target: the base with byte 10 `^= 0x01` and byte 41 `^= 0x80` | `c_o5fgiqyhjdv5iuvdrdgemeg6vwluo53azm57purvvenvhm2lg46a` |
| ↳ stored as a delta, `[xor(base), bg(2), zstd(3)]`, one frame: header through `frame_count` | `4c474332 01 00 0000 40000000 4000000000000000 3400 83 8263786f725820 91879ebe…624bc94a 82626267 02 82647a737464 03 01000000` |
| ↳ full frame (decoders must accept it; encoders need only match the header, since zstd output may vary by version) | `…01000000 0000000000000000 1a000000 28b52ffd20408d00…60c39ac008` |
| Outboard (§9) of the 40,000 bytes `i mod 251` (chunk `c_ztjswrkeujgfb67pwje6ccupz3ocnytzjr46xcsevudddpyh6u7q`) | 144 bytes: header `4c474f31 01 04 0000 409c000000000000`, then 2 nodes: root's children `1e03bf36…f343d857 ‖ 083663d9…93d5045b`, then the left child's children `5384f9b3…29749ab1 ‖ f406632e…32cf949d` |

The full hex for every vector is in `tests/format_vectors.rs`.

## 9. Bao outboards (verified range reads)

Added in v1 without a version bump: older repositories simply have no outboards, and readers fall back to full-chunk verification. Rationale: `ARCHITECTURE.md` §3.1.

An outboard holds the interior nodes of a chunk's BLAKE3 tree, so a reader can verify any byte range against the chunk ID without hashing the rest of the chunk.

**Key:** the chunk's loose key (§5) plus `.obao`: `<hh>/<62 hex chars>.c.obao`. It is not an object: it has no ID of its own, is not in pack indexes, and its key never parses as an object key (the suffix after the last `.` is not a one-letter kind prefix). It is stored loose whether the chunk is loose or packed.

**Which chunks have one (writer policy):** chunks stored with more than one frame, i.e. large-profile chunks over 256 KiB. The outboard is written before its chunk. The frame flag bit1 is **not** set (frames are immutable, so chunks written before outboards can never carry it); a reader learns whether an outboard exists by fetching it. All integers little-endian.

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `"LGO1"` |
| 4 | 1 | version = 1 |
| 5 | 1 | `group_log`: leaves are 2^`group_log` BLAKE3 chunks (1 KiB each). v1: **4** (16 KiB); readers reject other values |
| 6 | 2 | reserved = 0 |
| 8 | 8 | `raw_len`: plaintext length of the chunk; must equal the frame's `raw_len` |
| 16 | 64 × (G − 1) | parent nodes, where G = max(1, ceil(`raw_len` / 16 KiB)) |

**Tree.** The standard BLAKE3 tree, cut off at 16 KiB groups. A subtree of length L > 16 KiB has a left child of `left_subtree_len(L)` bytes (the largest power-of-two number of 1 KiB chunks that is less than L) and a right child of the rest; a subtree of ≤ 16 KiB is a leaf. Each parent node is `left_cv ‖ right_cv` (32 + 32 bytes). Nodes are in **pre-order**: a node, then its left subtree, then its right subtree, so node 0 is the root's children. The body is byte-identical to a `bao-tree` pre-order outboard with block size 4.

**Verifying `[start, end)`:**
1. Round out to group boundaries: `gs = ⌊start / 16 KiB⌋ · 16 KiB`, `ge = min(raw_len, ⌈end / 16 KiB⌉ · 16 KiB)`.
2. Fetch the frames (§3) covering `[gs, ge)` and the parent nodes of every subtree that overlaps it (one root-to-leaf path per end, plus everything between).
3. Walk from the root. At a parent node, `merge(left_cv, right_cv)` must equal the expected value: the chunk hash at the root (BLAKE3 root flag), else the chaining value from the parent above. Descend only into children that overlap `[gs, ge)`.
4. At a leaf, the chaining value of its bytes, hashed as a non-root subtree at its input offset, must equal the expected value. (If `raw_len` ≤ 16 KiB the leaf is the root and its bytes must hash to the chunk ID.)
5. Any mismatch, a bad header, or a `raw_len` that differs from the frame's is an integrity error. A missing outboard is not an error: verify the whole chunk instead.

A wrong `raw_len` only changes the assumed tree shape. It cannot make forged bytes pass, because every leaf is hashed at its input offset and every node is checked up to the root.

**Verification by `verify`:** rebuild the outboard from the chunk's plaintext and compare it byte for byte (this also checks that its root is the chunk ID).

**GC:** an outboard is live exactly when its chunk is live. GC deletes the outboards of unmarked chunks, subject to the same grace period as objects.

## 10. Store location: in-folder or external (PLAT-1)

Added in v1 without a version bump: the store's *contents* (§5) are unchanged; only where it lives and how it is found are new. Repositories made before this have an in-folder store and no `MACHINE` file, and open as before. Rationale: `ARCHITECTURE.md` §6.1.

**Per-machine data directory** (`D`), never inside a synced folder:

| Platform | `D` |
|---|---|
| any | `$LEDGER_DATA_DIR` if set and non-empty |
| macOS | `$HOME/Library/Application Support/Ledger` |
| other | `$XDG_DATA_HOME/ledger`, else `$HOME/.local/share/ledger` |

```
D/
  machine-id              32 lowercase hex chars + "\n": random, created once
  registry.lock           advisory lock serialising registry writes
  repos/<repo-id>.binding one registry entry per external store
  stores/<repo-id>/       default location of an external store (layout §5)
```

**Binding file** (registry entry, and the store's `BINDING` copy). UTF-8 text, `\n`-terminated lines, `key SP value`; the value runs to the end of the line. Paths are absolute and must be valid UTF-8 without line breaks (writers refuse others).

```
ledger-binding 1
repo-id <32 hex>                  random at init; names the store
folder <absolute canonical path>  the protected folder on this machine
folder-id <st_dev>:<st_ino>       decimal; the folder's identity at bind time
store <absolute canonical path>   the store directory
machine <32 hex>                  machine-id of the machine that made it
```

- The first line must be exactly `ledger-binding 1`. Unknown keys are ignored; missing required keys or a malformed `repo-id` make the entry invalid, and invalid entries are skipped.
- Written by temp file, fsync, rename, directory fsync; the store's `BINDING` before the registry entry. An init that crashes before the registry entry leaves an orphan store directory, never a half-registered repository.

**Finding a repository** from a start directory: walk up its ancestors. At each one, an in-folder `.ledger/` directory or exactly one registry entry whose `folder` equals it is the repository (the nearest wins); both, or several entries, is an error. If no ancestor matches, an entry whose `folder-id` equals an ancestor's `(st_dev, st_ino)` while its recorded `folder` no longer has that identity is taken to be the same folder, moved or renamed: its `folder` is updated (an event `moved` is logged). Opening an external store also requires its `BINDING` to name the same `repo-id`.

**`MACHINE`** (in the store, 32 hex + `\n`): if present, the store opens only on the machine whose `D/machine-id` matches. Written for every external store, and for an in-folder store created inside a synced folder. Not written for ordinary in-folder stores, which stay portable (e.g. on a USB disk).

**Pointer files are deliberately not used.** Nothing is written into the protected folder for an external store, so nothing Ledger-specific is ever synced between machines.

## 11. Encrypted repositories

Optional, per repository (`ledger init --encrypt`). Added in v1 without a version bump: unencrypted repositories and every vector in §8 are unchanged. Rationale and threat model: `ARCHITECTURE.md` §9; code: `crypto.rs`, `keys.rs`. Primitives, all from audited RustCrypto / BLAKE3 crates: **BLAKE3** (keyed mode and KDF mode), **XChaCha20-Poly1305** (`chacha20poly1305`), **XChaCha20** (`chacha20`), **Argon2id** (`argon2`, version 0x13).

An encrypted repository has `FORMAT` = `"1+enc\n"` (so readers without encryption support refuse it) and a key file `keys` (§11.2) next to it. Readers must refuse a repository whose `FORMAT` is `"1"` but which has a `keys` file, and, in an encrypted repository, must refuse any object whose flags bit0 is clear.

### 11.1 Key hierarchy

The **master key** is 32 bytes from the OS CSPRNG. It is never stored unwrapped. Subkeys are `BLAKE3-derive_key(context, master_key)`:

| Subkey | Context string | Use |
|---|---|---|
| `id_key` | `ledger 2026-11 object id key v1` | keyed BLAKE3 IDs (§11.3), keyed outboards (§11.5) |
| `enc_key` | `ledger 2026-11 frame encryption key v1` | XChaCha20-Poly1305 for frames and pipelines (§11.4) |
| `nonce_key` | `ledger 2026-11 frame nonce key v1` | keyed BLAKE3 PRF for nonces (§11.4, §11.5) |
| `outboard_key` | `ledger 2026-11 outboard encryption key v1` | XChaCha20 keystream for outboard nodes (§11.5) |
| `meta_key` | `ledger 2026-11 metadata encryption key v1` | XChaCha20-Poly1305 for metadata blobs leaving the device (§11.7) |
| `index_key` | `ledger 2026-11 index key v1` | reserved for the search index |

### 11.2 Key file (`.ledger/keys`)

Deterministic CBOR (§2 rules), mode 0600, written by temp file + fsync + rename + directory fsync:

```
[1, "ledger-keys", [wrapping, …]]
wrapping = [kind: text, kdf: array, nonce: bytes(24), wrapped: bytes(48)]
```

| `kind` | `kdf` | Key-encryption key (KEK) |
|---|---|---|
| `"passphrase"` | `["argon2id", 19, m_cost_kib, t_cost, p_cost, salt: bytes(16)]` | Argon2id(passphrase as UTF-8, salt, m, t, p, output 32 bytes) |
| `"recovery"` | `["blake3-derive-key"]` | `BLAKE3-derive_key("ledger 2026-11 recovery key wrapping v1", recovery_key)` |

- `wrapped` = XChaCha20-Poly1305(KEK, `nonce`, aad = `utf8("ledger keys v1 " ‖ kind)`, master_key): 32 bytes of ciphertext then the 16-byte tag. `nonce` and `salt` are random. A failed tag means a wrong secret.
- **Default Argon2id parameters:** m = 65,536 KiB (64 MiB), t = 3, p = 1 (RFC 9106 §4, memory-constrained profile). Readers reject m > 4 GiB, t or p of 0 or over 64, and Argon2 versions other than 19.
- The **recovery key** is 32 random bytes, shown once at init as 52 lowercase base32 characters (RFC 4648, no padding) in dash-separated groups of 4. It is not stored anywhere.
- Unknown `kind`s are skipped, so new backends (the planned macOS keychain wrapping, `"keychain"`, `kSecAttrSynchronizable = false` by default per PLAT-6) can be added without a format change. Any one wrapping unlocks; losing all of them loses the data (ENC-6).

### 11.3 Keyed object IDs

| Kind | Encrypted-repository ID |
|---|---|
| Chunk | `BLAKE3-keyed(id_key, plaintext)` (no kind byte, so keyed Bao outboards verify against it) |
| Manifest, tree, commit | `BLAKE3-keyed(id_key, kind_byte ‖ cbor)` |

Same text form, prefixes, keys and pack index layout as §1, §4 and §5. Manifests, trees and commits reference keyed IDs, and `xor` stages name keyed base IDs.

### 11.4 Encrypted object frame

The layout of §3, with flags = `0x01` (exactly; reserved bytes must be 0) and two fields sealed:

| Field | Encrypted content |
|---|---|
| `pipe_len`, pipeline | `pipe_len` covers the **sealed pipeline**: `seal(PIPELINE, cbor_pipeline)` |
| frame table | offsets and lengths of the **sealed frames** |
| frame data | each frame is `seal(i, encoded_frame_i)`, where `encoded_frame_i` is the output of the §3 pipeline (xor, bg, zstd) |

`frame_size` and `raw_len` stay in clear (range reads need them before decrypting anything). Sealing is the last encoding step and opening the first decoding step, so delta (§3.1) and compression operate on plaintext exactly as in unencrypted repositories.

```
seal(i, msg) = nonce ‖ XChaCha20-Poly1305(enc_key, nonce, aad, msg)        (ciphertext ‖ tag(16))
aad          = "LGE1" ‖ kind_byte(1) ‖ object_hash(32) ‖ frame_size u32le ‖ raw_len u64le ‖ i u32le   (53 bytes)
nonce        = BLAKE3-keyed(nonce_key, aad ‖ msg)[0..24]
i            = frame index, or 0xFFFFFFFF (PIPELINE) for the pipeline
```

Each sealed field is 40 bytes longer than its message. The longest pipeline prefix (`[xor, bg, zstd]`) is 114 bytes, within the 128-byte peek of §3.1 rule 5.

**Nonce uniqueness.** The nonce is a PRF of exactly the bytes being encrypted and of their AAD (a "synthetic" nonce). Two encryptions with equal `(aad, msg)` produce identical output, so no keystream is ever reused across different messages; two with different `(aad, msg)` share a nonce only on a 192-bit PRF collision (≤ q²/2¹⁹³ for q encryptions; 2⁻⁹⁷ at 2⁴⁸ frames). This holds whatever zstd emits, whether a chunk is (re)written as a delta or not, and across processes and devices, with no counter state. A nonce derived from `(chunk_id, frame_index)` alone would *not* be safe: the same chunk can legitimately be encoded to different bytes (another zstd version or level, delta against a different base after GC, compression dropped), which would reuse a nonce for a different message.

**Binding.** The AAD binds every frame to its object (kind and ID), position and the cleartext `frame_size` and `raw_len`. Every other header byte is checked exactly by the parser. Any single-byte modification of an encrypted object therefore fails to decode.

### 11.5 Keyed and encrypted outboards

The outboard of §9 is computed in BLAKE3 **keyed** mode under `id_key` (same tree shape and layout; chaining values and merges use the keyed IV, so the root equals the keyed chunk ID). At rest, the bytes after the 16-byte header are XORed with an XChaCha20 keystream: key `outboard_key`, nonce `BLAKE3-keyed(nonce_key, "LGO1" ‖ chunk_hash)[0..24]`, the byte at outboard offset `o ≥ 16` uses keystream byte `o − 16` (block counter starts at 0). Readers decrypt the nodes they fetch, then verify as in §9; no tag is needed because every node is checked against the keyed root. One nonce per chunk ID is safe: a chunk ID determines its outboard bytes.

### 11.6 Test vectors

Master key = 32 bytes of `0x42`.

| Input | Output |
|---|---|
| `id_key` | `1672d48b8ee69f526a3d175ba78ea49a33030df93aea8e82865892867bd1137d` |
| Chunk `b"hello"` keyed ID | `c_2mo5u7gdpa54yemyfcdfjifhqatlng6iwvpfoshi662iuwzgumka` |
| Manifest CBOR of §8, keyed ID | `m_l2y2j6u6vvbwgtv5ix4hio2lf5diht4lxu4gkp4mwqpoihhgk3rq` |
| Encrypted frame of `b"hello"`, requested `[zstd(3)]` (dropped), ID as above | `4c474332 01 01 0000 05000000 0500000000000000 2900` sealed pipeline `b7c0e6a7…248fa7` (24-byte nonce, `80` encrypted, tag) `01000000 0000000000000000 2d000000` sealed frame `b7b4b22e…539e98` |
| Keyed outboard of the 40,000 bytes of §8 (chunk `c_wjsenzzsmzdc4piidcfjjnjblfyuxtmgricaogqzswnpufydcyfa`) | header as in §8, nodes `41c78e77…`; stored (encrypted) nodes `9facfdd5…` |

Full hex in `tests/format_vectors.rs` (`encrypted_vectors`). Encryption is deterministic, so the whole frame is pinned. The AEAD and keystream bytes were cross-checked against libsodium.

### 11.7 Metadata leaving the device (ENC-7)

`meta.db` stays local and unencrypted (protect it with OS disk encryption). Metadata that a sync backend uploads (refs, the event log) must be sealed with `RepoKeys::seal_blob(context, plaintext)`: `nonce(24, random) ‖ XChaCha20-Poly1305(meta_key, nonce, aad = utf8(context), plaintext)`, where `context` names the blob (e.g. `"ref main"`) so one blob cannot be replayed as another. Commits, trees and manifests are already objects, hence encrypted.

### 11.8 What the storage backend can see (ENC-1)

**Visible:** ciphertext; keyed object IDs and each object's kind (pack index, loose key suffix); `raw_len` and `frame_size` of every object, stored frame lengths (approximate file sizes and per-frame compressibility); the number of objects of each kind (roughly how many file versions and directory versions exist, not which belongs where); pack sizes and modification times; the access pattern and timing of every read and write (which objects a restore or range read touches, that a delta chunk is read together with its base, when snapshots happen).

**Not visible:** file contents, file and directory names, the tree structure (which tree contains what), symlink targets, modes, mtimes, commit messages and authors, delta relationships (sealed pipelines), and any unkeyed hash of plaintext. Equal content in two repositories has unrelated IDs (ENC-4).

## 12. Remotes and the sync protocol (SYNC-1..8)

Code: `remote.rs` (layout, refs), `sync.rs` (protocol), `transfer.rs` (parallel transfers). Rationale: `ARCHITECTURE.md` §11. This section is written to be modelled (SYNC-1, SYNC-2, SYNC-4 in `formal/`).

### 12.1 Remote layout

A remote is a key space: a directory (`file:///abs/path`) or an S3 bucket and prefix (`s3://bucket/prefix`).

```
LEDGER-REMOTE          "ledger-remote 1\n"   format marker; readers refuse anything else
objects/…              exactly the local store's keys (§4, §5, §9):
  objects/packs/<64 hex>.pack
  objects/<hh>/<62 hex>.<prefix>
  objects/<hh>/<62 hex>.c.obao
refs/<name>            a ref object (§12.2); v1 uses only refs/main
refs/<name>.lock       file:// only: the ref's lock file (empty)
```

- Object keys and bytes are **identical** to the local store's: sync never re-encodes. Packs written by a push are new packs (§4 format, key = BLAKE3 of the pack) holding what the remote lacked.
- Small objects (stored frame < 1 MiB) are only ever packed and large ones only loose, on both sides. Presence of a small object is answered by the remote's pack indexes (read once per transfer: a LIST of `objects/packs/` and two ranged GETs per pack); of a large one by a HEAD.
- Sync adds **no metadata of its own** (no file names, sizes or paths). A ref names a commit ID, which in an encrypted repository is a keyed hash. The remote does see ref names, object sizes and counts.

### 12.2 Ref object

UTF-8, exactly two lines, each ending in `\n`:

```
ledger-ref 1
k_<52 base32 chars>
```

Readers reject any other first line, a non-commit ID, or extra content. Ref names: `[A-Za-z0-9._/-]`, no empty, `.` or `..` component, no component ending in `.lock`.

### 12.3 Ref compare-and-swap

`cas(name, expected, new)` sets the ref to `new` only if its current value is `expected` (`None` = absent), and otherwise fails without writing.

**`file://`**: open `refs/<name>.lock` (create if needed) and take an exclusive `flock` (released by the kernel if the process dies, so a crash never leaves the ref locked); read `refs/<name>`; if its commit ≠ `expected`, release and fail; else write `refs/.tmp-<name>-<pid>`, fsync, rename onto `refs/<name>`, fsync `refs/`, release. Readers read `refs/<name>` without the lock (rename is atomic).

**`s3://`**: the version token is the object's ETag. *Read* = `HEAD` for the ETag, then `GET` with `If-Match: <etag>` (repeated if it changed in between), so body and token agree. *Create* (`expected = None`) = `PUT` with `If-None-Match: *`. *Replace* = `PUT` with `If-Match: <token read with expected>`. HTTP 412 (or 409 for a concurrent conditional write, or 404 for a deleted ref) = moved: fail. When a remote is first initialised, its server is **probed**: `PUT refs/.cas-probe-<random>` with `If-None-Match: *` twice; the second must be refused, or the remote is refused (a server ignoring the headers would make every CAS unsafe).

**Consistency assumptions.**
- S3: strong read-after-write consistency for PUT, GET, HEAD and LIST (AWS since 2020; MinIO, R2, moto); conditional PUT atomic per key (AWS since 2024); a successful PUT is durable, so the backend's `sync` is a no-op.
- `file://`: POSIX rename atomicity, fsync durability, and `flock` honoured by every writer. True on local filesystems; on NFS only where locks are honoured; **not** across a folder replicated by a sync engine (one reason for §12.6).
- Both CAS forms accept an ABA sequence (A→B→A). Harmless: the ref is where the writer expected it, and I1 holds for any commit a ref names.

### 12.4 Invariants

- **I1 (closure):** a commit present in a remote, or retained in a local store, has its whole closure in that store. Writers store commits only after the rest of the closure is durable there.
- **I2 (refs):** every ref (remote `main`; local `main` and `remotes/<r>/main`) names a commit whose closure is durable in that store. This is DUR-1 / SYNC-1.
- Locally, "present" does not imply I1: GC can leave a pruned commit object inside a pack it keeps for other objects. Fetch therefore treats only **retained** commits (reachable from any ref, back to the horizon or a shallow commit) as complete. Trees, manifests and chunks carry no I1 promise: their presence skips a download, never the walk below them.
- Local GC roots are all refs, including `remotes/*/main`, so a fetched closure is kept until the remote is removed.

### 12.5 Protocol

**Push** (local `main` → remote `refs/main`), holding the repository lock:
1. Refuse if §12.6 applies. Initialise the remote if empty (marker, CAS probe). `R` := read `refs/main` (value and token). If `R` = `main`: done. If `R`'s commit is not local, or not an ancestor of `main`: **refuse** (diverged; never force; SYNC-2).
2. Commits to send: walk parents from `main`, stopping at commits the remote has (I1), the local horizon, and shallow commits.
3. Closure: walk each such commit's tree against its first parent's tree when that parent is on the remote or in this push (entries with equal IDs are skipped, their closure being covered), collecting trees, manifests (with child manifests), chunks, delta bases (from chunk headers, §3.1 rule 5) and the outboards of chunks over 256 KiB.
4. Upload what the remote lacks, many transfers in flight: large objects and outboards as loose keys (HEAD first); small objects read and verified locally, then packed into new ~32 MiB packs, each PUT once. A failed transfer is retried with exponential backoff while others proceed; if any object still fails, stop **without moving any ref**.
5. `sync` the remote. Upload the commits (one pack). `sync` again.
6. `cas(refs/main, R, main)`. If it fails: refuse ("someone else pushed"); the uploaded objects stay (unreferenced, or reused by the next push).
7. Set `remotes/<r>/main` := `main` (local CAS).

**Fetch** (remote `refs/main` → local `remotes/<r>/main`). Never touches the folder or `main` (SYNC-6).
1. Refuse if §12.6 applies. `T` := read `refs/main`. If `T` is retained locally: set the tracking ref, done.
2. Commits: walk parents from `T` while not retained locally; download, verify (§12.7) and hold each in memory. A parent the remote does not hold (pruned there) makes the commit **shallow**.
3. Trees then manifests, level by level; each level downloaded in parallel and verified before it is stored or read; diffed against the first parent's tree when that parent is retained locally or in this fetch.
4. Chunks: peek the header of each needed chunk ≥ 1 MiB for its delta base (recursively); download by delta level, bases first, so every delta chunk is verified through a local, verified base. A chunk over 256 KiB brings its outboard if the remote has one; it must equal the outboard rebuilt from the plaintext and is stored first. Packed objects are fetched as coalesced ranged GETs (gaps ≤ 256 KiB, ≤ 8 MiB per request); an object that fails inside a range is retried alone, so it can't fail its neighbours.
5. If anything failed: `sync` what arrived (all verified, so a rerun skips it) and stop without moving the tracking ref.
6. `sync`; store the commits; `sync`; record new shallow commits; `cas(remotes/<r>/main, old, T)`.

**Fast-forward** (explicit command): only if `main` is an ancestor of `remotes/<r>/main` (or `main`'s tree is empty) and the folder matches `main` exactly. Apply the diff with restore's atomic writes, CAS `main`, re-scan to verify. Otherwise the user restores `remotes/<r>/main` (a new commit on `main`; nothing is lost) or keeps working; merge is out of scope.

**Shallow commits** (setting `shallow`, space-separated commit IDs): log, verify, GC marking and ancestry checks stop there, as at the horizon.

**Transfer state** (SYNC-7): `<store>/sync-status`, rewritten about every 0.5 s and at the end: `operation`, `state` (`running`, `finished`, `failed`, `refused: remote moved`), `summary`, then one line `state<TAB>object<TAB>reason` per unfinished object (`queued`, `transferring`, `retrying` with attempt and reason, `failed` with reason). Read without the repository lock.

### 12.6 PLAT-4 / SYNC-8

`remote add`, push and fetch refuse when the folder, its store, or a `file://` remote directory is managed by a sync engine (`platform::sync_engine_for`), unless `--allow-cloud-folder` (on `remote add` it is recorded for that remote).

### 12.7 Verification on receipt (SYNC-3)

Every received frame is decoded and checked against its ID before it is stored (`ObjectStore::verify_raw`): structured objects by `BLAKE3(kind ‖ cbor)`, chunks by BLAKE3 of the plaintext, delta chunks decoded through their verified local base. A damaged remote pack index makes that pack unreadable (reported) and its objects missing.

### 12.8 Remote GC (not implemented)

A remote GC must treat every remote ref as a root, preserve I1, and keep unreferenced objects for a grace period longer than any push, since a push's objects are unreferenced until its ref CAS.
### 12.9 Keys on a remote (encrypted repositories, SYNC-9)

Two entries live beside the objects (under the remote's `objects/` key space, which object-key parsing ignores):

| Key | Contents |
|---|---|
| `keys/fingerprint` | `"<fingerprint>\n"`. The keyed chunk ID (§1, keyed mode) of the 32-byte string `ledger remote key fingerprint v1`, under the repository's ID key; or `plain` for an unencrypted repository. Identifies the key without revealing anything about it or about any content. |
| `keys/wrapped` | Encrypted repositories only: the repository's key file (§11.2), byte for byte. The master key inside is wrapped by Argon2id from the passphrase and by the recovery key, so the remote learns nothing it couldn't get by guessing passphrases offline. Choosing a strong passphrase is the user's protection here, as with any encrypted backup. |

Rules:
1. The first push to an empty remote writes `keys/wrapped` (if encrypted), then `keys/fingerprint`, and syncs both before any object.
2. Push and fetch read `keys/fingerprint` first and refuse if it differs from the local repository's. A remote without a fingerprint was written before this rule, holds plaintext objects, and is accepted only by unencrypted repositories.
3. `ledger init --join <url>` reads `keys/wrapped`, writes it as the new repository's key file, and unlocks it with the passphrase or recovery key before anything else. On failure it removes everything it created. It then adds the remote, fetches, and fast-forwards if the folder is empty.

Remote refs hold commit IDs, which are keyed and therefore opaque. The event log and `meta.db` never leave the device. Together with sealed objects, that is what ENC-7 requires of metadata that leaves the device.

