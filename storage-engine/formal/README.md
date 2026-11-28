# Formal verification of Ledger

This directory holds the protocol models for the requirements in
`REQUIREMENTS.md` (§16). The code-level proofs (Kani) live next to the code
they prove, in `crates/ledger-core/src/kani_proofs.rs`.

| What | Tool | Where |
|---|---|---|
| Snapshot commit protocol | TLA+ / TLC | `tla/Snapshot.tla` |
| GC, compaction, retention | TLA+ / TLC | `tla/Gc.tla` |
| Restore protocol | TLA+ / TLC | `tla/Restore.tla` |
| Decoders (ROB-1, ROB-2) | Kani (bounded model checking) | `crates/ledger-core/src/kani_proofs.rs` |
| Undefined behaviour in decoder tests | Miri | see below |

Each `.tla` file starts with a header listing the requirement IDs it checks,
what is modelled and what is abstracted away, and the bounds of its standard
configuration.

## Running

```sh
formal/check.sh            # every model and mutation check (~10 min on 4 cores)
formal/check.sh --quick    # skips the full GC run (~6 min of the total)
formal/check.sh Restore    # only configs whose name contains "Restore"
```

The script needs Java 11+. It uses `$TLA2TOOLS` if set, otherwise
`formal/tools/tla2tools.jar`, which it downloads on first use from the TLA+
GitHub release `v1.8.0` and checks against a pinned SHA-256. (Maven Central
does not host `tla2tools` under `org.lamport`; the GitHub release asset is the
official distribution.) The state queue lives in `$TMPDIR`; the full GC run
needs about 1.5 GB there.

`cargo test -p ledger-core --test formal_findings -- --ignored` runs the same
script from `cargo test` (ignored by default: it needs Java and takes minutes).

Kani:

```sh
cargo install --locked kani-verifier && cargo kani setup   # once
cd storage-engine && cargo kani -p ledger-core             # all harnesses
```

The Kani harnesses are compiled only under `cfg(kani)`, so they cost nothing
in normal builds.

## How the models abstract the system

- **Storage.** A store file has three independently persisted pieces: its
  data, its directory entry, and its directory's entry in the store root.
  Each is *absent*, *volatile* (page cache only) or *durable*. The OS may
  persist any volatile write at any moment, in any order. **SIGKILL** loses
  process state only; **power loss** additionally loses every volatile
  write. A file whose entry survives without its data is *torn*.
- **Metadata** (refs, scan cache, horizon, sessions) is SQLite in WAL mode
  with `synchronous=FULL`: each transaction is modelled as one atomic,
  durable step. A compare-and-swap reads and writes the ref in one step.
- **Objects** are opaque; packs are content-addressed (`Gc.tla` identifies a
  pack by its set of objects, which over-approximates key collisions; see the
  first finding for why collisions are real).
- **Nondeterminism replaces heuristics**: what a snapshot contains, which
  manifests the scan cache matches, which packs fall under the compaction
  threshold, when time passes, and when crashes happen are all free choices,
  so every combination within the bounds is checked.
- **Out of scope** (assumed): `init`'s own durability (the store root and
  `.ledger/` exist durably), the repository lock's correctness (CON-1; the
  snapshot model also checks CON-2 with the lock removed), filesystem
  rename atomicity, and SQLite's own crash safety.

## Results

All three protocol models pass, at these bounds, for the code as it is
after the fixes below:

| Config | Checks | Bounds | Distinct states | Time (4 cores) |
|---|---|---|---|---|
| `Snapshot` | DUR-1, DUR-2, DUR-3, DUR-6, CON-2 | 1 process (lock), 2 objects, 3 runs (each any subset, commit or probe), 2 crashes of either kind | 4,028,290 | ~75–130 s |
| `SnapshotCon` | CON-2 | 2 processes, **no lock**, 1 object, 2 runs, 1 crash | 49,988 | 3 s |
| `Gc` | DUR-5/GC-1, DUR-2, GC-2, GC-3, GC-4 | 3 snapshots, 2 GC runs (dry or real, any keep_days), 1 session, 2 time steps, 1 crash | 12,882,459 | ~6 min |
| `Restore` | DUR-4, RES-4, DUR-7, RES-1 | 3 paths × 3 contents, 3 restores (any target), 2 snapshots, 2 user edits, 2 crashes | 420,252 | 9 s |

`SnapshotCon` checks only CON-2: with two writers and no lock, two processes
can write the same temp file name for the same object, which the model's
per-object state cannot represent faithfully (the real code uses distinct
temp names per process).

### Mutation checks

A model that never fails proves nothing. For each property, a deliberate
protocol mutation (a `Flags` value in the config) must produce a
counterexample against that property. `check.sh` fails if one does not. The
`Orig*` flags restore the code as it was before the fixes (see Findings).

| Config | Mutation | Violates |
|---|---|---|
| `Snapshot_OrigReuse` | pre-fix code: objects reused via `has()`/`put` are not synced | DUR-1 |
| `Snapshot_OrigNoRootSync` | pre-fix code: a new loose directory's entry in the store root is never synced | DUR-1 |
| `Snapshot_NoFsyncBeforeRename` | `put` renames the temp file without fsyncing it | DUR-3 (torn object visible) |
| `Snapshot_CacheBeforeSync` | scan cache updated before the store sync | DUR-2 |
| `Snapshot_CasBeforeSync` | ref moved before the store sync | DUR-1 |
| `Snapshot_IgnoreWriteError` | a failed store write is skipped and the snapshot goes on | DUR-6 |
| `Snapshot_SkipDirSync` | sync fsyncs files but not their directories | DUR-1 |
| `SnapshotCon_PlainRefWrite` | ref written without compare-and-swap (no lock) | CON-2 (lost update) |
| `Gc_OrigCompaction` | pre-fix code: all-live packs are compacted and the old key deleted unconditionally | GC-1 |
| `Gc_OrigCache` | pre-fix code: GC leaves scan-cache entries for unreferenced manifests | DUR-2 |
| `Gc_OrigCacheCommit` | same, checking the consequence: the next snapshot commits a missing chunk | GC-1 (DUR-1) |
| `Gc_OrigDryRun` | pre-fix code: a dry run writes the proposed horizon, then restores it | GC-3 |
| `Gc_DeleteBeforeFsync` | compacted pack written and indexed but fsynced only after the old packs are deleted | DUR-5 / GC-1 |
| `Gc_NoGrace` | the grace period is ignored | GC-4 |
| `Gc_IgnoreSessions` | retention ignores open sessions | GC-2 |
| `Restore_SkipCheckpoint` | no pre-restore checkpoint | DUR-4 |
| `Restore_CheckpointAfterApply` | checkpoint taken after the first change | RES-4 |
| `Restore_NoFsyncBeforeRename` | restored file renamed into place without fsync | DUR-7 |
| `Restore_ConcurrentEdits` | (environment, not a mutation) a writer changes the folder during the restore | RES-4: see finding 5 |

Each mutation is found within seconds; the counterexamples are 6–20 steps.

## Findings

Every counterexample against the real protocol was turned into a failing
regression test, then fixed (commit "Fix four durability/GC bugs found by
the TLA+ protocol models"). Tests 1–3 are in
`crates/ledger-core/tests/formal_findings.rs`, test 4 in `store.rs`.

1. **GC deleted live objects when re-compacting a compacted pack** (GC-1,
   DUR-5; data loss without any crash). Compaction writes live entries in
   index order, and a pack's key is the hash of its bytes, so compacting an
   all-live pack that an earlier GC produced rewrites the identical key.
   `put` sees the key exists; GC then deletes "the old pack", which is the
   only copy. Small packs fall below the 50 % live-share threshold even when
   fully live, because the threshold counts the index and footer as garbage,
   so this happened on the second `gc` of a small repository.
   *Fix:* never compact a pack without garbage, and never delete a pack that
   holds the only indexed copy of a live object. *Test:*
   `recompacting_a_compacted_pack_keeps_its_objects`.
2. **The scan cache could outlive the chunks it relies on** (DUR-2, then
   DUR-1). `ledger status` (a probe snapshot), or a snapshot that crashed
   between its cache update and its CAS, leaves cache entries for manifests
   no commit uses. GC may delete their chunks (old, loose) while keeping the
   manifest (in a young pack). The next snapshot reuses a cached manifest if
   the manifest is present, without checking its chunks, and commits a file
   whose content is gone. *Fix:* GC durably drops cache entries for non-live
   manifests before deleting anything. *Test:*
   `gc_never_leaves_the_scan_cache_pointing_at_deleted_chunks`.
3. **A crash during `gc --dry-run` made the dry run's pruning permanent**
   (GC-3). The dry run stored the proposed horizon, marked, then stored the
   old horizon back. *Fix:* mark takes the horizon as a parameter; a dry run
   writes no metadata. *Test:* `dry_run_gc_does_not_write_the_metadata`
   (holds the database write lock from another connection: any write fails).
4. **Power loss could remove deduplicated objects after the ref moved**
   (DUR-1). An object renamed into place by an earlier process that was
   killed before its sync is visible, so `has()` / `put` reuse it, but
   `sync` only fsynced the directories of files *this* process wrote.
   Separately, the entry of a newly created loose-object directory in the
   store root was never fsynced. *Fix:* `LocalBackend` records the
   directories of objects it finds (an existing key in `put`, `exists`, and
   the pack listing at open) and syncs them, and syncs each directory's
   parents up to the store root. *Test:*
   `sync_covers_reused_objects_and_new_directories`. (Power loss itself
   cannot be produced in a test, L-6; the test checks the sync plan.)
5. **A write during a restore can be lost** (RES-4, DUR-4 under adversary 4
   of §1). `Restore_ConcurrentEdits`: the user or an agent writes path P
   after the pre-restore checkpoint has read it and before the restore
   replaces or removes P; that write is in no commit. This is a
   time-of-check-to-time-of-use window that no ordering of the current
   steps closes (re-checking P's stat just before the rename only narrows
   it). **Not fixed**; recorded as known limitation L-14 in
   `REQUIREMENTS.md`, with the mitigation. With a quiescent folder the
   restore model passes.

## Code-level proofs (Kani)

Kani 0.68.0 (CBMC 6.11.0) installed with `cargo install --locked
kani-verifier` and `cargo kani setup`; both downloads from GitHub releases
went through. Harnesses in `crates/ledger-core/src/kani_proofs.rs`, run with
`CARGO_TARGET_DIR=/dev/shm/kani-target cargo kani -p ledger-core -Z stubbing`
(the stubs replace backtrace capture and error-message formatting, which
cannot change a decoder's control flow).

| Harness | Property | Bound | Result |
|---|---|---|---|
| `outboard_group_range_all_u64` | `group_range`: no overflow; start aligned, end ≤ raw_len | **all** u64 triples | ✅ proved (0.3 s) |
| `outboard_tree_step_all_sizes` | one step of the outboard tree walk (`left_subtree_len`, offsets, pre-order indices, `node_offset`): split strictly inside, no overflow | **all** subtrees of chunks ≤ 2³² bytes | ✅ proved |
| `outboard_needed_nodes_rejects_overlong_claims` | `needed_nodes` returns nothing for claims > 2³² | all u64 | ✅ proved |
| `outboard_needed_nodes_small_trees` | node indices ascending and inside the outboard | raw_len ≤ 6 groups, any range | ⏱ not finished in 10 min (covered by `outboard_node_arithmetic_on_enumerated_ranges`, 0–40 groups) |
| `frame_parse_header_any_short_input` | no panic; frame table ≤ input/12 (ROB-2); raw_len ≤ 2³² | every input ≤ 40 bytes | ⏱ did not finish in 10 min |
| `frame_parse_header_hostile_claims` | same, valid prefix, symbolic claims and CBOR pipeline | pipeline ≤ 12 bytes, 2 frames | ⏱ not finished |
| `frame_header_len_any_prefix` | no overflow | every prefix ≤ 32 bytes | ⏱ not finished |
| `pack_index_entries_any_input` | no panic; entries × 45 + 4 = len | ≤ 2 entries | ⏱ not finished |
| `pack_footer_any_input` | footer checks never panic | ≤ 50 bytes | ⏱ not finished |
| `outboard_parse_header_any_input` | no panic; raw_len ≤ 2³² | ≤ 24 bytes | ⏱ not finished (2 × 10 min) |

The three arithmetic proofs cover the whole input space: together they show
the outboard tree arithmetic used by `needed_nodes`, `verify_range` and
`build` cannot overflow at any depth for any length claim. The byte-level
harnesses are written and compile, but symbolic execution did not finish
within 10 minutes each on this (heavily shared, 4-core) machine: the cost
is in `anyhow`'s error construction and drop glue, and in `ciborium`'s
generic decoder for the pipeline. They are kept as the next step (smaller
bounds or a dedicated `--solver kissat` run). **For those decoders ROB-1 and
ROB-2 therefore still rest on tests, not proofs**:
`tests/decoder_enumeration.rs` (new, structured exhaustive enumeration:
every 0–2-byte input and every truncation, every pipeline of up to 2 bytes
plus valid and near-valid ones, crossed with boundary values of every
length field; every outboard version/group byte with boundary lengths;
outboard ranges at every edge for chunks of 0–40 groups; pack indexes with
boundary counts, every truncation and every kind byte), and the existing
random/mutation tests in `tests/decoders.rs`.

## Miri

`rustup component add miri rust-src --toolchain nightly-2026-08-21` (the
toolchain Kani installed), then

```sh
CARGO_TARGET_DIR=/dev/shm/miri-target MIRIFLAGS=-Zmiri-disable-isolation \
  cargo +nightly-2026-08-21 miri test -p ledger-core --lib -- \
  outboard:: id:: objects:: chunker:: store::tests::key_roundtrip \
  frame::tests::byte_group frame::tests::xor_is
```

Result: 16 tests (chunker 4, frame byte-grouping and XOR 2, id 4, objects CBOR decoders 5, outboard 1) pass with no undefined behaviour; the outboard tests that hash many lengths are too slow under Miri to finish within this session. Tests that reach zstd cannot run under Miri (it cannot call the
C library: "can't call foreign function `ZSTD_createCCtx`"), so frame
encode/decode round trips, packs and the integration tests are excluded.
Miri checks for undefined behaviour on the executed paths only; it is not a
proof and adds nothing for the `unsafe`-free decoders beyond confirming
that.

## Next

- **Sync protocol model** (SYNC-1, SYNC-2, SYNC-4): two replicas, concurrent pushes with ref CAS (`specs/formats.md` §12), interrupted transfers, crash at every step; invariant "a remote ref implies its full closure is durable on the remote".
- Get the byte-level Kani harnesses to finish (smaller bounds, `--solver kissat`, or stubbing the CBOR reader for the frame-table harness).
- RES-3 path confinement (Kani over the path helpers), RES-7 in the restore model.
