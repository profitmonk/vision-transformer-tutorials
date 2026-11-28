# Ledger — System Requirements

Status: **v1.0 draft** · Applies to engine commit `48a85a9` and later.

This document states what the system must guarantee, in numbered, testable requirements. For each requirement it says how the guarantee is verified and where it currently stands. `ARCHITECTURE.md` explains *why* the design looks the way it does; `specs/formats.md` defines the bytes. This file defines the **promises**.

## 0. Conventions

- **MUST / MUST NOT / SHOULD / MAY** follow RFC 2119.
- **IDs** are stable: `AREA-n`. Never renumber; retire an ID by marking it *withdrawn*.
- **Verification methods**:

| Code | Method |
|---|---|
| **T** | Automated test in `cargo test` (name given) |
| **T+** | Heavy or ignored test (`cargo test -- --ignored`) |
| **R** | Real-data scenario in `testing/run.py` |
| **F** | Formal model, exhaustively checked: a TLA+/TLC or Stateright model in `formal/` |
| **K** | Bounded proof of the Rust code (Kani), or Miri for undefined behaviour |
| **A** | Analysis or code review only (weakest; to be upgraded) |

- **Status**:
  - ✅ **verified** by at least one T/R/F/K method;
  - 🟡 **partial**: implemented, but verification is incomplete;
  - ⏳ **planned**: requirement accepted, not implemented;
  - ⚠️ **known violation**: a limitation documented in §15.

## 1. System model and definitions

| Term | Meaning |
|---|---|
| **Folder** | The directory tree a repository protects (its root contains `.ledger/`). |
| **Managed path** | A path under the folder that is not `.ledger/` at the root and is not excluded by `.ledgerignore`. |
| **External store** | A store kept outside the folder, found through the per-machine registry (`specs/formats.md` §10). The folder then contains no Ledger files. |
| **Placeholder** | A file or directory whose content a cloud provider has evicted (macOS `SF_DATALESS`, or a pre-Sonoma `.name.icloud` stub). Reading it would download it. |
| **Store** | The content-addressed object store (packs, loose objects, outboards) under `.ledger/objects`. |
| **Object** | A chunk, manifest, tree or commit, named by its ID (`specs/formats.md` §1). |
| **Durable** | Survives power loss: written and fsynced, including the containing directory. |
| **Closure(C)** | Commit C plus every tree, manifest, chunk, delta base and outboard reachable from it. |
| **Ref** | A named pointer to a commit (`main`), updated only by compare-and-swap. |
| **Retained commit** | A commit reachable from a ref without passing the retention horizon. |
| **Live object** | An object in the closure of some retained commit. |
| **Session** | A command run under `ledger run`, with a start commit, optional checkpoints, and an end commit. |
| **Crash** | Process death at any instruction (SIGKILL), or power loss at any point. |

The adversary model covers four things:
1. **Arbitrary crashes.**
2. **Arbitrary corruption** of any bytes in the store. Corruption must be *detected*, not prevented.
3. **Concurrent ledger processes** on the same repository.
4. **A folder whose contents change during any operation**, including a hostile agent that swaps files for symlinks, FIFOs or devices.

It does **not** cover a malicious user with write access to `meta.db` (§15, L-4).

---

## 2. Integrity (INT)

| ID | Requirement | Verify | Status |
|---|---|---|---|
| INT-1 | Every object returned to a caller (CLI output, restore, diff, verify) MUST have been checked against its ID: whole-chunk BLAKE3 for full reads, Bao verification for range reads. Unverified bytes MUST NOT reach a user's folder. | T `detects_corruption_in_loose_and_packed_objects`, `tampered_frame_fails_only_the_ranges_it_covers`, `tampered_outboard_fails`; K (planned) | 🟡 |
| INT-2 | Object IDs MUST be deterministic functions of content, as specified in `specs/formats.md` §1–2. Pinned test vectors MUST NOT change without a format version bump. | T `format_vectors::*`, `tree_roundtrip_and_determinism`, `commit_roundtrip_meta_sorted` | ✅ |
| INT-3 | Any modification, insertion or removal of an event in the log, other than truncation of the newest events, MUST be detected by `ledger verify`. | T `event_chain_detects_tampering` | ✅ (truncation: L-3) |
| INT-4 | A range read of file F at offset o and length n MUST return exactly bytes [o, o+n) of F's content in that commit, verified. | T `random_file_ranges_match_the_original`, `verified_range_reads_on_delta_chunks`, `range_reads_walk_child_manifests`; R `robot-*` | ✅ |
| INT-5 | `ledger verify` MUST re-hash every live object (through delta chains), check every outboard against its chunk, and report unreachable objects and damaged packs. It MUST NOT stop at the first damaged pack. | T `verify_detects_a_corrupt_outboard`, `truncated_newest_pack_degrades_gracefully` | ✅ |

## 3. Durability and crash consistency (DUR)

| ID | Requirement | Verify | Status |
|---|---|---|---|
| DUR-1 | At every instant, including after any crash, every ref MUST point to a commit whose closure is durable. | F `formal/tla/Snapshot.tla` (Dur1), `Gc.tla` (Gc1); T `sigkill_during_snapshot_leaves_repository_consistent`, `sync_covers_reused_objects_and_new_directories`; R `failure-sigkill` | ✅ |
| DUR-2 | A scan-cache entry MUST reference only manifests whose closure is durable. | F `formal/tla/Snapshot.tla` (Dur2), `Gc.tla` (Dur2); T `gc_never_leaves_the_scan_cache_pointing_at_deleted_chunks` | ✅ |
| DUR-3 | After a crash during a snapshot, the previous HEAD MUST be restorable and `verify` MUST pass. Objects written before the crash MAY remain as unreachable garbage. | F `formal/tla/Snapshot.tla` (Dur3, Dur1); T `sigkill_during_snapshot_leaves_repository_consistent`; R `failure-sigkill` | ✅ |
| DUR-4 | Before a restore modifies any managed path, the folder's current state MUST be committed (the pre-restore checkpoint). A crash mid-restore MUST therefore be recoverable to either the pre-restore or the target state. | F `formal/tla/Restore.tla` (Dur4); T `restore_is_byte_identical_and_reversible`; R `failure-sigkill` (kill-restore) | ✅ (concurrent writer: L-14) |
| DUR-5 | GC MUST make compacted copies durable before deleting any pack that held live objects. A crash at any point in GC MUST NOT lose a live object. | F `formal/tla/Gc.tla` (Gc1, crashes at every step); T `repack_then_delete_keeps_objects`, `recompacting_a_compacted_pack_keeps_its_objects` | ✅ |
| DUR-6 | If any store write fails (ENOSPC, EIO, permission), the snapshot MUST fail with a non-zero exit and MUST NOT move any ref or update the scan cache. | F `formal/tla/Snapshot.tla` (Dur6); T `store_write_failure_aborts_snapshot_instead_of_skipping`; R `failure-enospc` | ✅ |
| DUR-7 | Restored files MUST be fully written and fsynced under a temporary name before being renamed into place. A crash MUST NOT leave a truncated file under its final name. | F `formal/tla/Restore.tla` (Dur7: the protocol); A (`restore.rs::write_file` follows it); real power loss untested (L-6) | ✅ |

## 4. Snapshot correctness (SNAP)

| ID | Requirement | Verify | Status |
|---|---|---|---|
| SNAP-1 | A successful snapshot MUST record, for every managed regular file, directory and symlink: content, permission bits (`& 0o7777`), symlink target, and file mtime, as observed at some instant during the snapshot. Atomicity is per file (L-1). | T `model_snapshot_restore_quick`; T+ `model_snapshot_restore_heavy` (200 seeds) | ✅ |
| SNAP-2 | A path that cannot be read MUST NOT be recorded as deleted. Its previous version MUST be carried forward, and the path reported. | T `unreadable_file_is_kept_not_deleted`, `permission_denied_paths_are_kept_not_deleted` | ✅ |
| SNAP-3 | FIFOs, sockets and device files MUST NOT be opened. They are reported as ignored and MUST NOT block restores. | T `fifos_and_sockets_are_ignored_not_fatal` | ✅ |
| SNAP-4 | A snapshot MUST terminate for any folder: files growing during reads, files swapped for FIFOs, devices or symlinks, symlink loops, deep nesting. | T `churn_during_snapshot_never_hangs_or_escapes`, `file_appended_during_snapshot`, `symlink_loops_inside_the_folder`, `deep_nesting_500_levels` | ✅ |
| SNAP-5 | A snapshot MUST NOT read through symlinks. Symlinks are recorded as links. | T `churn_during_snapshot_never_hangs_or_escapes`, model test | ✅ |
| SNAP-6 | Files whose (inode, size, mtime, ctime, mode) are unchanged SHOULD NOT be re-read. Files modified within 2 s of the scan start MUST be re-read by the next snapshot. | T `snapshot_is_deterministic_and_incremental`; R `scale-1000k-files` | ✅ |
| SNAP-7 | Only the root `.ledger/` is excluded. A nested `.ledger` is ordinary data. | T `nested_repository_is_protected_like_other_data` | ✅ |
| SNAP-8 | Paths matched by the root `.ledgerignore` MUST NOT be snapshotted. The rules file itself MUST always be managed. | T `ledgerignore_excludes_paths_and_restore_never_touches_them` | ✅ |

## 5. Restore and undo (RES)

| ID | Requirement | Verify | Status |
|---|---|---|---|
| RES-1 | After a successful full restore to commit C that reports *Verified*, the managed paths MUST equal C's tree exactly: content, modes, symlink targets, file mtimes. | T `restore_is_byte_identical_and_reversible`, model tests; R `code-*`, `models-*`, `scale-*` (sha256 of every file); F `formal/tla/Restore.tla` (Res1) | ✅ |
| RES-2 | A partial restore of paths P MUST change only paths under P, plus ancestors of P that must become directories again. | T `partial_restore_touches_only_selected_paths`, `partial_restore_recreates_parent_with_its_mode`, model test | ✅ |
| RES-3 | Restore and undo MUST NOT create, modify or delete anything outside the folder, including through symlinks the folder contains. | T `partial_restore_does_not_write_through_symlinked_parent`, model test (outside-folder check); F/K (planned) | 🟡 |
| RES-4 | Restore MUST be reversible: the pre-restore checkpoint (DUR-4) restores the state before the restore. | F `formal/tla/Restore.tla` (Res4); T `restore_is_byte_identical_and_reversible` | ✅ (concurrent writer: L-14) |
| RES-5 | Restore MUST refuse to run if any managed path is unreadable, since carrying it forward could overwrite unseen data. | T (planned: explicit test); A (`restore.rs`) | 🟡 |
| RES-6 | Restore and undo MUST NOT create, modify or delete paths excluded by the current `.ledgerignore`. | T `ledgerignore_excludes_paths_and_restore_never_touches_them` | ✅ |
| RES-7 | Undo of session S MUST refuse, unless forced, if any selected path changed after S ended. | T `session_undo_after_rm_rf`; R `agent-session-kubernetes` | ✅ |
| RES-8 | After a restore completes or crashes, no restore temporary files may remain under managed paths. | T (planned); A (`.ledger/tmp` staging) | 🟡 |
| RES-9 | Restoring a path present in neither the target nor the folder MUST be an error. | T `restore_of_unknown_path_is_an_error` | ✅ |
| RES-10 | On a case-insensitive or Unicode-normalising filesystem, a restore whose target contains two names that collide (case folding, NFC/NFD) MUST fail before writing anything, naming the colliding paths. | T `case_collisions_fail_before_any_write_on_a_case_insensitive_fs` (simulated APFS rules), `partial_restore_colliding_with_an_existing_file_is_refused`, `case_only_rename_is_not_a_collision`, `real_probe_on_linux_has_no_false_positives`, unit `collisions_by_rules`, `probe_on_this_filesystem`. The runtime probe has not yet run on APFS. | ✅ |

## 6. Sessions (SES)

| ID | Requirement | Verify | Status |
|---|---|---|---|
| SES-1 | The session start snapshot MUST be committed before the command starts. | A; R `agent-session-kubernetes` | 🟡 |
| SES-2 | A session MUST reach *review* when the command exits (with any status), fails to start, or ledger receives SIGINT, SIGTERM or SIGHUP. | T `ctrl_c_during_run_still_ends_the_session`, `sigterm_to_ledger_is_forwarded_and_session_ends`, `run_with_missing_command_does_not_leave_session_running` | ✅ |
| SES-3 | Each checkpoint commit MUST restore exactly the folder state observed when it was taken. | T `checkpoints_allow_rewinding_inside_a_session`; R `agent-session-kubernetes` | ✅ |
| SES-4 | The repository lock MUST NOT be held while the session command runs. | T `status_works_while_run_executes` | ✅ |
| SES-5 | Review MUST flag the following (thresholds as in `diff.rs`):<br>• bulk delete: ≥20 files, or ≥5 files that are ≥25% of the folder;<br>• bulk rewrite: same thresholds;<br>• folder deleted with ≥10 files;<br>• file emptied. | T `diff_reports_changes_renames_and_flags` | ✅ |

## 7. Garbage collection and retention (GC)

| ID | Requirement | Verify | Status |
|---|---|---|---|
| GC-1 | GC MUST NOT delete any live object, delta base of a live chunk, or outboard of a live chunk. | F `formal/tla/Gc.tla` (Gc1); T `gc_removes_garbage_and_keeps_everything_reachable`, `finetune_of_same_path_is_stored_as_delta_and_survives_gc`, `delta_chunk_shared_by_a_non_tensor_file_keeps_its_base`, `gc_keeps_live_outboards_and_removes_dead_ones`, `recompacting_a_compacted_pack_keeps_its_objects` | ✅ |
| GC-2 | Retention MUST keep:<br>• every commit newer than `keep_days`;<br>• the newest `keep_min` commits;<br>• the start commit of every session in *running* or *review*. | F `formal/tla/Gc.tla` (Gc2); T `retention_prunes_old_history_but_head_restores`, `retention_never_prunes_an_open_session` | ✅ |
| GC-3 | `gc --dry-run` MUST NOT modify the store or the metadata, apart from transiently. | F `formal/tla/Gc.tla` (Gc3, including crashes); T `gc_removes_garbage_and_keeps_everything_reachable`, `dry_run_gc_does_not_write_the_metadata` | ✅ |
| GC-4 | GC MUST NOT delete objects, packs or outboards modified within the grace period. | F `formal/tla/Gc.tla` (Gc4); T (planned) | ✅ |
| GC-5 | A session whose start commit was pruned MUST be marked *expired*, and undo MUST refuse it. | T `retention_never_prunes_an_open_session` | ✅ |

## 8. Concurrency (CON)

| ID | Requirement | Verify | Status |
|---|---|---|---|
| CON-1 | At most one ledger process MUST mutate a repository at a time. Others wait. | T `second_process_waits_for_the_lock` | ✅ |
| CON-2 | Ref updates MUST be compare-and-swap. A lost update MUST NOT be possible. | T `cas_semantics`; F `formal/tla/Snapshot.tla` with `SnapshotCon.cfg` (Con2: two processes, lock removed) | ✅ |

## 9. Robustness against corrupt or hostile storage (ROB)

| ID | Requirement | Verify | Status |
|---|---|---|---|
| ROB-1 | No decoder of stored bytes (frames, delta frames, objects, pack indexes, outboards) may panic on any input. | T `*_survive_random_and_mutated_input`, `outboard_parsing_and_verification_never_panic`; K `kani_proofs.rs` (bounded; zstd excluded), Miri | 🟡 (K proves the outboard arithmetic for all inputs; byte-level parser harnesses not yet finishing) |
| ROB-2 | Decoders MUST NOT allocate memory based only on length claims in the input. Objects claiming more than 2³² bytes MUST be rejected. | T `frame_header_length_claims_are_checked` (allocation-guarded); K `kani_proofs.rs` (frame table and pack index allocation bounded by input; length caps) | 🟡 |
| ROB-3 | A damaged pack MUST be reported and skipped, never fatal. Snapshots not depending on it MUST remain restorable. | T `hostile_pack_files_are_reported_not_fatal`, `damaged_pack_index_is_reported_not_fatal`, `truncated_newest_pack_degrades_gracefully` | ✅ |
| ROB-4 | Delta chains MUST NOT exceed 4 hops, on write or on read. | T `delta_chains_are_capped`, `readers_refuse_chains_deeper_than_the_cap` | ✅ |

## 10. Efficiency (EFF): targets, not guarantees

| ID | Requirement | Verify | Status |
|---|---|---|---|
| EFF-1 | Identical chunks MUST be stored once per store. | T `put_get_verify_and_dedup`; R `models-repo-smollm-instruct` (identical 365 MB file costs 0 chunks) | ✅ |
| EFF-2 | A delta chunk MUST be used only if it is at least 10% smaller than the same chunk without delta. | T `unrelated_tensor_file_is_not_stored_as_delta`; R `models-*` | ✅ |
| EFF-3 | No-change re-snapshot SHOULD take under 1 s at 100k files on a 4-core machine. | R `code-linux-src` (0.6–0.9 s at 86k files) | ✅ (not at 1M: L-5) |

---

## 11. Platform interaction (PLAT): iCloud and other sync engines, OS services

These requirements exist because Ledger will run on folders that other software also manages. Each one prevents a specific way the two can interfere ("crossed wires").

| ID | Requirement | Why | Status |
|---|---|---|---|
| PLAT-1 | The store (`.ledger/`) MUST NOT live inside a folder synced by another engine (iCloud Drive, Desktop & Documents in iCloud, Dropbox, OneDrive, Google Drive, `~/Library/CloudStorage/*`, `~/Library/Mobile Documents/*`) unless the user explicitly overrides. Ledger MUST support keeping the store **outside** the protected folder. | iCloud would upload gigabytes of pack files. SQLite databases synced by iCloud are known to corrupt. Conflict copies ("meta 2.db") would break the store. | ✅ T `synced_folder_gets_external_store_and_nothing_in_the_folder`, `two_machines_sharing_one_synced_folder_never_share_a_store`, `store_inside_a_synced_folder_is_refused_on_another_machine`, `moved_folder_is_found_again_and_copied_folder_can_attach`, `bad_external_store_locations_are_refused`, CLI `init_in_a_synced_folder_keeps_the_store_outside`, `store_inside_override_warns_and_explicit_store_works`; unit `classifies_macos_sync_locations` (macOS paths via the pure classifier; not yet run on a Mac) |
| PLAT-2 | A snapshot MUST NOT trigger download ("hydration") of cloud placeholder files (macOS `SF_DATALESS`, Windows cloud files). Such files MUST be recorded from their previous version, or as metadata-only, and reported. They MUST NOT be read, recorded as deleted, or restored over. | Reading an evicted file forces iCloud to download it, which can fill the disk and is slow. Treating it as deleted would make undo delete the user's cloud copy. | 🟡 Decision and restore guard: T `placeholders_are_never_read_and_never_recorded_as_deleted`, `restore_refuses_to_touch_placeholders_unless_confirmed`, `deleting_a_folder_with_an_unrecorded_placeholder_is_refused`, `dataless_directories_are_not_entered`, `legacy_icloud_stubs_stand_for_the_evicted_file`, unit `placeholder_decisions`, `dataless_flag` (placeholders simulated on Linux). The real `st_flags & SF_DATALESS` probe is compiled for macOS but not yet run on one. Windows cloud files: not applicable yet. |
| PLAT-3 | A provider evicting and re-downloading a file (metadata changes, identical content) MUST NOT appear as a content change. | It would cause spurious review noise and needless rehashing. | 🟡 T `placeholders_are_never_read_and_never_recorded_as_deleted` (simulated eviction makes no commit); diff is content-based, MtimeOnly is hidden. Real providers not yet tested. |
| PLAT-4 | Ledger sync (§13) MUST refuse to sync a folder that another sync engine also manages, unless the user overrides. | Two sync engines on one folder form a write loop: Ledger restores, iCloud uploads, the other device downloads, Ledger's watcher snapshots… Conflict copies multiply. | ✅ `remote add`, push and fetch check the folder, its store and any `file://` remote directory with `platform::sync_engine_for`; `--allow-cloud-folder` overrides. T (CLI) `refuses_cloud_synced_folders_unless_overridden` |
| PLAT-5 | In a provider-managed folder, conflict copies created by the provider (e.g. `report 2.docx`) MUST be reported as ordinary new files. Ledger MUST NOT merge, rename or delete them on its own. | Ledger must never decide a sync conflict for the user. | ✅ T `conflict_copies_are_ordinary_files_with_an_informational_hint`, unit `conflict_copy_names`. `status`, `review` and the end of `run` label likely conflict copies; nothing is merged, renamed or deleted. |
| PLAT-6 | Encryption keys stored in the OS keychain MUST be non-synchronizable by default (`kSecAttrSynchronizable = false`). iCloud Keychain sync is opt-in only. | Otherwise keys silently spread to every device on the Apple ID. | ⏳ |
| PLAT-7 | The store MUST be excluded from OS indexing (Spotlight `.metadata_never_index`; Windows Search equivalent). Inclusion in OS backup (Time Machine) MUST be a documented user choice. | Spotlight indexing packs wastes CPU and could expose unencrypted content to system search. | 🟡 Every store gets `.metadata_never_index` (T `synced_folder_gets_external_store_and_nothing_in_the_folder`, CLI `plain_folders_keep_the_in_folder_store`; older stores get it on open, T `unsynced_folder_keeps_in_folder_store_and_old_repos_still_open`). Time Machine: backed up by default; `ledger init --exclude-from-time-machine` opts out (`tmutil addexclusion`; not yet run on a Mac). Documented in README. Windows Search: not applicable yet. |
| PLAT-8 | (= RES-10) Name collisions under case folding or Unicode normalisation MUST be detected before a restore writes anything. | Restoring a Linux snapshot onto APFS could otherwise silently overwrite one file with another. | ✅ See RES-10. |
| PLAT-9 | v1 does not record extended attributes, ACLs or resource forks. Restore MUST NOT remove extended attributes from files it doesn't rewrite. This limitation MUST be documented to users. | Avoids silently dropping Finder tags or quarantine flags on untouched files. | ✅ T `restore_keeps_xattrs_on_files_it_does_not_rewrite` (untouched, chmod-only and mtime-only files keep `user.*` xattrs; rewritten files don't, as documented in README). |
| PLAT-10 | Changes made by a sync provider during a session are attributed to the session (L-2). Review SHOULD mark changes to files the provider reports as downloading or downloaded. | Otherwise iCloud's downloads look like the agent's work. | ⏳ Placeholders are listed after every snapshot, `status` and session end (PLAT-2); marking provider downloads in review is not implemented. |
| PLAT-11 | The file watcher used for checkpoints MUST NOT read files, and MUST tolerate event storms from providers, by debouncing. | Watching must not hydrate files or melt the CPU during a big iCloud sync. | 🟡 A: the watcher callback inspects only event paths; `notify` uses inotify (Linux) and FSEvents (macOS), which open no files; checkpoints debounce 2 s / 10 s max. No automated test. |

## 12. Encryption (ENC)

Optional per repository (`ledger init --encrypt`). Design: `ARCHITECTURE.md` §9; bytes, nonce scheme, key file and vectors: `specs/formats.md` §11; code: `crypto.rs`, `keys.rs`. Tests are in `tests/encryption.rs` unless noted.

| ID | Requirement | Verify | Status |
|---|---|---|---|
| ENC-1 | With encryption on, the backend MUST see only ciphertext, keyed object IDs and frame lengths. It MUST NOT see plaintext, file names, directory structure or unkeyed hashes. What leaks (approximate sizes, access patterns) MUST be documented. | T `no_plaintext_names_or_unkeyed_hashes_reach_the_store` (scans every stored byte and the key file for names, content and unkeyed hashes; an unencrypted control run finds them), `delta_chunks_compose_with_encryption` (base IDs not in clear); leaks documented in `specs/formats.md` §11.8 | ✅ |
| ENC-2 | Every encrypted frame MUST be authenticated (AEAD). Any modification MUST fail decryption. Nonces MUST never repeat under one key. | T `tampering_any_ciphertext_byte_fails` (every byte of packed objects and headers, sampled frame bytes, frame swaps across and within chunks, outboard nodes), `crypto::seal_open_roundtrip_and_binding`; A: nonce uniqueness argument (synthetic nonces), `specs/formats.md` §11.4 and `crypto.rs` | 🟡 (nonce uniqueness by argument) |
| ENC-3 | The repository master key MUST be random (256-bit) and MUST NOT be written to disk in plaintext. It is wrapped by a passphrase (Argon2id) and/or the OS keychain (PLAT-6). | T `keys::key_file_roundtrip_and_unlock`, `keys::tampered_wrapping_fails`, `wrong_secrets_fail_cleanly_and_recovery_key_works`; the keychain backend is planned (PLAT-6) | ✅ (passphrase) |
| ENC-4 | Object IDs MUST be keyed BLAKE3, so equal plaintext in different repositories has unrelated IDs. Dedup works within a repository only. | T `keyed_ids_differ_across_repositories_and_dedup_within_one`, `format_vectors::encrypted_vectors` | ✅ |
| ENC-5 | Verified range reads (INT-4) MUST work on encrypted chunks, frame by frame. | T `verified_range_reads_on_encrypted_large_chunks`, `outboard::keyed_root_matches_keyed_blake3_and_verifies_ranges` | ✅ |
| ENC-6 | Losing all key wrappings MUST be unrecoverable by design. A recovery key MUST be offered at setup and MUST be shown only once. | T `wrong_secrets_fail_cleanly_and_recovery_key_works`, CLI `init_encrypt_snapshot_unlock_and_change_passphrase`; A: the recovery key is printed by `init` only and never stored | ✅ |
| ENC-7 | Metadata that leaves the device (refs, commits, event log) MUST be encrypted under the same scheme. Local `meta.db` MAY stay plaintext, protected by OS disk encryption (documented). | T `encrypted_repositories_sync_by_joining` (leak scan of the whole remote); commits leave the device only as sealed objects, remote refs hold only keyed commit IDs, and the event log and `meta.db` never leave the device (`specs/formats.md` §12.9) | ✅ |

## 13. Sync (SYNC)

Implemented: `remote.rs`, `sync.rs`, `transfer.rs`; protocol in `specs/formats.md` §12, design in `ARCHITECTURE.md` §11. Remotes are `file://` directories and `s3://` buckets (OpenDAL). Every test in `tests/sync.rs` runs against a `file://` remote and, when `LEDGER_TEST_S3_BUCKET` is set, against a local S3 server (`testing/s3-local.sh`, moto); CLI coverage in `ledger-cli/tests/sync_cli.rs`.

| ID | Requirement | Verify | Status |
|---|---|---|---|
| SYNC-1 | A ref MUST be updated on a receiving side only after that side holds the full closure of the new commit durably. The update is a compare-and-swap. | T `interrupted_push_resumes_without_reuploading` (ref untouched after a failed push), `interrupted_fetch_resumes`, `corrupted_remote_object_is_rejected_on_fetch` (tracking ref untouched), `remote::tests::file_ref_cas_never_overwrites_a_moved_ref`; A (commit-last ordering, `sync.rs`); F planned | 🟡 |
| SYNC-2 | Divergent histories MUST NOT be overwritten. A failed compare-and-swap results in a fetch plus merge or branch, never a forced update. | T `concurrent_pushes_exactly_one_wins` (both pushes reach the CAS; one wins, the loser keeps everything and can restore either), `two_repositories_sync_through_a_remote` (diverged push refused); CLI `push_fetch_pull_fast_forward`; F planned. Merge is out of scope: the user restores or fast-forwards. | 🟡 |
| SYNC-3 | Every received object MUST be verified (INT-1) before it is stored or used. | T `corrupted_remote_object_is_rejected_on_fetch` (flipped byte in a loose chunk and in a pack; nothing unverified stored) | ✅ |
| SYNC-4 | An interrupted transfer MUST resume without re-sending objects already received and verified. | T `interrupted_push_resumes_without_reuploading` (no key PUT twice, no object in two packs), `interrupted_fetch_resumes` (rerun fetches only the missing chunk). Granularity: a pack that was not fully uploaded is rebuilt from its objects. | ✅ |
| SYNC-5 | One failing object MUST NOT block others. Failures are retried with backoff and reported with a reason. | T `transfer::tests::failing_job_is_retried_and_does_not_block_others`, `interrupted_fetch_resumes` (only the missing object fails), `corrupted_remote_object_is_rejected_on_fetch` (bad object in a coalesced range retried alone) | ✅ |
| SYNC-6 | Sync MUST NOT modify a working folder. Applying remote state to a folder is an explicit restore or checkout, with all RES guarantees. | T `two_repositories_sync_through_a_remote` (folder and `main` unchanged by fetch; `restore remotes/origin/main`; `fast_forward` refuses unsnapshotted edits) | ✅ |
| SYNC-7 | The state of every in-flight object (queued, transferring, retrying with reason, failed with reason, done) MUST be observable. | T `interrupted_push_resumes_without_reuploading` (status file lists failed objects with reasons), `transfer::tests::*`; CLI `ledger sync status` | ✅ |
| SYNC-8 | (= PLAT-4) Refuse to sync folders managed by another sync engine. Use `platform::sync_engine_for`. | CLI `refuses_cloud_synced_folders_unless_overridden` | ✅ |
| SYNC-9 | Repositories with different encryption keys, or an encrypted and an unencrypted one, MUST NOT share a remote. Push and fetch MUST refuse; joining MUST use the remote's wrapped key and verify the passphrase before writing anything it keeps. | T `encrypted_repositories_sync_by_joining` (different key and unencrypted refused; a wrong passphrase leaves nothing behind) | ✅ |

Also tested: `gc_keeps_unpushed_commits_and_remote_tracking_closures` (GC on either side keeps unpushed commits and every remote-tracking closure, GC-1), `pruned_history_fetches_as_shallow`, `remote_holds_only_store_objects_and_refs` (remote bytes = local store bytes; no sync-added metadata, relevant to ENC). Not implemented: remote GC (`specs/formats.md` §12.8).

## 14. Search (SRCH)

Implemented in `crates/ledger-index` (`ledger index`, `ledger search`); the design is in `ARCHITECTURE.md` §10. Tests are in `crates/ledger-index/tests/search.rs`.

| ID | Requirement | Verify | Status |
|---|---|---|---|
| SRCH-1 | The index MUST be derived data keyed by content hash. It MUST be deletable and rebuildable, and restore and verify MUST NOT depend on it. | T `incremental_index_reads_only_new_content` (delete `index.db`, rebuild), `same_content_in_many_snapshots_and_paths_is_indexed_once`; A: `ledger-core` has no dependency on `ledger-index` | ✅ |
| SRCH-2 | Indexing MUST NOT run on the snapshot's critical path, and MUST NOT delay or fail a snapshot. | T `indexing_runs_while_another_process_holds_the_lock`; A: indexing is a separate command (`--index` on `snapshot`/`run` spawns it as a separate process after the commit) and opens the repository without its lock (`Repo::open_unlocked`) | ✅ |
| SRCH-3 | Results MUST refer only to retained commits. GC MUST remove index entries for content that is no longer live. | T `gc_prune_removes_dead_content_and_pruned_commits_are_refused`; `ledger gc` prunes the index after every non-dry run | ✅ |
| SRCH-4 | Search scoped to a commit ("as of C") MUST return only files present in C. | T `time_travel_finds_deleted_file_only_as_of_earlier_commit` (keyword and semantic); R (Linux v6.11 → v6.12, `ARCHITECTURE.md` §10) | ✅ |
| SRCH-5 | Ignored paths MUST NOT be indexed. Encrypted repositories MUST store the index encrypted, and MUST NOT send it to a remote in plaintext. | T `ignored_paths_are_never_indexed_or_returned`, `encrypted_repository_is_refused`. Ignored paths: done (also hides files snapshotted before a rule was added). Encryption: indexing and search *refuse* on an encrypted repository; an encrypted index is not implemented, and sync must exclude `index.db` | 🟡 |
| SRCH-6 | Indexing MUST NOT hydrate cloud placeholder files (PLAT-2). | T `indexing_reads_the_store_not_the_working_folder`; A: `ledger_index::content` reads only by manifest id from the object store, never a working-folder path, so the placeholder predicate (`platform::is_dataless`) is never needed; any future extractor that touches the folder MUST check it first | ✅ |

---

## 15. Known limitations (accepted, documented)

| ID | Limitation |
|---|---|
| L-1 | No cross-file atomicity. A snapshot is per-file consistent, not a point-in-time image of the whole folder, because there is no filesystem snapshot. A same-size, same-mtime-tick, in-place overwrite during a read can record mixed content. The next snapshot re-reads it (ctime changes). |
| L-2 | Session attribution is by time window. Anything that changes the folder during `ledger run` is attributed to the session, including the user and sync providers. |
| L-3 | Truncating the newest events in the log is undetectable without external anchoring (`ARCHITECTURE.md` §9.1, transparency-log anchoring, planned). |
| L-4 | A user with write access to `meta.db` can move refs. Integrity covers stored *objects*; ref authenticity needs signatures (format slot reserved). |
| L-5 | Scan cost is linear in file count. At 1M files a no-change re-snapshot takes about 8–11 s, with about 1.4 KB of RAM per file. |
| L-6 | Power-loss durability (DUR-1, DUR-7) is verified by design review and SIGKILL tests only. A true power-loss test needs a VM-level harness. |
| L-7 | Hard links are stored and restored as independent files. Sparse files are restored dense. |
| L-8 | A cloud placeholder with no earlier version in history is not in the snapshot (it can't be read without downloading it). Ledger can't bring it back; restore refuses to replace or delete it unless `--overwrite-cloud-placeholders` is given, and then it is gone for good if the provider also loses it. A placeholder recorded from its previous version may be stale if another device changed it before eviction. |
| L-9 | v1 records no xattrs, ACLs or resource forks (PLAT-9). Files restore rewrites lose them (Finder tags, quarantine flags); files it doesn't rewrite keep them. |
| L-10 | Whether iCloud "Desktop & Documents" is on is a heuristic (an entry for Desktop/Documents in iCloud Drive). If it can't be confirmed, `~/Desktop` and `~/Documents` count as possibly synced, so their stores go outside the folder. `LEDGER_ICLOUD_DESKTOP_DOCUMENTS=0/1` overrides. |
| L-11 | The filename-rules probe (RES-10) checks one directory, the store's `tmp` or the folder root. A different filesystem mounted inside the folder, or ext4 per-directory case folding, is not probed separately; a created name that the filesystem resolves to a different existing entry is still caught by a direct lookup. |
| L-12 | An externally stored folder that moves to another volume (or is copied) is not found automatically: `ledger attach --store <dir>` rebinds it. Detection of moves uses `st_dev`/`st_ino`, which a reboot can change for some volumes. |
| L-13 | Encrypted repositories protect the *store* only. `meta.db` (scan cache with file names, refs, events) stays plaintext on the device (ENC-7). The passphrase is read from `LEDGER_PASSPHRASE` or a prompt and kept in process memory while ledger runs; `ledger run` removes it from the command's environment, but a process of the same user could still read ledger's memory. Sizes and access patterns leak (`specs/formats.md` §11.8). |

| L-14 | A write to a path made after the pre-restore checkpoint has read it, and before the restore replaces or removes that path, is lost (found by `formal/tla/Restore.tla`, `Restore_ConcurrentEdits`). No ordering of the current steps closes this window: there is no atomic view of the folder (cf. L-1). Mitigation (planned): re-check each path's stat against the checkpoint entry immediately before replacing it, and abort on a mismatch, which shrinks the window to the check-to-rename gap. |

## 16. Formal verification plan

| Model / proof | Requirements | Tool | Status |
|---|---|---|---|
| **Snapshot commit protocol**: object writes, fsync, scan-cache update and ref CAS, with crashes at every step and lost unsynced writes on power loss | DUR-1, DUR-2, DUR-3, DUR-6, CON-2 | TLA+/TLC: `formal/tla/Snapshot.tla` | ✅ done (4.0M states) |
| **GC and compaction** interleaved with snapshots, probes, sessions, time and crashes; the retention horizon | DUR-5, GC-1, GC-2, GC-3, GC-4, DUR-2 | TLA+/TLC: `formal/tla/Gc.tla` | ✅ done (12.9M states) |
| **Restore protocol**: checkpoint, apply, post-snapshot, verify, with crashes | DUR-4, RES-4, DUR-7, RES-1 | TLA+/TLC: `formal/tla/Restore.tla` | ✅ done (RES-7 not modelled) |
| **Sync protocol**: two replicas, concurrent pushes, interrupted transfers | SYNC-1, SYNC-2, SYNC-4 | TLA+/TLC; the protocol to model is `specs/formats.md` §12 | ⏳ next |
| **Decoders**: frame header, pipeline, pack index, outboard node arithmetic | ROB-1, ROB-2 (bounded) | Kani: `crates/ledger-core/src/kani_proofs.rs`; Miri for UB | 🟡 partial: arithmetic proved, parser harnesses pending |
| **Path confinement**: restore's path handling never leaves the root | RES-3 | Kani over the path-joining helpers, plus property tests | ⏳ |

Every model states the requirement IDs it checks, its abstraction and its bounds; `formal/README.md` gives the results. A model counterexample is a bug: it gets a test reproducing it, then a fix.

**What was done** (details, bounds and traces in `formal/README.md`):

- Three TLA+ models, checked exhaustively by TLC at the stated bounds, with SIGKILL and power loss (loss of any write not yet fsynced, with the OS free to persist pending writes in any order) at every step. `formal/check.sh` runs them.
- **Mutation checks**: for every property, a deliberate protocol mutation (CAS before fsync, cache before fsync, delete before fsync, skipped write error, plain ref write, no checkpoint, no grace period, …) must yield a counterexample; all 18 such checks do (6 of them reproduce the pre-fix code).
- **Five findings**, four of them real bugs, each reproduced by a failing test and fixed (`tests/formal_findings.rs`, `store.rs` test `sync_covers_reused_objects_and_new_directories`):
  1. GC deleted live objects when re-compacting an already-compacted pack: same bytes, same content-addressed key, then "old" pack deleted (data loss, no crash needed).
  2. GC could delete chunks that a scan-cache entry still relied on (after `ledger status` or a crashed snapshot), so the next snapshot committed missing content.
  3. A crash during `gc --dry-run` left the proposed horizon in place, making the dry run's pruning permanent.
  4. Objects deduplicated against an unsynced write of a killed process, and newly created loose directories, were never fsynced, so a power loss after the ref moved could lose them.
  5. A write made during a restore, between the checkpoint and the replacement of that path, is lost: not fixable by reordering; recorded as L-14.
- Kani: the outboard tree and range arithmetic is proved free of overflow for every input (3 harnesses, all u64). The byte-level parser harnesses (frame header, pipeline, pack index, outboard header) are written but did not finish within 10 min each; ROB-1/ROB-2 for those rest on `tests/decoder_enumeration.rs` (structured exhaustive enumeration, not a proof) and the fuzz-style tests. Miri runs the decoder unit tests that do not reach zstd (C), with no UB found.

## 17. Traceability summary

| Area | Requirements | ✅ | 🟡 | ⏳ |
|---|---|---|---|---|
| INT | 5 | 4 | 1 | 0 |
| DUR | 7 | 7 | 0 | 0 |
| SNAP | 8 | 8 | 0 | 0 |
| RES | 10 | 7 | 3 | 0 |
| SES | 5 | 4 | 1 | 0 |
| GC | 5 | 5 | 0 | 0 |
| CON | 2 | 2 | 0 | 0 |
| ROB | 4 | 2 | 2 | 0 |
| EFF | 3 | 3 | 0 | 0 |
| PLAT | 11 | 5 | 4 | 2 |
| ENC | 7 | 6 | 1 | 0 |
| SYNC | 9 | 7 | 2 | 0 |
| SRCH | 6 | 5 | 1 | 0 |
| **Total** | **82** | **65** | **15** | **2** |

Update this table, and each status cell, whenever a requirement's verification changes.
