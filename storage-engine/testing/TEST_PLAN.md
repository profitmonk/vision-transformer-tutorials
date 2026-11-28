# Ledger real-data test plan

Status: v1, written against the engine at the commit recorded in each result line. Harness: [`run.py`](run.py). Latest numbers: [`RESULTS.md`](RESULTS.md).

The README benchmarks use synthetic data from `bench/gen.py`. This plan checks the engine on **real** data for each product in `ARCHITECTURE.md` §0. Every scenario checks **correctness** as well as speed: it takes a SHA-256 manifest of every file (path, type, permission bits, size, SHA-256 or symlink target, and every directory) before and after each restore, and compares them exactly. Timing is only recorded for runs that are correct.

## 0. How to run

```sh
cd storage-engine && cargo build --release
python3 testing/run.py fetch                 # all datasets (~9 GB, cached and resumable)
python3 testing/run.py list                  # scenarios and their last result
python3 testing/run.py run code-linux-src    # one scenario
python3 testing/run.py run code-             # every scenario with that prefix
python3 testing/run.py report                # rebuild RESULTS.md (table + findings.json)
LEDGER_KEEP_WORK=1 python3 testing/run.py run …   # keep scenario folders for debugging
```

- Scenario folders under `work/` are deleted after each scenario unless `LEDGER_KEEP_WORK` is set.
- A scenario is skipped when free space is below its `NEEDS_GB`. The disk on the test VM is shared.

- Data goes under `$LEDGER_TESTDATA` (default `/home/user/ledger-testdata`): `git/` holds bare shallow clones, `hf/` holds Hugging Face downloads, `gen/` holds generated data and `work/` holds scenario folders. The harness only ever deletes inside that directory.
- Downloads are idempotent:
  - Git: `fetch --depth 1` of exactly the two tags.
  - Hugging Face: files are fetched through `resolve/<rev>` with HTTP Range resume, then checked against the Hub's size and LFS SHA-256.
- Each run appends one JSON line to `results/<scenario>.jsonl` with:
  - `env`: date, ledger git commit (`+dirty` if `crates/` has uncommitted changes), CPU count and model, RAM, kernel, filesystem;
  - `params`, `metrics`, `checks` (name, pass, detail), `notes`, and `pass`.
- `LEDGER_BIN` overrides the binary, so you can A/B two builds on the same data.
- **Peak RSS** is `VmHWM`, polled from `/proc/<pid>/status` every 10 ms, because `/usr/bin/time` is not installed on this VM. `wait4()`'s `ru_maxrss` is *not* used. On Linux it carries the forked Python parent's peak across `exec`, which over-reported RSS by up to 2.7 GB in early runs. Commands shorter than about 20 ms may report a too-low RSS, which is irrelevant at that size.
- Run scenarios one at a time. The VM has 4 cores, and parallel runs skew each other's timings.
- Before every timed snapshot the harness waits 2.1 s, so files just written by `git checkout` or a copy are outside the engine's 2 s racy-timestamp window. Without the wait, the *next* snapshot rehashes them; that is correct behaviour, but it is not what we want to time.

## 1. Datasets

| Id | Source | Size | Why |
|---|---|---|---|
| `linux` | torvalds/linux `v6.11` → `v6.12`, depth-1 fetch of both tags | 85.7k files, 1.47 GB tree; `.git` about 290 MB | Biggest common source tree. 13k files change between the tags: a realistic "agent touched many files" |
| `kubernetes` | kubernetes/kubernetes `v1.31.0` → `v1.32.0` | about 28k files | Go monorepo with a large `vendor/`. Also used for the scripted agent session |
| `pytorch` | pytorch/pytorch `v2.4.0` → `v2.5.0` | about 20k files | Mixed C++/Python/YAML. Submodules are not fetched |
| `qwen-base` / `qwen-instruct` | Qwen/Qwen2.5-0.5B and -Instruct | 1.0 GB each (bf16 safetensors) | Base + fine-tune pair with the same architecture |
| `smollm-base` / `smollm-instruct` | HuggingFaceTB/SmolLM2-360M and -Instruct | 0.73 GB each; the -Instruct repo is 5 GB with its ONNX exports | Second pair. The full -Instruct repo tests dedup of byte-identical exports |
| `pusht` | lerobot/pusht `v2.1` | 206 episodes, 9 MB (parquet + mp4) | Small, many files |
| `aloha_sim_insertion` | lerobot/aloha_sim_insertion_human `v2.1` | 50 episodes, 92 MB | Simulated bimanual task, one camera |
| `aloha_static_coffee` | lerobot/aloha_static_coffee `v2.1` | 50 episodes × 4 cameras, 1.57 GB | Real teleop video at GB scale |
| generated | `run.py` (seeded) | 1M small files (about 2 GB); one 10 GiB file | Scale and failure tests |

The LeRobot `v2.1` revision is used on purpose: it stores one parquet file and one mp4 per camera **per episode**. That matches how a dataset grows while recording, and makes "append episodes" meaningful. `main` (v3.0) concatenates episodes into a few large files; see §6 for a planned v2.1 → v3.0 migration scenario.

Total download is about 9 GB, within the 25 GB budget.

## 2. Code repositories (product 2B: an agent editing a code base)

**Scenarios:** `code-{linux,kubernetes,pytorch}-{src,full}`

- `src`: the folder is a plain checkout with no `.git`. It is written with `git --git-dir=<bare> --work-tree=<dir> checkout`, and files absent from the target tag are deleted. This is the "agent changed many files" case without VCS noise.
- `full`: a real `git init` + fetch + `checkout`, so **`.git` itself is snapshotted**. This is the default today, because Ledger has no ignore rules. It is a nasty real case: packfiles of hundreds of MB, a multi-MB `.git/index` rewritten on every checkout, and many small ref and config files.

**Steps:**
1. Check out tag A. Record a manifest and the raw bytes.
2. `ledger init` (first snapshot). Record time, MB/s, peak RSS, and `.ledger` disk use (allocated blocks) against raw size.
3. Re-snapshot with no change. **Pass:** no commit is created.
4. "Agent" step: check out tag B (git rewrites thousands of files). Record a manifest.
5. `ledger snapshot`. Record time, files rehashed, new chunks, new stored bytes, and incremental disk.
6. Re-snapshot with no change, then `ledger status`. Record times.
7. `ledger diff A B`. **Pass (src):** ledger's added + renamed = git `A`, modified + mode-changed = git `M`, deleted + renamed = git `D`, comparing against `git diff --no-renames --name-status A B`. Ledger renames are exact same-content moves, so each one counts as one add and one delete in git's no-rename view. The `--shortstat` line is recorded for scale.
8. **Undo:** `ledger restore <A>`. **Pass:** the command reports `Verified`, and the SHA-256 manifest equals A's exactly (no missing, extra or different paths, including directories and modes). For `full`, also check that `git status` is clean, that `git fsck --connectivity-only` passes, and that HEAD is tag A. In other words, git is fully usable after a Ledger restore of its own `.git`.
9. Restore to B with the same checks, then re-snapshot. **Pass:** nothing is rehashed.
10. `ledger gc --grace-secs 0`, then `ledger verify`. Record time and MB/s.

**Metrics:** init s, MB/s, RSS; no-op re-snapshot s; A→B snapshot s and rehash count; disk after A and after B; ratio (raw A + raw B) ÷ disk; restore s; verify s and MB/s.

**Pass/fail targets:**
- correctness checks: all must pass;
- no-op re-snapshot under 1 s at 100k files (ARCHITECTURE §5.2);
- peak RSS under 2 GB;
- A→B snapshot rehashes at most the files git changed, plus files touched within the racy window;
- two versions on disk at no more than raw(A) ÷ 2 + changed bytes.

## 3. Agent session realism (2B)

**Scenario:** `agent-session-kubernetes`

A scripted agent ([`AGENT_SCRIPT` in run.py](run.py)) runs under `ledger run --name "scripted agent" -- python3 agent.py` on a kubernetes v1.32.0 checkout. It does five steps. After each step it records its own SHA-256 manifest digest and then sleeps 3.5 s, longer than `--quiet-secs` 2, so a checkpoint can land:
1. **sed:** replaces `context.Context` with `ctx.Context` in every `.go` file under `pkg/` (thousands of files);
2. **rmdir:** `rm -rf test/e2e`;
3. **add:** 200 new files in `agent_notes/`;
4. **rename:** `README.md` → `README.rst`, and the `hack/` directory → `scripts_hack/`;
5. **mistake:** truncates `go.sum` to 0 bytes and deletes `go.mod`.

**Checks:**
- `ledger run` exits 0.
- The review flags include `folder deleted: test/e2e`, `file emptied: go.sum` and `bulk rewrite`, and the README rename is shown as `R`.
- `ledger review 1` lists at least 5 commits.
- **Every checkpoint, when restored, reproduces a state the agent actually produced** (its manifest digest matches the start or one of the step digests), and every step is covered by some checkpoint. This is the "rewind to just before the mistake" promise.
- **Undo safety:** after a human edits a file post-session, `ledger undo 1` must refuse. `ledger undo 1 go.sum go.mod` restores only those paths. `ledger undo 1 --force` restores everything. The final manifest equals the pre-session manifest exactly.
- `verify` passes.

## 4. Model checkpoints (heavy data)

**Scenarios:** `models-qwen`, `models-smollm`, `models-repo-smollm-instruct`

- **(a) Model zoo, side by side:** copy `base/` → `ledger init` and record disk ÷ raw. Add `finetune/` with the same file names → `snapshot` and record the incremental disk. Read back every file over 1 MiB with `ledger cat` and check SHA-256, recording MB/s. Delete both folders, `restore`, and compare manifests. Record `verify` MB/s.
- **(b) In place:** the fine-tune overwrites the base files at the same paths, the way a training output folder evolves. Snapshot, then restore to base and to fine-tune with manifest checks. **This is the case the `delta` transform targets:** the previous version of the same path is the obvious delta base.
- **(c) Full published repo** (`models-repo-smollm-instruct`, 5 GB): safetensors plus 8 ONNX exports (two of them byte-identical) plus TensorBoard logs. **Pass:** disk ≤ unique-file bytes + 2%, so identical files are stored once. Then delete `onnx/`, restore, and check.

**Metrics:** compression ratio of the base alone (byte grouping + zstd on bf16); fine-tune incremental ratio; snapshot, `cat` and verify MB/s; peak RSS.

**Pass today:** every SHA-256 matches. The incremental fine-tune cost is recorded, not gated; with the current engine it is expected to be about equal to storing the fine-tune alone (README finding).

**Pass once `delta` lands** (re-run the same scenarios; the result line records the engine commit):
- in-place fine-tune increment ≤ 0.65 × the base-alone disk size, matching the codec probe's 2.28× vs 1.40× (README) on real weights;
- `cat` MB/s no worse than half of today's;
- verify still passes;
- `gc` keeps the delta base alive. Add a step for this: prune the base snapshot with `gc --keep-days 0 --keep-min 1` and restore the fine-tune.

## 5. Robot and video datasets (Part 1)

**Scenarios:** `robot-pusht`, `robot-aloha_sim_insertion`, `robot-aloha_static_coffee`

- **Phase 1:** copy the first half of the episodes (by `episode_NNNNNN` index, in both `data/` and `videos/`), plus `meta/`, with the `*.jsonl` files truncated to those episodes. Then `ledger init`. Record MB/s, disk ÷ raw, and bytes by extension (mp4 vs parquet).
- **Phase 2 (recording continues):** add the remaining episodes and the full `meta/`, then `snapshot`.
  - **Pass:** files rehashed ≤ new files + meta files, so old episodes are not re-read.
  - **Pass:** disk increment ≤ 1.05 × new bytes + 4 MiB.
- `verify` MB/s; restore to phase 1 and to phase 2, each with a manifest check.
- **Verified range reads: pending.** Once `ledger cat <commit> <path> --offset N --length M` exists (being built in parallel), the scenario reads 1 MiB at one third of the way into each of up to 50 mp4s, compares with the source bytes, and records latency. The harness detects the flag in `ledger cat --help` and records a "pending" note until it exists. Later additions: a corruption test (flip one byte inside a stored chunk, expect the range read to fail only if it covers that frame), and Bao-verified reads.

**Metrics:** snapshot MB/s on mp4 (stored raw, already compressed) vs parquet; append behaviour; verify MB/s; disk ratio.

## 6. Failure and scale

| Scenario | What | Pass |
|---|---|---|
| `scale-1000k-files` | 1M generated text files, 64 B–16 KiB (lognormal), 1,000 per directory | init completes with peak RSS < 4 GB; no-op re-snapshot < 10 s; after appending to 100 files, exactly 100 rehashed; verify OK; restore to initial is SHA-identical; `.ledger` disk vs raw allocated recorded |
| `scale-10gb-file` | One 10 GiB bf16-like `.safetensors` (with zero runs) | init RSS < 1 GB (streaming); change 4 KiB in the middle + append 1 MiB → < 64 MiB new; `ledger cat` of the old version SHA-matches; verify OK; restore SHA-identical |
| `failure-sigkill` | SIGKILL `ledger init` on the Linux tree at 0.5, 1.5 and 3 s; SIGKILL `ledger restore` (B→A) at 1 and 2.5 s | after each kill: the next snapshot succeeds, verify passes, and no stale lock remains. After killed restores: a fresh `restore A` gives an exact manifest. Stray `.ledger-restore-*` temp files are counted and reported |
| `failure-enospc` | A 300 MiB **tmpfs** mounted under the data directory (needs root; skipped with a note if `mount` fails; the real disk is never filled). data1 is 60 MiB; then data2 (70 MiB) plus a 60 MiB filler leave no room to store data2 | the snapshot **fails with a non-zero exit** naming the lack of space; HEAD does not move; verify passes; bytes left behind in `.ledger` are recorded; after deleting the filler, the snapshot succeeds; a restore is SHA-exact |

**Planned, not yet automated:**
- **Concurrent writer:** an agent writes while a checkpoint runs. Check that files changing during the read are retried, and that the final snapshot equals the final tree.
- **LeRobot v2.1 → v3.0 migration:** the same data re-laid out as concatenated files. Measure how much dedup survives.
- **Hard links and sparse files:** e.g. a `node_modules` with hard links, and VM images.

## 7. What counts as a failure

- **Any correctness check failing is a bug,** until shown to be a harness bug. This covers a manifest mismatch, a `verify` failure, a wrong change count, or a restore without `Verified`. It gets a minimal reproduction in the report.
- **Performance targets** (§2–§6) are tracked over time. Missing one is an anomaly to investigate, not a test failure, unless it is off by an order of magnitude.
- **Surprises** (e.g. ratio < 1, or rehash counts above the changed-file count) are investigated and explained in `RESULTS.md`'s findings section.
