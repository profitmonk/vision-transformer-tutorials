#!/usr/bin/env python3
"""Real-data test harness for the Ledger storage engine.

See TEST_PLAN.md for what each scenario checks and why.

    python3 testing/run.py env                      # print environment record
    python3 testing/run.py fetch [dataset ...]      # download / clone (idempotent, resumable)
    python3 testing/run.py list                     # scenarios and their status
    python3 testing/run.py run <scenario> [...]     # run scenarios, append results
    python3 testing/run.py report                   # regenerate RESULTS.md

Data lives under $LEDGER_TESTDATA (default /home/user/ledger-testdata), never in
the repository. Results go to testing/results/<scenario>.jsonl (one JSON object
per run) and testing/RESULTS.md.

Stdlib only (numpy optional for data generation).
"""

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")
DATA = os.path.abspath(os.environ.get("LEDGER_TESTDATA", "/home/user/ledger-testdata"))
LEDGER = os.environ.get("LEDGER_BIN", os.path.join(ENGINE, "target", "release", "ledger"))
HF = "https://huggingface.co"

# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------

GIT_REPOS = {
    # name: (github repo, tag A, tag B)
    "linux": ("torvalds/linux", "v6.11", "v6.12"),
    "kubernetes": ("kubernetes/kubernetes", "v1.31.0", "v1.32.0"),
    "pytorch": ("pytorch/pytorch", "v2.4.0", "v2.5.0"),
}

HF_MODELS = {
    # name: (repo id, revision)
    "qwen-base": ("Qwen/Qwen2.5-0.5B", "main"),
    "qwen-instruct": ("Qwen/Qwen2.5-0.5B-Instruct", "main"),
    "smollm-base": ("HuggingFaceTB/SmolLM2-360M", "main"),
    "smollm-instruct": ("HuggingFaceTB/SmolLM2-360M-Instruct", "main"),
}
MODEL_PAIRS = {"qwen": ("qwen-base", "qwen-instruct"), "smollm": ("smollm-base", "smollm-instruct")}

HF_DATASETS = {
    # v2.1 layout = one parquet + one mp4 per camera per episode, which is what
    # an incrementally recorded dataset looks like on disk.
    "pusht": ("lerobot/pusht", "v2.1"),
    "aloha_sim_insertion": ("lerobot/aloha_sim_insertion_human", "v2.1"),
    "aloha_static_coffee": ("lerobot/aloha_static_coffee", "v2.1"),
}


def safe_under_data(path):
    p = os.path.realpath(path)
    if not (p == DATA or p.startswith(DATA + os.sep)) or p == DATA:
        raise SystemExit(f"refusing to touch {p}: not inside {DATA}")
    return p


def rmtree(path):
    """Delete a directory we created, only ever inside DATA."""
    p = safe_under_data(path)
    if os.path.lexists(p):
        # Restored files may be read-only; make them writable first.
        def onerr(func, fpath, _):
            os.chmod(fpath, 0o700)
            func(fpath)
        shutil.rmtree(p, onerror=onerr)


def sh(cmd, cwd=None, check=True, capture=True, env=None):
    r = subprocess.run(cmd, cwd=cwd, env=env, text=True,
                       stdout=subprocess.PIPE if capture else None,
                       stderr=subprocess.STDOUT if capture else None)
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}\n{(r.stdout or '')[-3000:]}")
    return r.stdout or ""


def git(*args, cwd=None, check=True):
    return sh(["git", *args], cwd=cwd, check=check)


def fetch_git(name):
    repo, a, b = GIT_REPOS[name]
    bare = os.path.join(DATA, "git", name + ".git")
    os.makedirs(os.path.dirname(bare), exist_ok=True)
    if not os.path.isdir(bare):
        git("init", "-q", "--bare", bare)
        git("remote", "add", "origin", f"https://github.com/{repo}.git", cwd=bare)
    have = git("tag", "-l", cwd=bare).split()
    need = [t for t in (a, b) if t not in have]
    if need:
        args = []
        for t in need:
            args += ["tag", t]
        print(f"[fetch] {name}: git fetch --depth 1 {' '.join(need)}", flush=True)
        git("fetch", "-q", "--depth", "1", "origin", *args, cwd=bare)
    return bare


def hf_tree(kind, repo, rev):
    url = f"{HF}/api/{kind}/{repo}/tree/{urllib.parse.quote(rev, safe='')}?recursive=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        items = json.load(r)
    return [x for x in items if x["type"] == "file"]


def download(url, dest, size, sha256=None):
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return False
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    for attempt in range(5):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, 4 << 20)
            break
        except Exception as e:  # network blip: resume
            print(f"  retry {attempt + 1} for {dest}: {e}", flush=True)
            time.sleep(2 + attempt * 3)
    if os.path.getsize(part) != size:
        raise RuntimeError(f"{dest}: got {os.path.getsize(part)} bytes, expected {size}")
    if sha256 and file_sha256(part) != sha256:
        raise RuntimeError(f"{dest}: sha256 mismatch against the Hub's LFS oid")
    os.replace(part, dest)
    return True


def fetch_hf(kind, repo, rev, dest):
    files = hf_tree(kind, repo, rev)
    total = sum(f.get("size", 0) for f in files)
    print(f"[fetch] {repo}@{rev}: {len(files)} files, {total / 1e6:.0f} MB -> {dest}", flush=True)
    prefix = "datasets/" if kind == "datasets" else ""
    jobs = []
    with cf.ThreadPoolExecutor(4) as ex:
        for f in files:
            if f["path"] in (".gitattributes",):
                continue
            url = f"{HF}/{prefix}{repo}/resolve/{urllib.parse.quote(rev, safe='')}/{urllib.parse.quote(f['path'])}"
            lfs = f.get("lfs") or {}
            size = lfs.get("size", f.get("size"))
            jobs.append(ex.submit(download, url, os.path.join(dest, f["path"]), size, lfs.get("oid")))
        n = sum(1 for j in jobs if j.result())
    with open(os.path.join(dest, ".fetched.json"), "w") as f:
        json.dump({"repo": repo, "rev": rev, "files": len(jobs), "bytes": total}, f)
    print(f"[fetch] {repo}: {n} downloaded, {len(jobs) - n} cached", flush=True)
    return dest


def fetch(name):
    if name in GIT_REPOS:
        return fetch_git(name)
    if name in HF_MODELS:
        repo, rev = HF_MODELS[name]
        return fetch_hf("models", repo, rev, os.path.join(DATA, "hf", "models", name))
    if name in HF_DATASETS:
        repo, rev = HF_DATASETS[name]
        return fetch_hf("datasets", repo, rev, os.path.join(DATA, "hf", "datasets", name))
    raise SystemExit(f"unknown dataset {name}")


def dataset_path(name):
    if name in GIT_REPOS:
        return os.path.join(DATA, "git", name + ".git")
    if name in HF_MODELS:
        return os.path.join(DATA, "hf", "models", name)
    return os.path.join(DATA, "hf", "datasets", name)


def ensure(name):
    p = dataset_path(name)
    if name in GIT_REPOS:
        return fetch_git(name)
    if not os.path.exists(os.path.join(p, ".fetched.json")):
        fetch(name)
    return p


# --------------------------------------------------------------------------
# Measurement helpers
# --------------------------------------------------------------------------

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(4 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def manifest(root, exclude=(".ledger",)):
    """{relpath: (kind, mode, size, sha256|link target)} for everything under root.

    Directories are recorded too (so an emptied folder that should be gone is
    caught). Mode is the permission bits; mtimes are not compared (restore sets
    them, but git checkout and agents legitimately change them).
    """
    out = {}
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        if rel_dir == ".":
            dirnames[:] = [d for d in dirnames if d not in exclude]
        dirnames.sort()
        for d in dirnames:
            p = os.path.join(dirpath, d)
            rel = os.path.normpath(os.path.join(rel_dir, d))
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                out[rel] = ("l", 0, 0, os.readlink(p))
            else:
                out[rel] = ("d", 0, 0, "")
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            rel = os.path.normpath(os.path.join(rel_dir, fn))
            if rel_dir == "." and fn in exclude:
                continue
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                out[rel] = ("l", 0, 0, os.readlink(p))
            elif stat.S_ISREG(st.st_mode):
                files.append((rel, p, st))
            else:
                out[rel] = ("other", 0, 0, "")
    with cf.ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        for (rel, p, st), h in zip(files, ex.map(lambda t: file_sha256(t[1]), files)):
            out[rel] = ("f", stat.S_IMODE(st.st_mode), st.st_size, h)
    return out


def compare_manifests(expected, actual, limit=10):
    missing = [p for p in expected if p not in actual]
    extra = [p for p in actual if p not in expected]
    differ = [p for p in expected if p in actual and expected[p] != actual[p]]
    ok = not (missing or extra or differ)
    detail = {"missing": len(missing), "extra": len(extra), "differ": len(differ)}
    if not ok:
        detail["examples"] = {"missing": missing[:limit], "extra": extra[:limit],
                              "differ": [(p, expected[p][:3], actual[p][:3]) for p in differ[:limit]]}
    return ok, detail


def manifest_digest(m):
    h = hashlib.sha256()
    for k in sorted(m):
        h.update(json.dumps([k, *m[k]]).encode())
    return h.hexdigest()


def disk_usage(path):
    """Allocated bytes (st_blocks) under path, and apparent bytes."""
    alloc = apparent = 0
    for dirpath, _, filenames in os.walk(path):
        for fn in filenames:
            try:
                st = os.lstat(os.path.join(dirpath, fn))
            except FileNotFoundError:
                continue
            alloc += st.st_blocks * 512
            apparent += st.st_size
    return alloc, apparent


def tree_bytes(m):
    return sum(v[2] for v in m.values() if v[0] == "f")


def tree_files(m):
    return sum(1 for v in m.values() if v[0] == "f")


class Run:
    """Run a command, measure wall time and peak RSS (VmHWM polled from
    /proc/<pid>/status every 10 ms; ru_maxrss from wait4 only as a fallback)."""

    def __init__(self, cmd, cwd=None, timeout=None, env=None, stdin=None):
        self.cmd = cmd
        out = tempfile.TemporaryFile(mode="w+")
        t0 = time.monotonic()
        p = subprocess.Popen(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, text=True, env=env, stdin=stdin)
        self.pid = p.pid
        hwm = [0]
        done = threading.Event()

        def poll():
            while not done.is_set():
                try:
                    with open(f"/proc/{p.pid}/status") as f:
                        for line in f:
                            if line.startswith("VmHWM:"):
                                hwm[0] = max(hwm[0], int(line.split()[1]))
                except OSError:
                    pass
                done.wait(0.01)

        th = threading.Thread(target=poll, daemon=True)
        th.start()
        deadline = t0 + timeout if timeout else None
        while True:
            pid, status, ru = os.wait4(p.pid, os.WNOHANG)
            if pid:
                break
            if deadline and time.monotonic() > deadline:
                p.kill()
            time.sleep(0.01)
        p.returncode = os.waitstatus_to_exitcode(status)
        done.set()
        th.join()
        self.secs = time.monotonic() - t0
        # VmHWM of the exec'd process. Not ru_maxrss: Linux carries the forked
        # parent's (this Python process's) peak RSS across exec into ru_maxrss,
        # which inflated early results by hundreds of MB.
        self.rss_kb = hwm[0] or ru.ru_maxrss
        self.rss_source = "VmHWM" if hwm[0] else "ru_maxrss(upper bound)"
        self.rc = p.returncode
        out.seek(0)
        self.out = out.read()
        out.close()

    def ok(self):
        return self.rc == 0

    def check(self):
        if self.rc != 0:
            raise RuntimeError(f"command failed ({self.rc}): {' '.join(self.cmd)}\n{self.out[-3000:]}")
        return self

    def m(self):
        return {"secs": round(self.secs, 3), "rss_mb": round(self.rss_kb / 1024, 1)}


def ledger(*args, cwd, timeout=None, check=True):
    r = Run([LEDGER, *args], cwd=cwd, timeout=timeout)
    if check:
        r.check()
    return r


SNAP_RE = re.compile(r"(\d+) files, .*? total · rehashed (\d+) files \((.*?)\) · (\d+) new chunks \((.*?) stored\) · (\d+) reused")
SUMMARY_RE = re.compile(r"(\d+) files changed: (.*?)\s+\(\+")
UNITS = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3, "TB": 1024 ** 4}


def parse_human(s):
    n, u = s.strip().split()
    return int(float(n) * UNITS[u])


def parse_snapshot(out):
    m = SNAP_RE.search(out)
    if not m:
        return {}
    return {"files": int(m[1]), "files_hashed": int(m[2]), "bytes_hashed": parse_human(m[3]),
            "chunks_new": int(m[4]), "stored_new": parse_human(m[5]), "chunks_reused": int(m[6])}


def parse_summary(out):
    """Parse '43 files changed: 1 added, 41 modified, 1 renamed' -> counts."""
    r = {"added": 0, "modified": 0, "deleted": 0, "renamed": 0, "other": 0, "touched": 0}
    if "No changes." in out:
        return r
    m = SUMMARY_RE.search(out)
    if not m:
        return None
    for part in m[2].split(", "):
        n, w = part.split(" ", 1)
        w = w.split()[0]
        r[w] = int(n)
    r["flags"] = [l.strip()[3:].strip() for l in out.splitlines() if l.strip().startswith("⚠")]
    return r


def head_commit(cwd):
    out = ledger("log", "-n", "1", cwd=cwd).out.split()
    return out[0] if out else None


def log_commits(cwd, n=1000):
    rows = []
    for line in ledger("log", "-n", str(n), cwd=cwd).out.splitlines():
        parts = line.split("  ")
        if parts and parts[0].startswith("k_"):
            rows.append({"id": parts[0], "line": line})
    return rows


def git_head(path):
    try:
        return git("rev-parse", "HEAD", cwd=path).strip()
    except Exception:
        return "unknown"


def env_record():
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), "?")
    except OSError:
        cpu = "?"
    try:
        with open("/proc/meminfo") as f:
            mem = int(f.readline().split()[1]) // 1024
    except OSError:
        mem = 0
    dirty = git("status", "--porcelain", "--", "crates", cwd=ENGINE, check=False).strip() != ""
    fs = sh(["stat", "-f", "-c", "%T", DATA], check=False).strip() if os.path.isdir(DATA) else "?"
    return {
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        # Last commit that touched the engine sources (what results should be compared by).
        "ledger_commit": git("log", "-1", "--format=%h", "--", "crates", cwd=ENGINE, check=False).strip() + ("+dirty" if dirty else ""),
        "repo_head": git_head(ENGINE)[:12],
        "ledger_version": sh([LEDGER, "--version"], check=False).strip(),
        "cpus": os.cpu_count(),
        "cpu_model": cpu,
        "mem_mb": mem,
        "kernel": os.uname().release,
        "data_fs": fs,
        "data_free_gb": round(shutil.disk_usage(DATA).free / 1e9, 1) if os.path.isdir(DATA) else None,
    }


# --------------------------------------------------------------------------
# Result recording
# --------------------------------------------------------------------------

class Result:
    def __init__(self, scenario, params=None):
        self.scenario = scenario
        self.params = params or {}
        self.metrics = {}
        self.checks = []
        self.notes = []
        self.t0 = time.monotonic()
        self.load_start = os.getloadavg()[0]
        print(f"\n=== {scenario} {json.dumps(self.params)}", flush=True)

    def metric(self, key, value):
        self.metrics[key] = value
        print(f"  {key} = {value}", flush=True)

    def check(self, name, ok, detail=None):
        self.checks.append({"name": name, "pass": bool(ok), "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail not in (None, {}) else ""), flush=True)
        return ok

    def note(self, s):
        self.notes.append(s)
        print(f"  note: {s}", flush=True)

    def save(self, error=None):
        os.makedirs(RESULTS, exist_ok=True)
        rec = {"scenario": self.scenario, "env": env_record(), "params": self.params,
               "metrics": self.metrics, "checks": self.checks, "notes": self.notes,
               "wall_secs": round(time.monotonic() - self.t0, 1),
               # Other jobs share this VM; load average shows when timings are suspect.
               "loadavg_start_end": [round(self.load_start, 2), round(os.getloadavg()[0], 2)],
               "pass": error is None and all(c["pass"] for c in self.checks)}
        if error:
            rec["error"] = error
        with open(os.path.join(RESULTS, self.scenario + ".jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"=== {self.scenario}: {'PASS' if rec['pass'] else 'FAIL'} ({rec['wall_secs']} s)", flush=True)
        return rec


def workdir(name):
    p = os.path.join(DATA, "work", name)
    rmtree(p)
    os.makedirs(p)
    return p


def mbps(nbytes, secs):
    return round(nbytes / 1e6 / secs, 1) if secs > 0 else None


def ledger_disk(root):
    alloc, apparent = disk_usage(os.path.join(root, ".ledger"))
    return alloc


def restore_and_check(r, root, commit, expected, label, exclude=(".ledger",)):
    rr = ledger("restore", commit, cwd=root, check=False)
    r.metric(f"restore_{label}", rr.m())
    if not r.check(f"restore {label} exits 0", rr.ok(), rr.out[-500:] if not rr.ok() else None):
        return False
    if not r.check(f"restore {label} reports Verified", "Verified" in rr.out or "Already matches" in rr.out, rr.out.strip()[-300:]):
        pass
    ok, detail = compare_manifests(expected, manifest(root, exclude))
    return r.check(f"restore {label}: sha256 of every file matches", ok, detail)


def verify_check(r, root, label="verify"):
    v = ledger("verify", cwd=root, check=False, timeout=7200)
    m = re.search(r"chunks \((.*?)\) verified", v.out)
    v.chunk_bytes = parse_human(m[1]) if m else 0
    r.metric(f"{label}", {**v.m(), "chunk_bytes": v.chunk_bytes, "MBps": mbps(v.chunk_bytes, v.secs)})
    r.check(f"{label} OK", v.ok() and v.out.startswith("OK"), v.out.strip()[-400:])
    return v


# --------------------------------------------------------------------------
# Scenarios: code repositories (2B)
# --------------------------------------------------------------------------

def git_diff_counts(bare, a, b):
    out = git("diff", "--no-renames", "--raw", a, b, cwd=bare)
    c = {"A": 0, "M": 0, "D": 0, "T": 0, "submodule": 0}
    for line in out.splitlines():
        meta = line.split("\t", 1)[0].split()
        # Submodule pointers (gitlinks, mode 160000) are not files in the working tree.
        if "160000" in (meta[0].lstrip(":"), meta[1]):
            c["submodule"] += 1
            continue
        k = meta[4][0]
        c[k] = c.get(k, 0) + 1
    stat_line = git("diff", "--shortstat", a, b, cwd=bare).strip()
    return c, stat_line


def checkout_into(bare, worktree, rev, index):
    env = dict(os.environ, GIT_INDEX_FILE=index)
    r = subprocess.run(["git", f"--git-dir={bare}", f"--work-tree={worktree}", "checkout", "-f", "-q", rev, "--", "."],
                       env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(r.stdout)
    # `checkout <rev> -- .` adds/updates but never deletes: remove files not in rev.
    tracked = set(subprocess.run(["git", f"--git-dir={bare}", "ls-tree", "-r", "-z", "--name-only", rev],
                                 text=True, stdout=subprocess.PIPE).stdout.split("\0")) - {""}
    for dirpath, dirnames, filenames in os.walk(worktree, topdown=False):
        rel_dir = os.path.relpath(dirpath, worktree)
        if rel_dir.split(os.sep)[0] == ".ledger":
            continue
        for fn in filenames:
            rel = os.path.normpath(os.path.join(rel_dir, fn))
            if rel not in tracked:
                os.unlink(os.path.join(dirpath, fn))
        if rel_dir != "." and not os.listdir(dirpath):
            os.rmdir(dirpath)
    return r


def sc_code(name, with_git):
    """Agent switches a large repo between two release tags; snapshot, diff, undo."""
    repo, a, b = GIT_REPOS[name]
    bare = ensure(name)
    scen = f"code-{name}-{'full' if with_git else 'src'}"
    r = Result(scen, {"repo": repo, "from": a, "to": b, "dotgit_snapshotted": with_git})
    root = workdir(scen)
    try:
        t = time.monotonic()
        if with_git:
            git("init", "-q", root)
            git("fetch", "-q", "--depth", "1", f"file://{bare}", f"refs/tags/{a}:refs/tags/{a}",
                f"refs/tags/{b}:refs/tags/{b}", cwd=root)
            git("-c", "advice.detachedHead=false", "checkout", "-q", a, cwd=root)
        else:
            checkout_into(bare, root, a, os.path.join(DATA, "work", scen + ".index"))
        r.metric("git_checkout_a_secs", round(time.monotonic() - t, 2))
        mA = manifest(root)
        mA_src = {k: v for k, v in mA.items() if not k.startswith(".git" + os.sep) and k != ".git"}
        raw_a = tree_bytes(mA)
        r.metric("files_a", tree_files(mA))
        r.metric("bytes_a", raw_a)
        r.metric("dotgit_bytes", raw_a - tree_bytes(mA_src))
        time.sleep(2.1)  # let the racy-timestamp window pass so the timing below is representative

        init = ledger("init", cwd=root)
        r.metric("init_snapshot", {**init.m(), "MBps": mbps(raw_a, init.secs)})
        disk1 = ledger_disk(root)
        r.metric("ledger_disk_after_a", disk1)
        r.metric("ratio_raw_over_disk_a", round(raw_a / disk1, 2))

        s2 = ledger("snapshot", "-m", "noop", cwd=root)
        r.metric("resnapshot_nochange", {**s2.m(), **parse_snapshot(s2.out)})
        r.check("re-snapshot with no change creates no commit", "No changes" in s2.out, s2.out.strip()[:200])

        # The "agent": switch the working tree to tag B.
        t = time.monotonic()
        if with_git:
            git("-c", "advice.detachedHead=false", "checkout", "-q", b, cwd=root)
        else:
            checkout_into(bare, root, b, os.path.join(DATA, "work", scen + ".index"))
        r.metric("git_checkout_b_secs", round(time.monotonic() - t, 2))
        mB = manifest(root)
        raw_b = tree_bytes(mB)
        r.metric("files_b", tree_files(mB))
        gc_counts, shortstat = git_diff_counts(bare, a, b)
        r.metric("git_diff_name_status", gc_counts)
        r.metric("git_diff_shortstat", shortstat)

        # Independent check of change set: manifest diff A vs B.
        mdiff = {
            "added": sum(1 for p in mB if p not in mA and mB[p][0] != "d"),
            "deleted": sum(1 for p in mA if p not in mB and mA[p][0] != "d"),
            "modified": sum(1 for p in mA if p in mB and mA[p] != mB[p] and mA[p][0] != "d"),
        }
        r.metric("manifest_diff_counts", mdiff)

        snap = ledger("snapshot", "-m", f"checkout {b}", cwd=root)
        ps = parse_snapshot(snap.out)
        r.metric("snapshot_b", {**snap.m(), **ps, "MBps_hashed": mbps(ps.get("bytes_hashed", 0), snap.secs)})
        snap2 = ledger("snapshot", "-m", "noop", cwd=root)
        r.metric("resnapshot_b_nochange", {**snap2.m(), **parse_snapshot(snap2.out)})
        disk2 = ledger_disk(root)
        r.metric("ledger_disk_after_b", disk2)
        r.metric("incremental_disk_b", disk2 - disk1)
        r.metric("ratio_two_versions_raw_over_disk", round((raw_a + raw_b) / disk2, 2))
        commits = log_commits(root)
        cA, cB = commits[-1]["id"], commits[0]["id"]

        # Probe-only status after the commit (no changes expected).
        st = ledger("status", "--limit", "0", cwd=root)
        r.metric("status_after_snapshot", st.m())
        d = ledger("diff", cA, cB, "--limit", "0", cwd=root)
        led = parse_summary(d.out)
        r.metric("diff_a_b", {**d.m(), **(led or {})})
        if led is not None and not with_git:
            exp = {"A": led["added"] + led["renamed"], "M": led["modified"] + led["other"], "D": led["deleted"] + led["renamed"]}
            got = {"A": gc_counts["A"], "M": gc_counts["M"] + gc_counts.get("T", 0), "D": gc_counts["D"]}
            r.check("ledger diff counts == git diff --no-renames (A/M/D, renames split)", exp == got,
                    {"ledger": exp, "git": got})
        elif with_git and led is not None:
            r.note("with .git the ledger diff also counts .git/ paths; source-tree exactness is checked by the sha256 manifests")
        # Undo: back to A, byte-identical.
        restore_and_check(r, root, cA, mA, "to_A")
        if with_git:
            gs = git("status", "--porcelain", "--untracked-files=no", cwd=root, check=False)
            r.check("git status clean after restoring .git + tree", gs.strip() == "", gs[:300])
            fsck = subprocess.run(["git", "fsck", "--connectivity-only", "--no-dangling"], cwd=root, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            r.check("git fsck after restore", fsck.returncode == 0, fsck.stdout[-300:])
            r.check("git HEAD after restore is tag A", git("describe", "--tags", "--exact-match", cwd=root, check=False).strip() == a)
        # And forward again to B.
        restore_and_check(r, root, cB, mB, "to_B")
        s3 = ledger("snapshot", "-m", "after restores", cwd=root)
        r.metric("snapshot_after_restores", {**s3.m(), **parse_snapshot(s3.out)})

        g = ledger("gc", "--grace-secs", "0", cwd=root)
        r.metric("gc", {**g.m(), "out": g.out.strip()[-300:]})
        disk3 = ledger_disk(root)
        r.metric("ledger_disk_after_gc", disk3)
        v = verify_check(r, root)
        r.metric("verify_MBps", mbps(v.chunk_bytes, v.secs))
        stats = ledger("stats", cwd=root)
        r.metric("stats", stats.out.strip())
        r.check("no ledger command used > 2 GB RSS",
                max(init.rss_kb, snap.rss_kb, v.rss_kb) < 2 * 1024 * 1024,
                {"max_rss_mb": round(max(init.rss_kb, snap.rss_kb, v.rss_kb) / 1024)})
        return r.save()
    except Exception as e:
        r.note(f"exception: {e}")
        return r.save(error=str(e)[:2000])


# --------------------------------------------------------------------------
# Scenario: scripted agent session via `ledger run` (2B)
# --------------------------------------------------------------------------

AGENT_SCRIPT = r'''
import hashlib, json, os, re, shutil, sys, time, stat
root, log = sys.argv[1], sys.argv[2]

def manifest():
    out = {}
    for dp, dns, fns in os.walk(root):
        rd = os.path.relpath(dp, root)
        if rd == ".":
            dns[:] = [d for d in dns if d != ".ledger"]
        for d in dns:
            p = os.path.join(dp, d)
            rel = os.path.normpath(os.path.join(rd, d))
            out[rel] = ["l", 0, 0, os.readlink(p)] if os.path.islink(p) else ["d", 0, 0, ""]
        for fn in fns:
            p = os.path.join(dp, fn); st = os.lstat(p)
            rel = os.path.normpath(os.path.join(rd, fn))
            if stat.S_ISLNK(st.st_mode):
                out[rel] = ["l", 0, 0, os.readlink(p)]
            else:
                out[rel] = ["f", stat.S_IMODE(st.st_mode), st.st_size, hashlib.sha256(open(p, "rb").read()).hexdigest()]
    h = hashlib.sha256()
    for k in sorted(out):
        h.update(json.dumps([k, *out[k]]).encode())
    return h.hexdigest()

def step(name):
    with open(log, "a") as f:
        f.write(json.dumps({"step": name, "digest": manifest(), "t": time.time()}) + "\n")
    time.sleep(3.5)  # quiet period > --quiet-secs so a checkpoint lands between steps

# 1. sed-style rename of an identifier across many files
n = 0
for dp, dns, fns in os.walk(os.path.join(root, "pkg")):
    for fn in fns:
        if fn.endswith(".go"):
            p = os.path.join(dp, fn)
            s = open(p, encoding="utf-8", errors="surrogateescape").read()
            t = s.replace("context.Context", "ctx.Context")
            if t != s:
                open(p, "w", encoding="utf-8", errors="surrogateescape").write(t); n += 1
print("rewrote", n, "files", flush=True)
step("sed")
# 2. delete a directory
shutil.rmtree(os.path.join(root, "test", "e2e"))
step("rmdir")
# 3. add files
os.makedirs(os.path.join(root, "agent_notes"))
for i in range(200):
    open(os.path.join(root, "agent_notes", f"note_{i:03}.md"), "w").write(f"# note {i}\n" + "lorem ipsum\n" * i)
step("add")
# 4. rename files and a directory
os.rename(os.path.join(root, "README.md"), os.path.join(root, "README.rst"))
os.rename(os.path.join(root, "hack"), os.path.join(root, "scripts_hack"))
step("rename")
# 5. a destructive mistake: truncate a big file and delete a go.mod
open(os.path.join(root, "go.sum"), "w").close()
os.unlink(os.path.join(root, "go.mod"))
step("mistake")
'''


def sc_agent_session(name="kubernetes"):
    repo, a, b = GIT_REPOS[name]
    bare = ensure(name)
    scen = f"agent-session-{name}"
    r = Result(scen, {"repo": repo, "rev": b, "quiet_secs": 2})
    root = workdir(scen)
    try:
        checkout_into(bare, root, b, os.path.join(DATA, "work", scen + ".index"))
        time.sleep(2.1)
        ledger("init", cwd=root)
        m0 = manifest(root)
        scripts = os.path.join(DATA, "work", scen + "-scripts")
        os.makedirs(scripts, exist_ok=True)
        agent = os.path.join(scripts, "agent.py")
        with open(agent, "w") as f:
            f.write(AGENT_SCRIPT)
        steplog = os.path.join(scripts, "steps.jsonl")
        if os.path.exists(steplog):
            os.unlink(steplog)
        run = ledger("run", "--name", "scripted agent", "--", sys.executable, "-I", agent, root, steplog, cwd=root, check=False)
        r.metric("run", run.m())
        r.check("ledger run exits 0", run.ok(), run.out[-800:] if not run.ok() else None)
        steps = [json.loads(l) for l in open(steplog)]
        summ = parse_summary(run.out)
        r.metric("run_summary", summ)
        flags = " | ".join((summ or {}).get("flags", []))
        r.check("flag: folder deleted test/e2e", "folder deleted: test/e2e" in flags, flags[:400])
        r.check("flag: file emptied go.sum", "file emptied: go.sum" in flags, flags[:400])
        r.check("flag: bulk rewrite", "bulk rewrite" in flags, flags[:400])
        r.check("README.md -> README.rst reported as rename", "README.md -> README.rst" in run.out)
        rev = ledger("review", "1", "--limit", "100000", cwd=root)
        r.metric("review", rev.m())
        cps = [l.split()[0] for l in rev.out.splitlines() if l.startswith("  k_")]
        r.metric("checkpoints", len(cps))
        r.check("one checkpoint per agent step (>= 5 commits incl. start)", len(cps) >= 5, {"commits": len(cps)})
        # Each checkpoint should restore to exactly one of the agent's recorded states.
        digests = {s["digest"]: s["step"] for s in steps}
        digests[manifest_digest(m0)] = "start"
        matched = []
        for c in cps:
            rr = ledger("restore", c, cwd=root, check=False)
            if not rr.ok():
                matched.append((c, "restore failed: " + rr.out[-200:]))
                continue
            dg = manifest_digest(manifest(root))
            matched.append((c, digests.get(dg, "NO MATCH")))
        r.metric("checkpoint_states", matched)
        r.check("every checkpoint restores to a state the agent actually produced",
                all(s in digests.values() for _, s in matched), matched)
        r.check("checkpoints cover every agent step",
                {s["step"] for s in steps} <= {s for _, s in matched}, matched)
        # Back to end state, then undo the session.
        last = cps[-1] if cps else None  # review lists checkpoints oldest first
        if last:
            ledger("restore", last, cwd=root, check=False)
        # Undo refuses if a file changed after the session.
        with open(os.path.join(root, "agent_notes", "note_000.md"), "a") as f:
            f.write("human edit after session\n")
        u1 = ledger("undo", "1", cwd=root, check=False)
        r.check("undo refuses when files changed after the session", not u1.ok() or "Nothing" in u1.out, u1.out[-300:])
        # Partial undo of a path.
        u2 = ledger("undo", "1", "go.sum", "go.mod", cwd=root, check=False)
        r.metric("undo_paths", u2.m())
        cur = manifest(root)
        ok = cur.get("go.sum") == m0.get("go.sum") and cur.get("go.mod") == m0.get("go.mod") and "agent_notes" in cur
        r.check("partial undo restores only the named paths", u2.ok() and ok, u2.out[-300:])
        u3 = ledger("undo", "1", "--force", cwd=root, check=False)
        r.metric("undo_all_force", u3.m())
        r.check("undo --force exits 0", u3.ok(), u3.out[-300:])
        ok, detail = compare_manifests(m0, manifest(root))
        r.check("after undo: sha256 of every file equals pre-session state", ok, detail)
        verify_check(r, root)
        return r.save()
    except Exception as e:
        r.note(f"exception: {e}")
        return r.save(error=str(e)[:2000])


# --------------------------------------------------------------------------
# Scenario: model checkpoints (heavy data)
# --------------------------------------------------------------------------

def copy_tree(src, dst, files=None):
    os.makedirs(dst, exist_ok=True)
    for dirpath, _, filenames in os.walk(src):
        for fn in filenames:
            if fn.endswith(".part") or fn == ".fetched.json":
                continue
            s = os.path.join(dirpath, fn)
            rel = os.path.relpath(s, src)
            if files is not None and rel not in files:
                continue
            d = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copyfile(s, d)


def sc_models(pair):
    base_name, ft_name = MODEL_PAIRS[pair]
    base, ft = ensure(base_name), ensure(ft_name)
    scen = f"models-{pair}"
    r = Result(scen, {"base": HF_MODELS[base_name][0], "finetune": HF_MODELS[ft_name][0]})
    try:
        # (a) side by side: base/ and finetune/ in one folder (a model zoo).
        root = workdir(scen + "-zoo")
        copy_tree(base, os.path.join(root, "base"))
        mb = manifest(root)
        raw_base = tree_bytes(mb)
        r.metric("base_bytes", raw_base)
        time.sleep(2.1)
        init = ledger("init", cwd=root)
        d_base = ledger_disk(root)
        r.metric("snapshot_base", {**init.m(), "MBps": mbps(raw_base, init.secs), "disk": d_base,
                                   "ratio": round(raw_base / d_base, 3)})
        # Only the files the base also has (the fine-tune repo may ship extra exports).
        common = {k for k, v in manifest(base).items() if v[0] == "f" and k != ".fetched.json"}
        common &= {k for k, v in manifest(ft).items() if v[0] == "f"}
        r.metric("common_files", sorted(common))
        copy_tree(ft, os.path.join(root, "finetune"), common)
        m2 = manifest(root)
        raw_ft = tree_bytes(m2) - raw_base
        time.sleep(2.1)
        s = ledger("snapshot", "-m", "add finetune", cwd=root)
        d_both = ledger_disk(root)
        ps = parse_snapshot(s.out)
        r.metric("snapshot_finetune", {**s.m(), **ps, "MBps": mbps(raw_ft, s.secs), "disk_increment": d_both - d_base,
                                       "finetune_bytes": raw_ft, "ratio_finetune": round(raw_ft / max(1, d_both - d_base), 3)})
        r.metric("ratio_zoo_total", round((raw_base + raw_ft) / d_both, 3))
        # Read back every safetensors via `ledger cat`, check sha256 and time it.
        head = head_commit(root)
        tot = 0
        t = time.monotonic()
        bad = []
        for rel, v in m2.items():
            if v[0] != "f" or v[2] < 1 << 20:
                continue
            p = subprocess.Popen([LEDGER, "cat", head, rel], cwd=root, stdout=subprocess.PIPE)
            h = hashlib.sha256()
            for blk in iter(lambda: p.stdout.read(4 << 20), b""):
                h.update(blk)
            p.wait()
            tot += v[2]
            if h.hexdigest() != v[3] or p.returncode:
                bad.append(rel)
        secs = time.monotonic() - t
        r.metric("cat_large_files", {"bytes": tot, "secs": round(secs, 2), "MBps": mbps(tot, secs)})
        r.check("ledger cat: sha256 of every large file matches", not bad, bad)
        # Full restore after deleting everything.
        for n in ("base", "finetune"):
            shutil.rmtree(os.path.join(root, n))
        restore_and_check(r, root, head, m2, "zoo_after_delete")
        v = verify_check(r, root)
        r.metric("verify_MBps", mbps(v.chunk_bytes, v.secs))
        rmtree(root)

        # (b) in place: fine-tune overwrites the base files at the same paths
        #     (how a training run's output dir evolves). This is where a delta
        #     transform keyed on the previous version of the path applies.
        root = workdir(scen + "-inplace")
        copy_tree(base, root)
        time.sleep(2.1)
        ledger("init", cwd=root)
        d0 = ledger_disk(root)
        mbase = manifest(root)
        for rel in common:
            shutil.copyfile(os.path.join(ft, rel), os.path.join(root, rel))
        mft = manifest(root)
        time.sleep(2.1)
        s = ledger("snapshot", "-m", "finetune overwrite", cwd=root)
        d1 = ledger_disk(root)
        ps = parse_snapshot(s.out)
        r.metric("inplace_snapshot", {**s.m(), **ps, "disk_increment": d1 - d0,
                                      "ratio_finetune": round(tree_bytes(mft) / max(1, d1 - d0), 3)})
        commits = log_commits(root)
        restore_and_check(r, root, commits[-1]["id"], mbase, "inplace_to_base")
        restore_and_check(r, root, commits[0]["id"], mft, "inplace_to_finetune")
        verify_check(r, root, "verify_inplace")
        rmtree(root)
        return r.save()
    except Exception as e:
        r.note(f"exception: {e}")
        return r.save(error=str(e)[:2000])


# --------------------------------------------------------------------------
# Scenario: robot datasets (Part 1)
# --------------------------------------------------------------------------

EP_RE = re.compile(r"episode_(\d+)")


def sc_robot(name):
    src = ensure(name)
    scen = f"robot-{name}"
    r = Result(scen, {"dataset": HF_DATASETS[name][0], "rev": HF_DATASETS[name][1]})
    root = workdir(scen)
    try:
        allfiles = []
        for dirpath, _, filenames in os.walk(src):
            for fn in filenames:
                if fn.endswith(".part") or fn == ".fetched.json":
                    continue
                allfiles.append(os.path.relpath(os.path.join(dirpath, fn), src))
        eps = sorted({int(m[1]) for f in allfiles for m in [EP_RE.search(f)] if m})
        half = eps[len(eps) // 2] if eps else 0
        first = {f for f in allfiles if (m := EP_RE.search(f)) and int(m[1]) < half}
        meta = [f for f in allfiles if not EP_RE.search(f)]
        # Phase 1: first half of the episodes, plus metadata truncated to match.
        copy_tree(src, root, first | set(meta))
        for f in meta:
            if f.endswith(".jsonl"):
                lines = open(os.path.join(src, f)).read().splitlines(True)
                keep = [l for l in lines if '"episode_index"' not in l or int(re.search(r'"episode_index":\s*(\d+)', l)[1]) < half]
                open(os.path.join(root, f), "w").writelines(keep)
        m1 = manifest(root)
        raw1 = tree_bytes(m1)
        exts = {}
        for k, v in m1.items():
            if v[0] == "f":
                e = k.rsplit(".", 1)[-1]
                exts[e] = exts.get(e, 0) + v[2]
        r.metric("phase1", {"episodes": len([e for e in eps if e < half]), "files": tree_files(m1), "bytes": raw1, "bytes_by_ext": exts})
        time.sleep(2.1)
        init = ledger("init", cwd=root)
        d1 = ledger_disk(root)
        r.metric("snapshot_phase1", {**init.m(), "MBps": mbps(raw1, init.secs), "disk": d1, "ratio": round(raw1 / d1, 3)})
        # Phase 2: the rest of the episodes arrive (recording continues).
        copy_tree(src, root, set(allfiles) - first - set(meta))
        for f in meta:
            shutil.copyfile(os.path.join(src, f), os.path.join(root, f))
        m2 = manifest(root)
        raw2 = tree_bytes(m2)
        time.sleep(2.1)
        s = ledger("snapshot", "-m", "append episodes", cwd=root)
        ps = parse_snapshot(s.out)
        d2 = ledger_disk(root)
        r.metric("snapshot_phase2", {**s.m(), **ps, "new_bytes": raw2 - raw1, "MBps_new": mbps(raw2 - raw1, s.secs),
                                     "disk_increment": d2 - d1})
        r.check("append re-reads only new/changed files",
                ps.get("files_hashed", 1e9) <= (tree_files(m2) - tree_files(m1)) + len(meta),
                {"hashed": ps.get("files_hashed"), "new_files": tree_files(m2) - tree_files(m1), "meta": len(meta)})
        r.check("append stores <= 1.05x the new bytes",
                (d2 - d1) <= 1.05 * (raw2 - raw1) + 4 * 1024 * 1024, {"disk_inc": d2 - d1, "new": raw2 - raw1})
        v = verify_check(r, root)
        r.metric("verify_MBps", mbps(v.chunk_bytes, v.secs))
        commits = log_commits(root)
        restore_and_check(r, root, commits[-1]["id"], m1, "to_phase1")
        restore_and_check(r, root, commits[0]["id"], m2, "to_phase2")
        # Range reads (pending: `ledger cat --offset --length` with Bao verification).
        h = ledger("cat", "--help", cwd=root, check=False)
        if "--offset" in h.out:
            vids = sorted(k for k, v in m2.items() if v[0] == "f" and k.endswith(".mp4"))
            okc, t, n = True, time.monotonic(), 0
            for k in vids[:50]:
                size = m2[k][2]
                off, ln = size // 3, min(1 << 20, size - size // 3)
                rr = subprocess.run([LEDGER, "cat", commits[0]["id"], k, "--offset", str(off), "--length", str(ln)],
                                    cwd=root, stdout=subprocess.PIPE)
                with open(os.path.join(root, k), "rb") as f:
                    f.seek(off)
                    okc &= rr.returncode == 0 and rr.stdout == f.read(ln)
                n += ln
            r.metric("range_reads", {"count": min(50, len(vids)), "bytes": n, "secs": round(time.monotonic() - t, 2)})
            r.check("range reads return the exact bytes", okc)
        else:
            r.note("range reads pending: `ledger cat --offset/--length` not available in this build")
        return r.save()
    except Exception as e:
        r.note(f"exception: {e}")
        return r.save(error=str(e)[:2000])


# --------------------------------------------------------------------------
# Scenarios: failure and scale
# --------------------------------------------------------------------------

def gen_small_files(root, n, seed=1):
    """n small files, 64 B .. 16 KiB, code-like text, 1000 files per directory."""
    import random
    rnd = random.Random(seed)
    words = [hashlib.md5(str(i).encode()).hexdigest()[: rnd.randint(3, 10)] for i in range(5000)]
    for i in range(n):
        d = os.path.join(root, f"d{i // 100000:02}", f"s{(i // 1000) % 100:02}")
        if i % 1000 == 0:
            os.makedirs(d, exist_ok=True)
        size = int(min(16384, max(64, rnd.lognormvariate(7, 1))))
        body = []
        total = 0
        while total < size:
            w = words[rnd.randrange(5000)]
            body.append(w)
            total += len(w) + 1
        with open(os.path.join(d, f"f{i:07}.txt"), "w") as f:
            f.write(f"// file {i}\n" + " ".join(body)[:size])


def sc_many_files(n=1_000_000):
    scen = f"scale-{n // 1000}k-files"
    r = Result(scen, {"files": n})
    src = os.path.join(DATA, "gen", f"small-{n}")
    try:
        if not os.path.exists(src + ".done"):
            rmtree(src)
            t = time.monotonic()
            gen_small_files(src, n)
            open(src + ".done", "w").close()
            r.metric("generate_secs", round(time.monotonic() - t, 1))
        root = src  # snapshot in place; .ledger is removed at the end
        rmtree(os.path.join(root, ".ledger"))
        t = time.monotonic()
        m0 = manifest(root)
        r.metric("manifest_secs", round(time.monotonic() - t, 1))
        raw = tree_bytes(m0)
        alloc, _ = disk_usage(root)
        r.metric("raw_bytes", raw)
        r.metric("raw_allocated", alloc)
        init = ledger("init", cwd=root, timeout=7200)
        d = ledger_disk(root)
        r.metric("init_snapshot", {**init.m(), "files_per_sec": round(n / init.secs), "disk": d,
                                   "ratio_raw_over_disk": round(raw / d, 2)})
        s = ledger("snapshot", "-m", "noop", cwd=root)
        r.metric("resnapshot_nochange", {**s.m(), **parse_snapshot(s.out)})
        r.check("re-snapshot of 1M unchanged files < 10 s", s.secs < 10, round(s.secs, 2))
        changed = sorted(k for k, v in m0.items() if v[0] == "f")[::max(1, n // 100)][:100]
        for k in changed:
            with open(os.path.join(root, k), "a") as f:
                f.write("\nchanged\n")
        time.sleep(2.1)
        s = ledger("snapshot", "-m", "100 changed", cwd=root)
        ps = parse_snapshot(s.out)
        r.metric("resnapshot_100_changed", {**s.m(), **ps})
        r.check("100 changed -> exactly 100 rehashed", ps.get("files_hashed") == 100, ps)
        st = ledger("status", cwd=root)
        r.metric("status_nochange", st.m())
        v = verify_check(r, root)
        # Restore the original state of the 100 files.
        commits = log_commits(root)
        restore_and_check(r, root, commits[-1]["id"], m0, "to_initial")
        g = ledger("gc", "--grace-secs", "0", cwd=root)
        r.metric("gc", {**g.m(), "out": g.out.strip()[-200:]})
        r.check("peak RSS of init < 4 GB", init.rss_kb < 4 * 1024 * 1024, round(init.rss_kb / 1024))
        rmtree(os.path.join(root, ".ledger"))
        return r.save()
    except Exception as e:
        r.note(f"exception: {e}")
        return r.save(error=str(e)[:2000])


def gen_big_file(path, size, seed=7):
    """A checkpoint-like file: bf16-ish noise (exponent bytes repetitive) plus some zero runs."""
    import numpy as np
    rng = np.random.default_rng(seed)
    blk = 64 << 20
    with open(path, "wb") as f:
        left = size
        i = 0
        while left > 0:
            n = min(blk, left)
            if i % 8 == 7:
                a = np.zeros(n, dtype=np.uint8)
            else:
                x = rng.standard_normal(n // 2, dtype=np.float32) * 0.02
                a = (x.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)
                if a.size < n:
                    a = np.concatenate([a, np.zeros(n - a.size, np.uint8)])
            f.write(a[:n].tobytes())
            left -= n
            i += 1


def sc_big_file(gb=10):
    scen = f"scale-{gb}gb-file"
    r = Result(scen, {"gib": gb})
    root = os.path.join(DATA, "gen", f"big-{gb}")
    path = os.path.join(root, "model.safetensors")
    try:
        os.makedirs(root, exist_ok=True)
        size = gb << 30
        if not (os.path.exists(path) and os.path.getsize(path) == size and os.path.exists(path + ".sha256")):
            t = time.monotonic()
            gen_big_file(path, size)
            open(path + ".sha256", "w").write(file_sha256(path))
            r.metric("generate_secs", round(time.monotonic() - t, 1))
        rmtree(os.path.join(root, ".ledger"))
        sha0 = open(path + ".sha256").read().strip()
        m0 = manifest(root)
        time.sleep(2.1)
        init = ledger("init", cwd=root, timeout=7200)
        d = ledger_disk(root)
        r.metric("init_snapshot", {**init.m(), "MBps": mbps(size, init.secs), "disk": d, "ratio": round(size / d, 3)})
        # Append 1 MiB (training log appended to a shard), and flip 4 KiB in the middle.
        with open(path, "r+b") as f:
            f.seek(size // 2)
            f.write(os.urandom(4096))
            f.seek(0, 2)
            f.write(os.urandom(1 << 20))
        time.sleep(2.1)
        s = ledger("snapshot", "-m", "edit", cwd=root)
        ps = parse_snapshot(s.out)
        d2 = ledger_disk(root)
        r.metric("snapshot_edit", {**s.m(), **ps, "disk_increment": d2 - d})
        r.check("4 KiB edit + 1 MiB append stores < 64 MiB new", d2 - d < 64 << 20, d2 - d)
        commits = log_commits(root)
        t = time.monotonic()
        p = subprocess.Popen([LEDGER, "cat", commits[-1]["id"], "model.safetensors"], cwd=root, stdout=subprocess.PIPE)
        h = hashlib.sha256()
        for blk in iter(lambda: p.stdout.read(8 << 20), b""):
            h.update(blk)
        p.wait()
        secs = time.monotonic() - t
        r.metric("cat_original", {"secs": round(secs, 2), "MBps": mbps(size, secs)})
        r.check("ledger cat of original version: sha256 matches", h.hexdigest() == sha0)
        v = verify_check(r, root)
        r.metric("verify_MBps", mbps(v.chunk_bytes, v.secs))
        restore_and_check(r, root, commits[-1]["id"], m0, "to_original")
        r.check("peak RSS of init < 1 GB", init.rss_kb < 1 << 20, round(init.rss_kb / 1024))
        rmtree(os.path.join(root, ".ledger"))
        return r.save()
    except Exception as e:
        r.note(f"exception: {e}")
        return r.save(error=str(e)[:2000])


def sc_sigkill():
    """SIGKILL ledger at several points during snapshot and restore; the repo must stay consistent."""
    scen = "failure-sigkill"
    r = Result(scen, {})
    try:
        bare = ensure("linux")
        root = workdir(scen)
        idx = os.path.join(DATA, "work", scen + ".index")
        checkout_into(bare, root, GIT_REPOS["linux"][1], idx)
        mA = manifest(root)
        results = []
        # 1. Kill the initial snapshot at increasing delays.
        for delay in (0.5, 1.5, 3.0):
            rmtree(os.path.join(root, ".ledger"))
            p = subprocess.Popen([LEDGER, "init"], cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            time.sleep(delay)
            killed = p.poll() is None
            p.send_signal(signal.SIGKILL)
            p.wait()
            if not os.path.isdir(os.path.join(root, ".ledger")):
                results.append({"delay": delay, "state": "no repo yet"})
                continue
            lroot = os.path.join(root, ".ledger")
            tmp_files = lambda: sum(1 for dp, _, fns in os.walk(lroot) for f in fns if f.startswith(".tmp-"))
            n_tmp = tmp_files()
            v = ledger("verify", cwd=root, check=False, timeout=600)
            s = ledger("snapshot", "-m", "after kill", cwd=root, check=False, timeout=600)
            g = ledger("gc", "--grace-secs", "0", cwd=root, check=False, timeout=600)
            n_tmp_gc = tmp_files()
            v2 = ledger("verify", cwd=root, check=False, timeout=600)
            results.append({"delay": delay, "killed_while_running": killed, "verify_rc": v.rc, "verify": v.out.strip()[-160:],
                            "snapshot_rc": s.rc, "snapshot": s.out.strip()[-160:], "verify2_rc": v2.rc,
                            "tmp_files_after_kill": n_tmp, "tmp_files_after_gc": n_tmp_gc, "gc": g.out.strip()[-160:]})
            r.check(f"kill init at {delay}s: next snapshot succeeds and verify passes", s.ok() and v2.ok(),
                    {"snapshot": s.out.strip()[-200:], "verify": v2.out.strip()[-200:]})
        r.metric("kill_init", results)
        # 2. Kill a restore mid-way, then restore again: tree must be exact.
        rmtree(os.path.join(root, ".ledger"))
        ledger("init", cwd=root)
        cA = head_commit(root)
        checkout_into(bare, root, GIT_REPOS["linux"][2], idx)
        time.sleep(2.1)
        ledger("snapshot", "-m", "B", cwd=root)
        mB = manifest(root)
        kills = []
        for delay in (1.0, 2.5):
            p = subprocess.Popen([LEDGER, "restore", cA], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            time.sleep(delay)
            alive = p.poll() is None
            p.send_signal(signal.SIGKILL)
            p.wait()
            st = ledger("status", cwd=root, check=False)
            kills.append({"delay": delay, "killed_while_running": alive, "status": st.out.strip()[:200]})
            stray = [f for dp, _, fns in os.walk(root) for f in fns if f.startswith(".ledger-restore-")]
            kills[-1]["stray_restore_temp_files"] = len(stray)
        r.metric("kill_restore", kills)
        restore_and_check(r, root, cA, mA, "after_killed_restores_to_A")
        v = verify_check(r, root)
        return r.save()
    except Exception as e:
        r.note(f"exception: {e}")
        return r.save(error=str(e)[:2000])


def sc_model_repo(name):
    """A whole model repo as published (safetensors + ONNX exports + logs): dedup of identical exports."""
    src = ensure(name)
    scen = f"models-repo-{name}"
    r = Result(scen, {"repo": HF_MODELS[name][0]})
    root = workdir(scen)
    try:
        copy_tree(src, root)
        m = manifest(root)
        raw = tree_bytes(m)
        by_hash = {}
        for k, v in m.items():
            if v[0] == "f":
                by_hash.setdefault(v[3], []).append(k)
        unique = sum(m[ks[0]][2] for ks in by_hash.values())
        r.metric("raw_bytes", raw)
        r.metric("unique_file_bytes", unique)
        dups = [ks for ks in by_hash.values() if len(ks) > 1]
        r.metric("identical_file_groups", dups)
        # Hold the second copy of each duplicate back, snapshot, then add it: it must cost ~nothing.
        held = os.path.join(DATA, "work", scen + "-held")
        rmtree(held)
        os.makedirs(held)
        for i, ks in enumerate(dups):
            for k in ks[1:]:
                os.rename(os.path.join(root, k), os.path.join(held, f"{i}-{os.path.basename(k)}"))
        time.sleep(2.1)
        init = ledger("init", cwd=root, timeout=7200)
        d = ledger_disk(root)
        r.metric("init_snapshot", {**init.m(), "MBps": mbps(raw, init.secs), "disk": d, "ratio": round(raw / d, 3)})
        for i, ks in enumerate(dups):
            for k in ks[1:]:
                os.rename(os.path.join(held, f"{i}-{os.path.basename(k)}"), os.path.join(root, k))
        s2 = ledger("snapshot", "-m", "add byte-identical copies", cwd=root)
        ps = parse_snapshot(s2.out)
        d2 = ledger_disk(root)
        r.metric("snapshot_duplicates", {**s2.m(), **ps, "disk_increment": d2 - d})
        r.check("byte-identical copies add no chunks and < 1 MiB on disk", ps.get("chunks_new") == 0 and d2 - d < 1 << 20,
                {"chunks_new": ps.get("chunks_new"), "disk_increment": d2 - d})
        r.metric("ratio_total", round(raw / d2, 3))
        v = verify_check(r, root)
        r.metric("verify_MBps", mbps(v.chunk_bytes, v.secs))
        for k in list(m):
            if k.startswith("onnx") and m[k][0] == "f":
                os.unlink(os.path.join(root, k))
        restore_and_check(r, root, head_commit(root), m, "after_deleting_onnx")
        rmtree(root)
        return r.save()
    except Exception as e:
        r.note(f"exception: {e}")
        return r.save(error=str(e)[:2000])


def sc_enospc():
    """Snapshot into a nearly full filesystem (a 300 MiB tmpfs, never the real disk)."""
    scen = "failure-enospc"
    r = Result(scen, {"fs": "tmpfs 300 MiB"})
    mnt = os.path.join(DATA, "mnt-small")
    os.makedirs(mnt, exist_ok=True)
    if os.path.ismount(mnt):
        sh(["umount", mnt])
    try:
        sh(["mount", "-t", "tmpfs", "-o", "size=300m", "tmpfs", mnt])
    except Exception as e:
        r.note(f"cannot mount tmpfs ({e}); skipped")
        return r.save()
    try:
        root = os.path.join(mnt, "folder")
        os.makedirs(root)
        def rnd(path, mb):
            with open(path, "wb") as f:
                for _ in range(mb):
                    f.write(os.urandom(1 << 20))
        # 300 MiB fs: data1 60 + its copy in .ledger 60 + data2 70 + filler 60 = 250 used, so
        # storing data2 (70) cannot fit; removing the filler frees enough for it.
        rnd(os.path.join(root, "data1.bin"), 60)
        m1 = manifest(root)
        time.sleep(2.1)
        ledger("init", cwd=root)
        rnd(os.path.join(root, "data2.bin"), 70)
        rnd(os.path.join(mnt, "filler.bin"), 60)  # outside the folder
        time.sleep(2.1)
        before = ledger_disk(root)
        head0 = head_commit(root)
        s = ledger("snapshot", "-m", "too big", cwd=root, check=False)
        r.metric("snapshot_enospc", {"rc": s.rc, "out": s.out.strip()[-400:]})
        r.check("snapshot fails with a clean error (non-zero exit, mentions space)", s.rc != 0 and ("space" in s.out.lower() or "28" in s.out), s.out.strip()[-300:])
        r.check("HEAD did not move", head_commit(root) == head0)
        after = ledger_disk(root)
        r.metric("ledger_bytes_leaked_by_failed_snapshot", after - before)
        free = shutil.disk_usage(mnt).free
        r.metric("free_after_failure", free)
        v = ledger("verify", cwd=root, check=False)
        r.check("verify passes after ENOSPC", v.ok(), v.out.strip()[-300:])
        os.unlink(os.path.join(mnt, "filler.bin"))
        r.metric("free_after_freeing_filler", shutil.disk_usage(mnt).free)
        s2 = ledger("snapshot", "-m", "after freeing space", cwd=root, check=False)
        r.metric("snapshot_after_free", {"rc": s2.rc, "out": s2.out.strip()[-300:]})
        r.check("snapshot succeeds once space is freed", s2.ok(), s2.out.strip()[-300:])
        if not s2.ok():
            g = ledger("gc", "--grace-secs", "0", cwd=root, check=False)
            r.metric("gc_after", g.out.strip()[-300:])
            s3 = ledger("snapshot", "-m", "after gc", cwd=root, check=False)
            r.check("snapshot succeeds after gc", s3.ok(), s3.out.strip()[-300:])
        m2 = manifest(root)
        os.unlink(os.path.join(root, "data1.bin"))
        restore_and_check(r, root, head_commit(root), m2, "after_enospc")
        verify_check(r, root)
        return r.save()
    except Exception as e:
        r.note(f"exception: {e}")
        return r.save(error=str(e)[:2000])
    finally:
        sh(["umount", mnt], check=False)


SCENARIOS = {
    "code-linux-src": lambda: sc_code("linux", False),
    "code-linux-full": lambda: sc_code("linux", True),
    "code-kubernetes-src": lambda: sc_code("kubernetes", False),
    "code-kubernetes-full": lambda: sc_code("kubernetes", True),
    "code-pytorch-src": lambda: sc_code("pytorch", False),
    "code-pytorch-full": lambda: sc_code("pytorch", True),
    "agent-session-kubernetes": lambda: sc_agent_session("kubernetes"),
    "models-qwen": lambda: sc_models("qwen"),
    "models-smollm": lambda: sc_models("smollm"),
    "models-repo-smollm-instruct": lambda: sc_model_repo("smollm-instruct"),
    "robot-pusht": lambda: sc_robot("pusht"),
    "robot-aloha_sim_insertion": lambda: sc_robot("aloha_sim_insertion"),
    "robot-aloha_static_coffee": lambda: sc_robot("aloha_static_coffee"),
    "scale-1000k-files": lambda: sc_many_files(1_000_000),
    "scale-10gb-file": lambda: sc_big_file(10),
    "failure-sigkill": sc_sigkill,
    "failure-enospc": sc_enospc,
}

# Free space (GB, decimal) a scenario needs before it starts. The disk on the
# test VM is shared with other jobs, so check instead of assuming.
NEEDS_GB = {"scale-10gb-file": 25, "scale-1000k-files": 12, "models-repo-smollm-instruct": 14, "models-qwen": 8,
            "robot-aloha_static_coffee": 6}

DATASETS_FOR = {
    "code": list(GIT_REPOS), "models": list(HF_MODELS), "robot": list(HF_DATASETS),
}


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def fmt_bytes(n):
    if n is None:
        return "–"
    for u in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or u == "TB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024


def headline(rec):
    m = rec.get("metrics", {})
    g = lambda *ks: _dig(m, ks)
    s = rec["scenario"]
    parts = []
    if s.startswith("code-"):
        parts.append(f"{g('files_a')} files / {fmt_bytes(g('bytes_a'))}")
        parts.append(f"init {g('init_snapshot', 'secs')} s ({g('init_snapshot', 'MBps')} MB/s, {g('init_snapshot', 'rss_mb')} MB RSS)")
        parts.append(f"noop re-snap {g('resnapshot_nochange', 'secs')} s")
        parts.append(f"tag→tag snap {g('snapshot_b', 'secs')} s, rehashed {g('snapshot_b', 'files_hashed')}")
        parts.append(f"disk A {fmt_bytes(g('ledger_disk_after_a'))} (×{g('ratio_raw_over_disk_a')}), +B {fmt_bytes(g('incremental_disk_b'))}")
        parts.append(f"restore {g('restore_to_A', 'secs')} s, verify {g('verify', 'secs')} s")
    elif s.startswith("models-repo-"):
        parts.append(f"{fmt_bytes(g('raw_bytes'))} raw, {fmt_bytes(g('unique_file_bytes'))} unique → disk {fmt_bytes(g('init_snapshot', 'disk'))} (×{g('init_snapshot', 'ratio')}) at {g('init_snapshot', 'MBps')} MB/s")
        parts.append(f"verify {g('verify_MBps')} MB/s")
    elif s == "failure-sigkill":
        parts.append(f"kill-init runs: {len(g('kill_init') or [])}, kill-restore runs: {len(g('kill_restore') or [])}")
    elif s == "failure-enospc":
        so = g('snapshot_enospc') or {}
        parts.append(f"snapshot on full disk: exit {so.get('rc')} ({'reported as unreadable file' if 'could not be read' in so.get('out', '') else 'error'}); "
                     f"{fmt_bytes(g('ledger_bytes_leaked_by_failed_snapshot'))} of partial chunks left in .ledger (reused later)")
    elif s.startswith("models-"):
        parts.append(f"base {fmt_bytes(g('base_bytes'))} → disk ×{g('snapshot_base', 'ratio')} at {g('snapshot_base', 'MBps')} MB/s")
        parts.append(f"finetune side-by-side ×{g('snapshot_finetune', 'ratio_finetune')}, in-place ×{g('inplace_snapshot', 'ratio_finetune')}")
        parts.append(f"cat {g('cat_large_files', 'MBps')} MB/s, verify {g('verify_MBps')} MB/s")
    elif s.startswith("robot-"):
        parts.append(f"{g('phase1', 'files')} files / {fmt_bytes(g('phase1', 'bytes'))} at {g('snapshot_phase1', 'MBps')} MB/s (×{g('snapshot_phase1', 'ratio')})")
        parts.append(f"append {fmt_bytes(g('snapshot_phase2', 'new_bytes'))}: {g('snapshot_phase2', 'secs')} s, rehashed {g('snapshot_phase2', 'files_hashed')}, +disk {fmt_bytes(g('snapshot_phase2', 'disk_increment'))}")
        parts.append(f"verify {g('verify_MBps')} MB/s")
    elif s.startswith("agent-"):
        parts.append(f"run {g('run', 'secs')} s, {g('checkpoints')} commits in session")
    elif s.startswith("scale-") and "files" in s:
        parts.append(f"init {g('init_snapshot', 'secs')} s ({g('init_snapshot', 'files_per_sec')} files/s, {g('init_snapshot', 'rss_mb')} MB RSS)")
        parts.append(f"noop {g('resnapshot_nochange', 'secs')} s, 100 changed {g('resnapshot_100_changed', 'secs')} s, verify {g('verify', 'secs')} s")
        parts.append(f"disk {fmt_bytes(g('init_snapshot', 'disk'))} vs raw alloc {fmt_bytes(g('raw_allocated'))}")
    elif s.startswith("scale-"):
        parts.append(f"init {g('init_snapshot', 'secs')} s ({g('init_snapshot', 'MBps')} MB/s, {g('init_snapshot', 'rss_mb')} MB RSS, ×{g('init_snapshot', 'ratio')})")
        parts.append(f"edit snap {g('snapshot_edit', 'secs')} s, +{fmt_bytes(g('snapshot_edit', 'disk_increment'))}; cat {g('cat_original', 'MBps')} MB/s; verify {g('verify', 'secs')} s")
    return "; ".join(parts)


def _dig(m, ks):
    for k in ks:
        if not isinstance(m, dict) or k not in m:
            return None
        m = m[k]
    return m


def report():
    rows = []
    for fn in sorted(os.listdir(RESULTS)) if os.path.isdir(RESULTS) else []:
        if fn.endswith(".jsonl"):
            lines = [json.loads(l) for l in open(os.path.join(RESULTS, fn)) if l.strip()]
            if lines:
                rows.append(lines[-1])
    out = ["# Ledger real-data test results", "",
           "Generated by `python3 testing/run.py report` from the last run of each scenario in `testing/results/*.jsonl`.",
           "See `TEST_PLAN.md` for what each scenario does. Sizes in binary units (1 MB = 2^20 B); throughput in decimal MB/s.", ""]
    if rows:
        e = rows[-1]["env"]
        out += [f"Environment: {e['cpus']} CPUs ({e['cpu_model']}), {e['mem_mb']} MB RAM, kernel {e['kernel']}, data on {e['data_fs']}.", ""]
    out += ["| Scenario | Result | Checks | Engine | Date | Headline numbers |", "|---|---|---|---|---|---|"]
    for rec in rows:
        n = len(rec["checks"])
        p = sum(c["pass"] for c in rec["checks"])
        res = "PASS" if rec["pass"] else ("ERROR" if rec.get("error") else "FAIL")
        out.append(f"| `{rec['scenario']}` | **{res}** | {p}/{n} | {rec['env']['ledger_commit']} | {rec['env']['date'][:10]} | {headline(rec)} |")
    out += [""]
    for rec in rows:
        bad = [c for c in rec["checks"] if not c["pass"]]
        if bad or rec.get("error") or rec.get("notes"):
            out.append(f"### `{rec['scenario']}`")
            for c in bad:
                out.append(f"- FAIL: {c['name']} — `{json.dumps(c['detail'])[:400]}`")
            if rec.get("error"):
                out.append(f"- ERROR: `{rec['error'][:400]}`")
            for nt in rec.get("notes", []):
                out.append(f"- note: {nt}")
            out.append("")
    # Hand-curated analysis of the numbers (bugs, anomalies, explanations).
    findings = os.path.join(HERE, "findings.json")
    if os.path.exists(findings):
        fj = json.load(open(findings))
        out += ["## Findings", "", fj.get("preamble", ""), ""]
        for sec in fj["sections"]:
            out += [f"### {sec['title']}", ""]
            for item in sec["items"]:
                out += [f"- **{item['id']}. {item['title']}** " + item["body"].replace("\n", "\n  "), ""]
    with open(os.path.join(HERE, "RESULTS.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env")
    f = sub.add_parser("fetch")
    f.add_argument("names", nargs="*", help="datasets or groups (code, models, robot); default all")
    sub.add_parser("list")
    rp = sub.add_parser("run")
    rp.add_argument("scenarios", nargs="+", help="scenario names, prefixes (e.g. code-), or 'all'")
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "env":
        print(json.dumps(env_record(), indent=2))
    elif a.cmd == "fetch":
        names = a.names or [n for g in DATASETS_FOR.values() for n in g]
        for n in names:
            for d in DATASETS_FOR.get(n, [n]):
                fetch(d)
    elif a.cmd == "list":
        for s in SCENARIOS:
            p = os.path.join(RESULTS, s + ".jsonl")
            last = json.loads(open(p).read().splitlines()[-1]) if os.path.exists(p) else None
            print(f"{s:32} {'never run' if not last else ('PASS' if last['pass'] else 'FAIL') + ' ' + last['env']['date']}")
    elif a.cmd == "run":
        if not os.path.exists(LEDGER):
            raise SystemExit(f"{LEDGER} not found; run `cargo build --release` first")
        todo = []
        for s in a.scenarios:
            todo += [k for k in SCENARIOS if s == "all" or k == s or (s.endswith("-") and k.startswith(s))]
        if not todo:
            raise SystemExit(f"no scenario matches {a.scenarios}; see `run.py list`")
        for s in todo:
            free = shutil.disk_usage(DATA).free / 1e9
            need = NEEDS_GB.get(s, 6)
            if free < need:
                print(f"skipping {s}: only {free:.1f} GB free under {DATA}, needs {need} GB", flush=True)
                continue
            SCENARIOS[s]()
            if not os.environ.get("LEDGER_KEEP_WORK"):
                # Scenario folders are large; keep them only when asked (for debugging).
                wd = os.path.join(DATA, "work")
                for d in os.listdir(wd) if os.path.isdir(wd) else []:
                    if d.startswith(s):
                        p = os.path.join(wd, d)
                        rmtree(p) if os.path.isdir(p) else os.unlink(safe_under_data(p))
            report()
    elif a.cmd == "report":
        report()


if __name__ == "__main__":
    main()
