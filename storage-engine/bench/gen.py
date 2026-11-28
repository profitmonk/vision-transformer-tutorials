#!/usr/bin/env python3
"""Generate benchmark datasets for the ledger engine.

usage:
  gen.py small  <dir> [n_files]     many small text-like files in nested folders
  gen.py large  <dir> [scale_mb]    video-like, log and bf16 checkpoint files
  gen.py touch  <dir> [n]           modify n existing small files
  gen.py finetune <dir>             write a slightly perturbed copy of the checkpoint

All data is synthetic and deterministic (seeded). Compression ratios on real
data will differ; see bench/README.md.
"""
import os
import random
import sys

import numpy as np

WORDS = ("the of and to in is for on with as by at from that this data model file "
         "agent receipt plan note sync cloud chunk tree commit robot video frame").split()


def small(root, n):
    rng = random.Random(1)
    for i in range(n):
        d = os.path.join(root, f"d{i // 1000:03d}", f"s{(i // 100) % 10}")
        os.makedirs(d, exist_ok=True)
        words = rng.randint(50, 800)
        text = " ".join(rng.choice(WORDS) for _ in range(words)) + "\n"
        with open(os.path.join(d, f"f{i:06d}.txt"), "w") as f:
            f.write(text)


def large(root, scale_mb):
    os.makedirs(root, exist_ok=True)
    mb = 1024 * 1024
    rng = np.random.default_rng(7)
    # Incompressible, like already-encoded video.
    with open(os.path.join(root, "episode_0001.mp4"), "wb") as f:
        for _ in range(scale_mb):
            f.write(rng.integers(0, 256, mb, dtype=np.uint8).tobytes())
    # Compressible structured logs.
    with open(os.path.join(root, "teleop.log"), "w") as f:
        t = 0
        target = scale_mb // 2 * mb
        written = 0
        while written < target:
            t += 1
            line = (f"{t:012d} joint_pos=[{rng.normal():.4f},{rng.normal():.4f},{rng.normal():.4f}] "
                    f"gripper={rng.integers(0, 2)} status=ok\n")
            f.write(line)
            written += len(line)
    # bf16 checkpoint: normal(0, 0.02) weights, stored as the top 16 bits of fp32.
    n = scale_mb // 2 * mb // 2
    w = (rng.normal(0, 0.02, n).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    w.tofile(os.path.join(root, "model.safetensors"))


def finetune(root):
    src = os.path.join(root, "model.safetensors")
    w = np.fromfile(src, dtype=np.uint16)
    f32 = (w.astype(np.uint32) << 16).view(np.float32)
    rng = np.random.default_rng(9)
    f32 = f32 + rng.normal(0, 0.0005, f32.shape).astype(np.float32)
    out = (f32.view(np.uint32) >> 16).astype(np.uint16)
    out.tofile(os.path.join(root, "model-finetuned.safetensors"))


def touch(root, n):
    rng = random.Random(2)
    files = []
    for dp, _, fns in os.walk(root):
        if ".ledger" in dp:
            continue
        files += [os.path.join(dp, f) for f in fns if f.endswith(".txt")]
    files.sort()
    for p in rng.sample(files, n):
        with open(p, "a") as f:
            f.write("edited\n")


if __name__ == "__main__":
    cmd, d = sys.argv[1], sys.argv[2]
    arg = int(sys.argv[3]) if len(sys.argv) > 3 else None
    {"small": lambda: small(d, arg or 100_000),
     "large": lambda: large(d, arg or 512),
     "touch": lambda: touch(d, arg or 10),
     "finetune": lambda: finetune(d)}[cmd]()
