"""End-to-end `--demo` check: preprocessing -> loop tokens -> training of the nine networks, with the sizes of `config.DEMO`.

    python verification/verify_demo.py --data <5min folder> --device cuda:N [--members sbp-map-cnn-distill ...]

Runs the command-line entry points (same functions as the full mode; `--demo` only changes sizes) and prints PASS / FAIL with timings.
Also checks that the demo adds no separate code path: the signatures of the training functions keep their full-size defaults.
GPU rules: never GPU 0, one job at a time, free memory >= need + 3 GiB (check `nvidia-smi` first).
"""
import argparse
import inspect
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import preprocessing as pre  # noqa: E402
import train  # noqa: E402


def run(command):
    t0 = time.time()
    done = subprocess.run([sys.executable, *command], cwd=ROOT, capture_output=True, text=True)
    return done.returncode == 0, time.time() - t0, (done.stdout + done.stderr)[-1500:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--members", nargs="*", default=list(config.RECIPES))
    a = p.parse_args()
    ok_all, total = True, 0.0
    demo_dir = ROOT / "outputs" / "demo"

    # the normal mode keeps its full-size defaults (the demo only passes other arguments)
    defaults_ok = (inspect.signature(pre.compute_range_grids).parameters["chunk"].default == 25
                   and inspect.signature(pre.build_training_features).parameters["max_seconds"].default is None
                   and inspect.signature(train.train_network).parameters["num_members"].default == config.NUM_MEMBERS
                   and inspect.signature(train.train_network).parameters["recipe_changes"].default is None
                   and config.RECIPES["dbp-multistream-cnn"].steps == 600 and config.RECIPES["sbp-beat-transformer-10s"].steps == 1000)
    print(f"[{'PASS' if defaults_ok else 'FAIL'}] full-size defaults unchanged (chunk 25, whole step, {config.NUM_MEMBERS} members, recipe steps)")
    ok_all &= defaults_ok

    steps = [("preprocessing.py --demo", ["preprocessing.py", "--data", a.data, "--out", str(demo_dir / "features"), "--demo", "--overwrite"]),
             ("loop_features.py --demo", ["loop_features.py", "--data", a.data, "--features", str(demo_dir / "features"), "--demo"])]
    steps += [(f"train.py --model {m} --demo", ["train.py", "--model", m, "--demo", "--device", a.device, "--data", a.data]) for m in a.members]
    for name, command in steps:
        if name.startswith("loop_features"):
            for f in demo_dir.joinpath("features").glob("loops_*.npz"):
                f.unlink()                                                 # our own demo outputs only
        ok, seconds, tail = run(command)
        total += seconds
        ok_all &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {seconds:.0f} s", flush=True)
        if not ok:
            print(tail)
    for m in a.members:
        path = demo_dir / "models" / f"{config.RECIPES[m].internal_name}.pt"
        exists = path.exists()
        ok_all &= exists
        if exists:
            import torch
            state = torch.load(path, map_location="cpu", weights_only=False)["state"]
            finite = all(bool(torch.isfinite(v.float()).all()) for v in state.values())
            ok_all &= finite
            print(f"[{'PASS' if finite else 'FAIL'}] {path.name}: {len(state)} tensors, all finite")
        else:
            print(f"[FAIL] missing {path}")
    print(f"total demo time {total:.0f} s")
    print("PASS" if ok_all else "FAIL")


if __name__ == "__main__":
    main()
