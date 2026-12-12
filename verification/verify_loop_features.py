"""Verify loop_features.py (single-loop beat tokens) against the legacy cbL / cb caches of the original research folder.

    python verification/verify_loop_features.py --features data/features --sessions Bao Phat

For each session: `loops_<session>.npz` (loop10/W) vs the first 146 rows (reading 0, 2-s step) of `chanb/cache/sessL10/<session>.npz["W_L12"]` reshaped to
(N, K, 4 loops, 33, 2, 64) as `lopo_cb.py` does; and the loop-mean block of the new tokens vs `cb10_W_T3.npy` (legacy `T3` variant used as training input).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
CB = Path("/home/buiducnhan/Project/mmWave/runs_5min/chanb/cache")
ap = argparse.ArgumentParser()
ap.add_argument("--features", required=True)
ap.add_argument("--sessions", nargs="+", required=True)
a = ap.parse_args()
common = np.load(CB / "cb10_common.npz", allow_pickle=True)
meta_sessions = np.array([m["session"] for m in common["meta"]])
T3 = np.load(CB / "cb10_W_T3.npy", mmap_mode="r")
ok_all = True
for part in a.sessions:
    name = next(p.stem for p in Path(a.features).glob("2026*.npz") if part in p.stem and ".tmp" not in p.name)
    new = np.load(Path(a.features) / f"loops_{name}.npz")["loop10/W"]                       # (146, K, 4, 33, 2, 64)
    old = np.load(CB / "sessL10" / f"{name}.npz")["W_L12"][:146]                            # (146, K, 132, 2, 64)
    K = old.shape[1]
    old = old.reshape(146, K, 3, 4, 11, 2, 64).transpose(0, 1, 3, 2, 4, 5, 6).reshape(146, K, 4, 33, 2, 64)
    d = np.abs(new.astype(np.float32) - old.astype(np.float32))
    rows = np.nonzero(meta_sessions == name)[0][:146]
    feat = np.load(Path(a.features) / f"{name}.npz")
    import feature_extraction as fe
    block = fe.beat_block_input({k: feat[f"tok10/0/{k}"] for k in ("W", "m", "tk", "rr", "T", "ci")})[0]["W"]
    d3 = np.abs(block - np.asarray(T3[rows]).astype(np.float32))
    ok = d.max() < 2e-2 and d3.max() < 2e-2
    ok_all &= ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: loop tokens max abs diff {d.max():.3e} (float16 values; fraction differing {float((d > 0).mean()):.3e}, "
          f"fraction > 1e-2: {float((d > 1e-2).mean()):.3e}); loop-mean block vs cb10_W_T3 max abs diff {d3.max():.3e}")
print("PASS" if ok_all else "FAIL")
