"""Convert the LEGACY 10-s beat-token cache (`runs_5min/rselb/cache/tokrb3_10_P.npz` of the original research folder) into the feature-file
format of `preprocessing.py` (keys `tok10/<go>/...`, readings 0, +-1), so that the training loop can be tested on exactly the legacy tokens.

    python verification/make_legacy_feature_files.py --out <dir> [--cache <npz>]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--cache", default="/home/buiducnhan/Project/mmWave/runs_5min/rselb/cache/tokrb3_10_P.npz")
a = p.parse_args()
A = np.load(a.cache, allow_pickle=True)
meta = pd.DataFrame(A["meta"].tolist())
arrays = {k: A[k] for k in ("W", "m", "tk", "rr", "T", "ci")}
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for session, group in meta.groupby("session", sort=False):
    files = {}
    for go in (0, -1, 1):
        rows = np.nonzero(((meta.session == session) & (meta.go == go)).to_numpy())[0]
        for k, v in arrays.items():
            files[f"tok10/{go}/{k}"] = v[rows]
        files[f"tok10/{go}/start"] = meta.start.to_numpy()[rows]
    np.savez(out / f"{session}.npz", **files)
    print(session, len(group))
