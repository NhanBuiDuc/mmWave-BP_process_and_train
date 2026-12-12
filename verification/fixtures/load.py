"""Loader for the verification fixtures (numpy only; no torch / legacy needed).

    from load import load_case, load_training_stats, CASES
    c = load_case("bao_L20")
    c["adc"], c["invalid"]                    int16 (4000, 24576), bool (4000,)
    c["grid512"], c["grid1024"], c["grid2048"] complex64 (n, 12, 42 | 42 | 84)
    c["raw_readings"][go], c["filled_readings"][go]   complex64 (n, 12, 18), go in (0,-1,1,3,-3,4,-4,5,-5)
    c["features"]    flat dict 'dbp/0/m40' -> ndarray (keys documented in README.md)
    c["features_meta"], c["model_calls"], c["result"]   json dicts
    c["inputs"]      flat dict '<member>/<tensor>' (map members) or '<member>/<ctx>/<call>/<tensor>' (beat members)
    c["outputs"]     flat dict (raw outputs, members/..., final/sbp, final/dbp, raw/..., ...)
Heavy arrays are loaded lazily when `lazy=True` (np.load handles; each value is read on access).
"""
from pathlib import Path

import json
import numpy as np

HERE = Path(__file__).resolve().parent
CASES = ("bao_L20", "bao_L10", "phat_L10")
READINGS = (0, -1, 1, 3, -3, 4, -4, 5, -5)


def _npz(path, lazy=False):
    z = np.load(path, allow_pickle=False)
    return z if lazy else {k: z[k] for k in z.files}


def _json(path):
    with open(path) as f:
        return json.load(f)


def load_case(name, lazy=False, adc=True):
    """Load every fixture of one case into plain dicts (see module docstring). adc=False skips the large raw ADC (about 100-200 MB)."""
    d = HERE / name
    out = {}
    if adc:
        z = _npz(d / "adc.npz")
        out["adc"], out["invalid"] = z["adc"], z["invalid"]
    else:
        z = _npz(d / "adc.npz", lazy=True)
        out["invalid"] = z["invalid"]
    g = _npz(d / "grids.npz")
    out["grid512"], out["grid1024"], out["grid2048"] = g["grid512"], g["grid1024"], g["grid2048"]
    r = _npz(d / "readings.npz")
    out["raw_readings"] = {go: r[f"raw/{go}"] for go in READINGS}
    out["filled_readings"] = {go: r[f"filled/{go}"] for go in READINGS}
    out["features"] = _npz(d / "features.npz", lazy)
    out["features_meta"] = _json(d / "features_meta.json")
    out["inputs"] = _npz(d / "model_inputs.npz", lazy)
    out["outputs"] = _npz(d / "model_outputs.npz", lazy)
    out["model_calls"] = _json(d / "model_calls.json")
    out["result"] = _json(d / "result.json")
    return out


def load_training_stats():
    """-> (arrays, meta): arrays['<member>/cen' | '<member>/ym' | '<member>/ys' | '<member>/loc/<name>' | 'G1_ridge/<name>' | 'predictor/cen_sbp'], meta = json."""
    return _npz(HERE / "training_stats.npz"), _json(HERE / "training_stats.json")


if __name__ == "__main__":
    for n in CASES:
        c = load_case(n, adc=False)
        print(n, "SBP %.3f DBP %.3f" % (c["result"]["sbp"], c["result"]["dbp"]), "features", len(c["features"]), "inputs", len(c["inputs"]), "outputs", len(c["outputs"]))
