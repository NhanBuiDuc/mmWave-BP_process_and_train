"""Verify mmwave_bp/feature_extraction.py against the legacy deployed front end (v8.2).

Run (CPU, nice 10; the NAS can be slow, run in the background):
    PYTHONPATH=<delivery>/mmwave_bp_delivery/legacy nice -n 10 python verification/verify_feature_extraction.py [case ...]
    cases: bao_L20 bao_L10 phat_L10 (fixtures in verification/fixtures/<case>/), default bao_L20.
    --no-inputs   skip the network input cubes (they need the checkpoints of the 5 map members: slow to load from the NAS)

What is compared (max abs difference per key; PASS needs <= tolerance):
  A. features: `extract_features(raw, filled, invalid, L)` vs
       A1. the legacy computation on the SAME readings (legacy `FastFrontEnd.windows` + `final_v8.window_tokens`, run here exactly as
           `final_v81.FastFrontEnd.features` does after the readings),
       A2. the fixture feature dict produced by agent FIX with the legacy deployed code (if the fixture exists).
     tolerances: m40 <= 5e-7, sbp_c40 <= 3e-5 (handover 03 / 02 section 5; same-machine CPU results are expected to be 0), others 0.
  B. input cubes: map members (`sbp_map_input`, `dbp_multistream_input`, `dbp_selector_input` with constants from the checkpoint) vs legacy
     `MapModel.inputs`; beat block (`beat_block_input`, `beat_input_with_candidates`, `chest_candidates`) vs legacy `final_v8.beat_block`,
     `ccand_n12.beat_candidates` and the chest-candidate loop of `Predictor.predict_features` / `Predictor82.beat_tta`. Tolerance 0.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(HERE / "fixtures"))
import feature_extraction as FE                                                  # noqa: E402
from fivemin import final_v8 as V8, final_v81 as V81, beatsel_rb as LB, ccand_n12 as CC        # noqa: E402

TOLERANCE = {"m40": 5e-7, "sbp_c40": 3e-5}
results = []


def flatten(d, prefix=""):
    """nested dict {group: {go: {key: array}}} -> {'group/go/key': array} (the layout of the fixture features.npz)."""
    out = {}
    for k, v in d.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, name + "/"))
        else:
            out[name] = np.asarray(v)
    return out


def max_abs_diff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    a, b = a.astype(np.float64), b.astype(np.float64)
    both_nan = np.isnan(a) & np.isnan(b)
    if np.any(np.isnan(a) != np.isnan(b)):
        return float("inf")
    d = np.abs(np.where(both_nan, 0.0, a) - np.where(both_nan, 0.0, b))
    return float(d.max())


def tolerance_of(name):
    return TOLERANCE.get(name.split("/")[-1], 0.0)


def compare_dicts(title, mine, ref, ignore=()):
    """Compare two flat dicts key by key; print one summary line per feature name (max over readings / windows)."""
    ref = {k: v for k, v in ref.items() if not k.startswith(("seconds/", "grids/"))}      # timings; range grids belong to preprocessing
    keys_m, keys_r = set(mine), set(ref)
    missing, extra = sorted(keys_r - keys_m), sorted(keys_m - keys_r)
    worst = {}
    for k in sorted(keys_m & keys_r):
        if any(k.endswith(s) for s in ignore):
            continue
        group, key = k.split("/")[0], k.split("/")[-1]
        d = max_abs_diff(mine[k], ref[k])
        worst[(group, key)] = max(worst.get((group, key), 0.0), d)
    ok_all = True
    for (group, key), d in sorted(worst.items()):
        ok = d <= tolerance_of(key)
        ok_all &= ok
        print(f"  {'PASS' if ok else 'FAIL'}  {title} {group}/{key}: max abs diff {d:.3g} (tolerance {tolerance_of(key):g})")
    if missing:
        print(f"  FAIL  {title}: keys only in the reference: {missing[:6]}{' ...' if len(missing) > 6 else ''}")
    if extra:
        print(f"  NOTE  {title}: keys only in the new code (not compared): {extra[:6]}{' ...' if len(extra) > 6 else ''}")
    ok_all &= not missing
    results.append(ok_all)
    return ok_all


# ---------------------------------------------------------------------------------------------------------------------
# legacy computation on given readings (the part of final_v81.FastFrontEnd.features after the readings)
# ---------------------------------------------------------------------------------------------------------------------
def legacy_features(raw, filled, invalid, L):
    """The legacy deployed feature step on the given readings (CPU)."""
    fe = V81.FastFrontEnd("cpu")
    needs = dict(dbp=V8.GS9, grp=("rx", V8.GS9), sbp=V8.G5 if L == 10 else V8.G3, tok10=V8.GS9)
    if L >= 20:
        needs["tok20"] = V8.G5
    n_frames = int(L * 200)
    starts = list(range(0, n_frames - 2000 + 1, 2000))
    gos = sorted(set(needs["dbp"]) | set(needs["grp"][1]) | set(needs["sbp"]))
    pairs = [(go, a) for go in gos for a in starts]
    res = {}
    for i in range(0, len(pairs), 9):
        chunk = pairs[i:i + 9]
        Z = np.stack([filled[go][a:a + 2000].astype(np.complex128) for go, a in chunk])
        o = fe.windows(Z, ("rx",), np.array([go in set(needs["sbp"]) for go, _ in chunk]))
        for k, (go, a) in enumerate(chunk):
            res[(go, a)] = {k_: v[k] for k_, v in o.items()}
    out = dict(start=np.array(starts) / 200.0)
    out["dbp"] = {go: {k: np.stack([res[(go, a)][k] for a in starts]) for k in ("m40", "bsm", "xr", "xra", "hf")} for go in needs["dbp"]}
    out["grp"] = {go: {f"{k}_rx": np.stack([res[(go, a)][f"{k}_rx"] for a in starts]) for k in ("xr", "xra")} for go in needs["grp"][1]}
    out["sbp"] = {go: np.stack([res[(go, a)]["sbp_c40"] for a in starts]) for go in needs["sbp"]}
    old = LB.TOKTX
    LB.TOKTX = [0, 1, 2]
    try:
        for win, key in ((10, "tok10"), (20, "tok20")):
            if key not in needs:
                continue
            sw = list(range(0, n_frames - win * 200 + 1, 2000))
            out[key] = {}
            for go in needs[key]:
                ws = [V8.window_tokens(raw[go][a:a + win * 200], invalid[a:a + win * 200], win) for a in sw]
                d = {k: np.stack([np.asarray(w[k]) for w in ws]) for k in ws[0]}
                d["start"] = np.array(sw) / 200.0
                out[key][go] = d
    finally:
        LB.TOKTX = old
    return out


# ---------------------------------------------------------------------------------------------------------------------
# input cubes
# ---------------------------------------------------------------------------------------------------------------------
MAP_MEMBERS = ("XSxikdO_sbp", "PSxikdO_sbp", "PSxi_sbp", "BSXaDHn_dbp", "NXa2n_dbp", "BSXaHA_dbp")


def legacy_x2(opt, key, F, go):
    ks = [x.format(o=opt) for x in V8.STREAMS.get(key, ())]
    if not ks:
        return None
    return np.concatenate([(F["grp"][go] if "_" in x else F["dbp"][go])[x] for x in ks], 1).astype(np.float32)


def check_map_inputs(F_new, F_old, L, weights_dir):
    import torch                                                                  # noqa: F401  (legacy MapModel needs it)
    sg = V8.G5 if L == 10 else V8.G3
    for key in MAP_MEMBERS:
        path = weights_dir / f"{key}.pt"
        model = V8.MapModel(path, "cpu")
        consts = FE.MapInputConstants.from_checkpoint_loc(model.S["loc"])
        if key.endswith("_sbp"):
            X = np.concatenate([F_old["sbp"][go] for go in sg])
            z_old, idx_old, cf_old = model.inputs(X)
            z_new, idx_new, cf_new = FE.sbp_map_input(F_new, sg, consts)
        else:
            X = np.concatenate([F_old["dbp"][go]["m40"] for go in V8.GS9]).astype(np.float32)
            X2 = np.concatenate([legacy_x2("rx", key, F_old, go) for go in V8.GS9])
            z_old, idx_old, cf_old = model.inputs(X, X2)
            if key == "NXa2n_dbp":
                z_new, idx_new, cf_new = FE.dbp_selector_input(F_new, V8.GS9, consts)
            else:
                z_new, idx_new, cf_new = FE.dbp_multistream_input(F_new, V8.GS9, consts, key)
        for name, a, b in (("cube", z_new, z_old), ("selected_bins", idx_new, idx_old), ("chest_frac", cf_new, cf_old)):
            d = max_abs_diff(a, b)
            ok = d == 0
            results.append(ok)
            print(f"  {'PASS' if ok else 'FAIL'}  input {key}/{name} {np.shape(a)}: max abs diff {d:.3g}")


def check_beat_inputs(F_new, F_old, L):
    for win_key, readings in (("tok10", V8.GS9),) + ((("tok20", V8.G5),) if "tok20" in F_old else ()):
        for go in readings:
            a, sa = FE.beat_block_input(F_new[win_key][go])
            b, sb = V8.beat_block(F_old[win_key][go])
            d = max(max_abs_diff(a[k], b[k]) for k in b) + max_abs_diff(sa, sb)
            results.append(d == 0)
            if go == readings[0] or d != 0:
                print(f"  {'PASS' if d == 0 else 'FAIL'}  input beat block {win_key} go {go:+d}: max abs diff {d:.3g}")
    # chest candidates and the TTA block stack (legacy final_v8.Predictor.predict_features / final_v82.Predictor82.beat_tta)
    Tk_old, Tk_new = F_old["tok10"], F_new["tok10"]
    old = CC.beat_candidates(Tk_old[0]["bpl"])
    new = FE.chest_candidates(Tk_new[0]["bpl"])
    d = max(max_abs_diff(x, y) for x, y in zip(new, old))
    results.append(d == 0)
    print(f"  {'PASS' if d == 0 else 'FAIL'}  chest candidates (index, frac, w_breathing, w_cardiac): max abs diff {d:.3g}")
    cci, ccf, cwr, _ = old
    worst = 0.0
    for go in V8.GS9:
        D0, _ = V8.beat_block(Tk_old[go])
        parts = [D0]
        for j in range(cci.shape[1]):
            has = cci[:, j] >= 0
            cj = np.where(has, np.clip(np.round(ccf[:, j] - V8.DEL[go]) - LB.S0, 0, LB.NS_BIN - 1), Tk_old[go]["ci"]).astype(int)
            parts.append(V8.beat_block(Tk_old[go], cj)[0])
        D_old = {k: np.concatenate([p[k] for p in parts]) for k in D0}
        D_new = FE.beat_input_with_candidates(Tk_new[go], new[0], new[1], go)
        worst = max(worst, max(max_abs_diff(D_new[k], D_old[k]) for k in D_old))
    results.append(worst == 0)
    print(f"  {'PASS' if worst == 0 else 'FAIL'}  beat input with chest candidates (all 9 readings): max abs diff {worst:.3g}")


# ---------------------------------------------------------------------------------------------------------------------
def load_fixture(case):
    """readings, invalid and (if already written) the legacy feature dict of a fixture case, loaded file by file."""
    d = HERE / "fixtures" / case
    r = np.load(d / "readings.npz")
    raw = {go: r[f"raw/{go}"] for go in V8.GS9}
    filled = {go: r[f"filled/{go}"] for go in V8.GS9}
    invalid = np.load(d / "adc.npz")["invalid"]                       # lazy: only this array is read from the 190-MB file
    features = None
    if (d / "features.npz").exists():
        z = np.load(d / "features.npz")
        features = {k: z[k] for k in z.files}
    return raw, filled, invalid, features


def run_case(case, with_inputs, weights_dir):
    print(f"=== case {case}")
    L = int(case.split("_L")[1])
    raw, filled, invalid, fixture_features = load_fixture(case)
    F_new = FE.extract_features(raw, filled, invalid, L)
    F_old = legacy_features(raw, filled, invalid, L)
    print(" A1. new vs legacy computation on the same readings")
    compare_dicts("A1", flatten(F_new), flatten(F_old))
    if fixture_features is not None:
        print(" A2. new vs fixture feature dict")
        compare_dicts("A2", flatten(F_new), fixture_features)
    else:
        print(" A2. fixture feature dict not available yet: skipped")
    if with_inputs:
        print(" B. network input cubes")
        check_map_inputs(F_new, F_old, L, weights_dir)
        check_beat_inputs(F_new, F_old, L)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cases = args or ["bao_L20"]
    weights_dir = PKG / "weights"
    for case in cases:
        run_case(case, "--no-inputs" not in sys.argv, weights_dir)
    print("PASS" if all(results) else "FAIL", f"({sum(results)}/{len(results)} groups passed)")


if __name__ == "__main__":
    main()
