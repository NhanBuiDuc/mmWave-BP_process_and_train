"""Fixture generator (agent FIX). Runs the legacy deployed v8.2 on CPU and records every intermediate by wrapping legacy methods (read-only)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(4)
from fivemin import final_v8 as V8, final_v81 as V81, final_v82 as V82, signal as S, ccand_n12 as CC

DELIV = Path("/home/buiducnhan/Project/mmWave/delivery/mmwave_bp_delivery")
OUT = Path("/home/buiducnhan/Project/mmWave/delivery/mmwave_bp/verification/fixtures")
CASES = [("bao_L20", "20261105_Bao_lan1", 0.0, 20), ("bao_L10", "20261105_Bao_lan1", 0.0, 10), ("phat_L10", "20261105_Phat_lan1", 0.0, 10)]
EXPECT = {"bao_L10": (108.014, 74.082), "bao_L20": (107.872, 73.389), "phat_L10": (126.410, 81.841)}


def flat(x, prefix, out, meta):
    """Flatten nested dict/list/array into out['a/b/c'] = ndarray; non-numeric leaves go to meta (json)."""
    if isinstance(x, dict):
        for k, v in x.items():
            flat(v, f"{prefix}/{k}" if prefix else str(k), out, meta)
        return
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    try:
        a = np.asarray(x)
        if a.dtype == object:
            raise TypeError
        if a.dtype.kind in "US":
            raise TypeError
        out[prefix] = a
    except Exception:
        meta[prefix] = repr(x)


def tojson(x):
    if isinstance(x, dict):
        return {str(k): tojson(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tojson(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


t0 = time.time()
choices = json.load(open(DELIV / "configs/choices_v82.json"))
P = V82.Predictor82(model_dir=str(DELIV / "weights"), dev="cpu", choices=choices, cpu_threads=4, tok_threads=2)
print(f"predictor loaded {time.time()-t0:.1f}s dev={P.dev}", flush=True)

# ---------- training statistics
stats, smeta = {}, {}
for key, M in P.m.items():
    Sd = M.S
    smeta[key] = dict(module=Sd["module"], kind=Sd["kind"], col=int(Sd["col"]), seeds=list(map(int, Sd["seeds"])), people=sorted(Sd["people"]), cen=float(Sd["cen"]))
    stats[f"{key}/cen"] = np.asarray(Sd["cen"], np.float64)
    stats[f"{key}/ym"] = np.asarray(M.L["ym"]); stats[f"{key}/ys"] = np.asarray(M.L["ys"])
    for k, v in M.L.items():          # other small numeric constants of the trainer (input standardisation etc.)
        if k in ("ym", "ys"):
            continue
        n0 = len(stats)
        try:
            a = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
            if a.dtype.kind in "fiub" and a.size <= 200000:
                stats[f"{key}/loc/{k}"] = a
        except Exception:
            pass
for k, v in P.R.items():
    a = np.asarray(v)
    if a.dtype.kind in "fiub":
        stats[f"G1_ridge/{k}"] = a
    else:
        smeta[f"G1_ridge/{k}"] = a.tolist()
stats["predictor/cen_sbp"] = np.asarray(P.cen["sbp"], np.float64); stats["predictor/cen_dbp"] = np.asarray(P.cen["dbp"], np.float64)
smeta["predictor_cen"] = P.cen
smeta["a3_weights"] = {k: v["w"] for k, v in choices.items() if k.startswith("a3_")}
smeta["grouping"] = choices["grouping"]
smeta["PRODUCTS"] = tojson({L: {t: [v[0], v[1], list(v[2]), v[3]] for t, v in d.items()} for L, d in V8.PRODUCTS.items()})
smeta["A3_MEMBERS"] = {L: list(v) for L, v in V8.A3_MEMBERS.items()}
np.savez(OUT / "training_stats.npz", **stats)
json.dump(smeta, open(OUT / "training_stats.json", "w"), indent=1)
print("stats written", len(stats), flush=True)

# ---------- recorder
LOG = {}
CTX = ["plain"]


def install(P):
    for key, M in P.m.items():
        if isinstance(M, V8.MapModel):
            def mk(key, M):
                oi, oh, oe = M.inputs, M.head, M.embed
                def inputs(X, X2=None):
                    z, idx, cf = oi(X, X2)
                    LOG.setdefault(("map", key), []).append(dict(X=X, X2=X2, z=z, idx=idx, cf=cf))
                    return z, idx, cf
                def head(z, bs=256):
                    o = oh(z, bs); LOG[("map", key)][-1]["head_out"] = o; return o
                def embed(z, bs=256):
                    o = oe(z, bs); LOG[("map", key)][-1]["embed_out"] = o; return o
                M.inputs, M.head, M.embed = inputs, head, embed
            mk(key, M)
        else:
            def mkb(key, M):
                orw = M.raw
                def raw(D):
                    o = orw(D)
                    LOG.setdefault(("beat", key, CTX[0]), []).append(dict(D=D, out=o))
                    return o
                M.raw = raw
            mkb(key, M)
    obt = P.beat_tta
    def beat_tta(M, Tk, gos=V8.G5):
        CTX[0] = "tta"
        try:
            r = obt(M, Tk, gos)
        finally:
            CTX[0] = "plain"
        LOG.setdefault(("tta_ret",), []).append(r)
        return r
    P.beat_tta = beat_tta
    ob = CC.beat_candidates
    def bc(*a, **k):
        r = ob(*a, **k)
        LOG.setdefault(("cand",), []).append(dict(ctx=CTX[0], inp=np.asarray(a[0]), out=r))
        return r
    CC.beat_candidates = bc


install(P)
summary = {}
for name, session, T0, L in CASES:
    LOG.clear()
    d = OUT / name
    d.mkdir(exist_ok=True)
    t0 = time.time()
    adc, inv = V81.read_measurement(session, T0, L)
    print(f"[{name}] read {time.time()-t0:.1f}s adc {adc.shape} {adc.dtype} invalid {int(inv.sum())}", flush=True)
    np.savez(d / "adc.npz", adc=np.asarray(adc, np.int16), invalid=inv)
    # grids
    g512, g1024, g2048 = V81.grids_exact(adc, 4)
    np.savez(d / "grids.npz", grid512=g512, grid1024=g1024, grid2048=g2048)
    # readings
    gos = list(V8.GS9)
    R0 = V8.readings(g512, g1024, g2048, gos)
    RF = {go: S.fill_invalid(R0[go], inv) for go in gos}
    rd = {}
    for go in gos:
        rd[f"raw/{go}"] = R0[go]; rd[f"filled/{go}"] = RF[go]
    np.savez(d / "readings.npz", **rd)
    # features (same call as Predictor81.predict_segment, then predict_features)
    need = P.need(L)
    t1 = time.time()
    F = P.fe.features(adc, inv, L, need)
    print(f"[{name}] features {time.time()-t1:.1f}s", flush=True)
    assert np.array_equal(F["grids"]["rF512"], g512) and np.array_equal(F["grids"]["rQ"], g1024) and np.array_equal(F["grids"]["rE"], g2048)
    fo, fm = {}, {}
    for k, v in F.items():
        if k == "grids":
            continue
        flat(v, k, fo, fm)
    np.savez(d / "features.npz", **fo)
    json.dump(dict(non_array_leaves=fm, seconds=tojson(F["seconds"]), need=tojson({k: (list(v) if k != "grp" else [v[0], list(v[1])]) for k, v in need.items()})),
              open(d / "features_meta.json", "w"), indent=1)
    t1 = time.time()
    out = P.predict_features(F, L, diag=True)
    print(f"[{name}] models {time.time()-t1:.1f}s  SBP {out['sbp']:.3f} DBP {out['dbp']:.3f} (expected {EXPECT[name]}) v8.1 SBP {out['sbp_v81']:.3f}", flush=True)
    # inputs
    io_, im = {}, {}
    ncall = {}
    for k, calls in LOG.items():
        if k[0] == "map":
            assert len(calls) == 1, (k, len(calls))
            for kk, v in calls[0].items():
                if v is not None:
                    io_[f"{k[1]}/{kk}"] = np.asarray(v)
    beat_calls = []
    oo = {}
    sg = V8.G5 if L == 10 else V8.G3
    for k, calls in LOG.items():
        if k[0] != "beat":
            continue
        _, key, ctx = k
        gl = list(V8.GS9) if key == "RBNdm_dbp" else (list(sg) if ctx == "plain" else list(V8.G5))
        assert len(calls) == len(gl), (k, len(calls), len(gl))
        for i, c in enumerate(calls):
            for kk, v in c["D"].items():
                io_[f"{key}/{ctx}/{i}/{kk}"] = np.asarray(v)
            oo[f"{key}/{ctx}/{i}/raw_out"] = np.asarray(c["out"])
            beat_calls.append(dict(member=key, ctx=ctx, index=i, reading=gl[i], n_rows=int(len(c["D"]["W"]))))
    for i, c in enumerate(LOG[("cand",)]):
        io_[f"beat_candidates/{i}_{c['ctx']}/bpl_input"] = c["inp"]
        for nm, v in zip(("cci", "ccf", "cwr", "cwc"), c["out"]):
            io_[f"beat_candidates/{i}_{c['ctx']}/{nm}"] = np.asarray(v)
    for kk, v in {}.items():
        pass
    tt = LOG[("tta_ret",)][0]
    oo["tta/A"] = np.asarray(tt[0]); oo["tta/P_slots"] = np.asarray(tt[1])
    flat(tt[2], "tta/cand", oo, im)
    for k, calls in LOG.items():
        if k[0] == "map":
            c = calls[0]
            for kk in ("head_out", "embed_out"):
                if kk in c:
                    oo[f"{k[1]}/{kk}"] = np.asarray(c[kk])
    flat(out["raw"], "raw", oo, im)
    for mk_, mv in out["members"].items():
        oo[f"members/{mk_}"] = np.asarray(mv, np.float64)
    for kk in ("sbp", "dbp", "sbp_v81"):
        oo[f"final/{kk}"] = np.asarray(out[kk], np.float64)
    flat(out["cen"], "cen", oo, im)
    flat(out["selection"], "selection", oo, im)
    flat(out["candidates"], "candidates", oo, im)
    flat(out["candidates_sbp_beat"], "candidates_sbp_beat", oo, im)
    oo["windows"] = np.asarray(out["windows"])
    np.savez(d / "model_inputs.npz", **io_)
    np.savez(d / "model_outputs.npz", **oo)
    json.dump(dict(beat_calls=beat_calls, non_array_leaves=im, input_keys={k: [list(v.shape), str(v.dtype)] for k, v in io_.items()}), open(d / "model_calls.json", "w"), indent=1)
    res = dict(session=session, start_s=T0, L_s=L, sbp=out["sbp"], dbp=out["dbp"], sbp_v81=out["sbp_v81"], members=out["members"], cen=out["cen"],
               expected=dict(sbp=EXPECT[name][0], dbp=EXPECT[name][1]), seconds=tojson(out["seconds"]))
    json.dump(res, open(d / "result.json", "w"), indent=1)
    summary[name] = res
    del F, out, adc, g512, g1024, g2048, R0, RF, rd, fo, io_, oo
    print(f"[{name}] done {time.time()-t0:.1f}s", flush=True)
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
print("ALL DONE", flush=True)
