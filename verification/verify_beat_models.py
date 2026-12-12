"""Verify the three beat-token Transformers (models/sbp_transformer.py, models/dbp_transformer.py, models/beat_blocks.py) against legacy.

  PYTHONPATH=<legacy dir> CUDA_VISIBLE_DEVICES= python verification/verify_beat_models.py [--tokens fixtures|synthetic] [--cases bao_L10 ...]

Checks (CPU, float32):
  1. parameter count 195,042 per member for all three networks, strict loading of the real weights;
  2. per-member outputs (N, 12) of each network vs legacy ``BeatModel.raw`` on the same blocks (blocks cut by legacy ``beat_block``);
  3. block cutting: ``chest_anchored_block`` vs legacy ``beat_block`` (identical arrays);
  4. chest-candidate TTA: SBP read-out vs legacy ``Predictor82.beat_tta`` (A), DBP read-out vs the legacy v8 loop (median over readings,
     breathing-power weights) on the same tokens;
  5. training losses vs a transcription of the inline legacy expressions on random tensors.
Token source: ``fixtures`` = the legacy feature dicts stored in verification/fixtures (window tokens of the real sessions); ``synthetic`` =
random but realistic token arrays (used when the fixtures are not available).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification" / "fixtures"))

from models.beat_blocks import (BeatAxialTransformer, SBP_READINGS, DBP_READINGS, chest_anchored_block, chest_candidate_predictions,  # noqa: E402
                                dbp_candidate_readout, sbp_candidate_readout, lds_weights, huber_lds_loss, concordance_loss,
                                wasserstein1_loss, beat_training_loss, loop_augmentation, drop_beats)
from models.sbp_transformer import SbpBeatTransformer10s, SbpBeatTransformer20s  # noqa: E402
from models.dbp_transformer import DbpBeatTransformerWasserstein  # noqa: E402

WEIGHTS = ROOT / "weights"
MEMBERS = [("RBSt_Laug_sbp", SbpBeatTransformer10s), ("RBS20t_sbp", SbpBeatTransformer20s), ("RBNdm_dbp", DbpBeatTransformerWasserstein)]
results = []


def report(name, value, tol, unit="mmHg"):
    ok = bool(value <= tol)
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: max abs diff {value:.3e} {unit} (tol {tol:.0e})")


def synthetic_tokens(n_windows, k_beats, seed, shift=0.0):
    """Token dicts like legacy window_tokens: W (n, K, 48, 2, 64) float16, m, tk, rr, T, ci, bpl (n, 5, 16, 2)."""
    r = np.random.default_rng(seed)
    n_real = r.integers(6, k_beats + 1, n_windows)
    m = np.arange(k_beats)[None] < n_real[:, None]
    base = r.normal(size=(n_windows, 1, 48, 2, 64)) * 0.3
    W = (base + r.normal(size=(n_windows, k_beats, 48, 2, 64)) * 0.8 + shift) * m[:, :, None, None, None]
    return dict(W=W.astype(np.float16), m=m, tk=(np.arange(k_beats)[None] + 0.5) / k_beats * np.ones((n_windows, 1)),
                rr=1.0 + 0.1 * r.normal(size=(n_windows, k_beats)), T=0.8 + 0.1 * r.random(n_windows), ci=r.integers(0, 16, n_windows),
                bpl=r.normal(size=(n_windows, 5, 16, 2)) + 3.0 * np.exp(-((np.arange(16)[None, None, :, None] - r.integers(3, 12, n_windows)[:, None, None, None]) ** 2) / 8.0))


def synthetic_set(readings, n_windows, k_beats, seed):
    base = synthetic_tokens(n_windows, k_beats, seed)
    out = {}
    for go in readings:
        t = dict(base)
        t["W"] = (base["W"].astype(np.float32) + np.random.default_rng(seed + 100 + go).normal(size=base["W"].shape) * 0.05
                  * base["m"][:, :, None, None, None]).astype(np.float16)
        t["ci"] = np.clip(base["ci"] + np.random.default_rng(seed + go + 7).integers(-1, 2, n_windows), 0, 15)
        out[go] = t
    return out


def fixture_tokens(case):
    from load import load_case
    c = load_case(case, adc=False)
    feats = c["features"]
    out = {}
    for key in ("tok10", "tok20"):
        per = {}
        for go in DBP_READINGS:
            pre = f"{key}/{go}/"
            if pre + "W" in feats:
                per[go] = {k: feats[pre + k] for k in ("W", "m", "tk", "rr", "T", "ci", "bpl") if pre + k in feats}
        if per:
            out[key] = per
    return out


def bit_identity(device, amp, train_mode):
    """Forward of the new network vs legacy ``build(...)`` with the same stored weights on the same random input: max abs diff must be EXACTLY 0.
    device 'cpu' (float32) or 'cuda:<i>' (bf16 autocast when amp).  train_mode: both nets in train() with the same RNG seed (dropout, drop-path)."""
    import importlib
    tag = f"{device}{' bf16' if amp else ' fp32'}{' train' if train_mode else ' eval'}"
    for name, cls in MEMBERS:
        ckpt = torch.load(str(WEIGHTS / f"{name}.pt"), map_location="cpu", weights_only=False)
        leg = importlib.import_module("fivemin." + ckpt["module"]).build(*ckpt["build_args"], **ckpt["build_kw"]).to(device)
        leg.load_state_dict(ckpt["state"])
        new, _ = cls.from_checkpoint(str(WEIGHTS / f"{name}.pt"))
        new = new.to(device)
        for net in (leg, new):
            net.train(train_mode)
            net.eval() if not train_mode else None
        g = torch.Generator().manual_seed(3)
        B, G, K = 5, 12, 20
        w = torch.randn(B, G, K, 33, 2, 64, generator=g).clamp(-6, 6).to(device)
        m = (torch.arange(K)[None, None] < torch.randint(4, K + 1, (B, G, 1), generator=g)).to(device)
        w = w * m[..., None, None, None]
        tk = torch.rand(B, G, K, generator=g).to(device)
        bs = torch.randn(B, G, K, 2, generator=g).to(device)
        cm = torch.ones(B, G, 2, dtype=torch.bool, device=device)
        if train_mode:
            cm = torch.rand(B, G, 2, generator=g).to(device) >= 0.1
            cm[..., 0] = True
        outs = []
        for net in (leg, new):
            torch.manual_seed(11)
            if device.startswith("cuda"):
                torch.cuda.manual_seed_all(11)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                outs.append(net(w, m, tk, bs, cm).float().cpu())
        report(f"{name} forward bit identity [{tag}]", float((outs[0] - outs[1]).abs().max()), 0.0, "z")
    # grouped sub-modules: distance features buffer
    leg_ffd = importlib.import_module("fivemin.zoo_wbn").build(*ckpt["build_args"], **ckpt["build_kw"]).ffd
    new_ffd = new.distance_features.cpu()
    report(f"distance-embedding Fourier features (1 vs legacy)", float((leg_ffd.cpu() - new_ffd).abs().max()), 0.0, "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=None, help="RTX 3090 index for the bf16 autocast bit-identity check (never 0)")
    ap.add_argument("--tokens", default="auto")
    ap.add_argument("--cases", nargs="*", default=["bao_L10", "bao_L20", "phat_L10"])
    a = ap.parse_args()
    torch.set_num_threads(4)
    from fivemin import final_v8 as V8, final_v82 as V82, ccand_n12 as CC

    nets, stats, legacy = {}, {}, {}
    print("1. parameters / strict loading")
    for name, cls in MEMBERS:
        nets[name], stats[name] = cls.from_checkpoint(str(WEIGHTS / f"{name}.pt"))
        legacy[name] = V8.BeatModel(str(WEIGHTS / f"{name}.pt"), dev="cpu")
        n = sum(p.numel() for p in nets[name].parameters()) // 12
        ok = n == 195_042
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {n} parameters per member (expected 195042), column {stats[name].output_column}, "
              f"centre {stats[name].centre:.3f}, test batch {stats[name].test_batch}")

    sources = []
    if a.tokens in ("auto", "fixtures"):
        for case in a.cases:
            try:
                tk = fixture_tokens(case)
                if tk:
                    sources.append((case, tk))
            except Exception as e:  # noqa: BLE001
                print(f"  (fixture {case} not usable: {type(e).__name__}: {e})")
    if a.tokens == "synthetic" or (a.tokens == "auto" and not sources):
        sources = [("synthetic10", {"tok10": synthetic_set(DBP_READINGS, 3, 24, 1)}),
                   ("synthetic20", {"tok20": synthetic_set(SBP_READINGS, 2, 48, 2)})]
    for case, tok in sources:
        print(f"\ntokens: {case}")
        for key, per in tok.items():
            members = [m for m in ("RBSt_Laug_sbp", "RBNdm_dbp") if key == "tok10"] + (["RBS20t_sbp"] if key == "tok20" else [])
            go0 = 0
            print(f"2/3. per-member outputs and block cutting ({key}, windows {len(per[go0]['T'])})")
            for name in members:
                worst, wb = 0.0, 0.0
                for go, tokens in per.items():
                    d_leg, st_leg = V8.beat_block(tokens)
                    block, st = chest_anchored_block(tokens)
                    wb = max(wb, float(np.abs(d_leg["W"] - block.waveforms).max()), float(np.abs(st_leg - st).max()))
                    p_old = legacy[name].raw(d_leg)
                    p_new = nets[name].predict(stats[name], block)
                    worst = max(worst, float(np.abs(p_old - p_new).max()))
                report(f"{name} outputs over {len(per)} readings (exact)", worst, 0.0)
                report(f"{name} block cutting", wb, 0.0, "")
            print(f"4. chest-candidate TTA ({key})")
            cci, ccf, cwr, cwc = CC.beat_candidates(np.asarray(per[0]["bpl"]))
            if key == "tok10":
                gos = DBP_READINGS if all(g in per for g in DBP_READINGS) else tuple(per)
                gos5 = tuple(g for g in SBP_READINGS if g in per)
                A_old, P_old, _ = V82.Predictor82.beat_tta(None, legacy["RBSt_Laug_sbp"], per, gos5)
                slots = chest_candidate_predictions(nets["RBSt_Laug_sbp"], stats["RBSt_Laug_sbp"], per, gos5, cci, ccf)
                report("SbpBeatTransformer10s TTA slots", float(np.abs(P_old - slots).max()), 1e-3)
                report("SbpBeatTransformer10s TTA read-out", float(np.abs(A_old - sbp_candidate_readout(slots, cwr)).max()), 1e-3)
                # legacy DBP read-out (final_v8.Predictor.predict_features, copied)
                P16 = np.zeros((len(gos), cci.shape[1] + 1, len(per[0]["T"]), 12))
                for i, go in enumerate(gos):
                    D0, _ = V8.beat_block(per[go])
                    parts = [D0]
                    for j in range(cci.shape[1]):
                        has = cci[:, j] >= 0
                        cj = np.where(has, np.clip(np.round(ccf[:, j] - V8.DEL[go]) - 4, 0, 15), per[go]["ci"]).astype(int)
                        parts.append(V8.beat_block(per[go], cj)[0])
                    Dall = {k_: np.concatenate([p_[k_] for p_ in parts]) for k_ in D0}
                    P16[i] = legacy["RBNdm_dbp"].raw(Dall).reshape(cci.shape[1] + 1, len(per[0]["T"]), -1)
                pB_old = (np.median(P16[:, 1:], 0) * cwr.T[:, :, None]).sum(0)
                slots_d = chest_candidate_predictions(nets["RBNdm_dbp"], stats["RBNdm_dbp"], per, gos, cci, ccf)
                report("DbpBeatTransformerWasserstein TTA read-out", float(np.abs(pB_old - dbp_candidate_readout(slots_d, cwr)).max()), 1e-3)
            else:
                gos5 = tuple(g for g in SBP_READINGS if g in per)
                A_old, P_old, _ = V82.Predictor82.beat_tta(None, legacy["RBS20t_sbp"], per, gos5)
                slots = chest_candidate_predictions(nets["RBS20t_sbp"], stats["RBS20t_sbp"], per, gos5, cci, ccf)
                report("SbpBeatTransformer20s TTA read-out", float(np.abs(A_old - sbp_candidate_readout(slots, cwr)).max()), 1e-3)

    print("\n1b. bit identity of the forward (same weights, random input)")
    bit_identity("cpu", False, False)
    bit_identity("cpu", False, True)
    if a.gpu is not None:
        assert a.gpu != 0, "never GPU 0"
        bit_identity(f"cuda:{a.gpu}", True, False)
        bit_identity(f"cuda:{a.gpu}", True, True)
    print("\n5. training losses vs inline legacy formulas (random tensors)")
    g = torch.Generator().manual_seed(0)
    pred, y = torch.randn(16, 12, 2, generator=g), torch.randn(16, 12, 2, generator=g)
    lds = torch.rand(16, 12, 2, generator=g) + 0.5
    tw = torch.tensor([1.0, 0.0])
    # transcription of zoo_wbs / zoo_wbn / zoo_wbc fit_predict
    l_ = torch.nn.functional.huber_loss(pred, y, reduction="none") * lds * tw
    loss_ref = l_.mean((0, 2)).sum()
    pm_, ym_ = pred.mean(0, keepdim=True), y.mean(0, keepdim=True)
    cov_ = ((pred - pm_) * (y - ym_)).mean(0)
    ccc_ = 2 * cov_ / (pred.var(0, unbiased=False) + y.var(0, unbiased=False) + (pm_ - ym_)[0] ** 2 + 1e-6)
    sbp_ref = loss_ref + 0.5 * ((1 - ccc_) * tw).sum()
    report("SBP loss (Huber x LDS x tw + 0.5 CCC)", float((SbpBeatTransformer10s.loss(pred, y, lds) - sbp_ref).abs()), 1e-6, "")
    l2 = (torch.nn.functional.huber_loss(pred, y, reduction="none") * lds).mean((0, 2)).sum()
    dbp_ref = l2 + 1.0 * (torch.sort(pred, 0).values - torch.sort(y, 0).values).abs().mean(0).sum() + 0.5 * (1 - ccc_).sum()
    report("DBP loss (Huber x LDS + W1 + 0.5 CCC)", float((DbpBeatTransformerWasserstein.loss(pred, y, lds) - dbp_ref).abs()), 1e-6, "")
    labels = np.random.default_rng(0).normal([112, 74], [11, 11], (30, 2))
    subj = np.repeat(np.arange(5), 6)
    labels = labels[np.repeat(np.arange(5) * 6, 6)]
    w = lds_weights(labels, subj, 5.0)
    labs = np.array([labels[subj == s][0] for s in np.unique(subj)])
    ref = np.stack([(np.exp(-(labels[:, t:t + 1] - labs[None, :, t]) ** 2 / 50.0).sum(1)) ** -0.5 for t in range(2)], 1)
    report("LDS weights", float(np.abs(w - ref / ref.mean(0, keepdims=True)).max()), 1e-12, "")
    # smoke tests of the regularisers (shapes, invariants)
    mask = torch.rand(4, 12, 24) > 0.3
    idx, slot_mask = drop_beats(mask, 0.4, 16)
    ok = idx.shape == (4, 12, 16) and bool(slot_mask.any(-1).all()) and bool((mask.gather(-1, idx) | ~slot_mask).all())
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] drop_beats invariants (>= 1 kept, kept beats are real)")
    out = loop_augmentation(torch.zeros(4, 12, 16, 33, 2, 64), torch.ones(4, 12, 16, 4, 33, 2, 64), 0.5)
    ok = out.shape == (4, 12, 16, 33, 2, 64) and set(out.unique().tolist()) <= {0.0, 1.0}
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] loop_augmentation shape / values")
    print("\nOVERALL:", "PASS" if all(results) else "FAIL", f"({sum(results)}/{len(results)} checks)")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
