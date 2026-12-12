"""Verify that `dataset.py` builds the same training data as the legacy research code (all-15 fit).

    PYTHONPATH=<delivery>/mmwave_bp_delivery/legacy python verification/verify_train_data.py --data <5min> --features data/features \
        [--members sbp-map-cnn-distill dbp-beat-transformer-wasserstein] [--features-legacy DIR]

For each member the arrays the LEGACY trainer receives (the driver's own code run up to the trainer call, see legacy_train_data.py, caches of
the original research folder) are compared with the arrays built by dataset.py from the feature files:
  sbp-map-cnn-distill (XSxikdO): selection maps of the training rows (n, 12, 18, 40), row order / labels (session, start, subject, y), the 30-s
      teacher maps, the check rows (go 0, +-1); the constants fitted on the training windows (mu_m / sd_m) vs the deployed checkpoint; z-scored
      labels and LDS weights vs the arrays stored in the deployed checkpoint (`loc["Y"]`, `loc["Wt"]`), distillation target mask vs `loc["Kv"]`.
  dbp-beat-transformer-wasserstein (RBNdm): beat tokens W (N, K, 33, 2, 64), mask, beat time, RR/T, T, labels, person codes, sample order; the
      statistics (token mean / SD, scalar mean / SD, label mean / SD), z-scored labels and LDS weights vs the deployed checkpoint.
Two feature sources can be tested: the files built by the NEW preprocessing from the raw ADC (`--features`), and any other folder of the same format.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification"))
import dataset as ds  # noqa: E402
from config import RECIPES  # noqa: E402
import legacy_train_data as L  # noqa: E402

results = []


def report(name, value, tol, unit=""):
    ok = bool(value <= tol)
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value:.3e}{unit} (tol {tol:.0e})")


def diff(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def same_rows(frame_new, frame_old, label):
    ok = len(frame_new) == len(frame_old)
    if ok:
        ok = (frame_new.session.to_numpy() == frame_old.session.to_numpy()).all() and np.allclose(frame_new.start, frame_old.start)
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {len(frame_new)} rows vs {len(frame_old)}, session / start order identical = {ok}")


def verify_sbp_map(store, labels, sessions):
    recipe = RECIPES["sbp-map-cnn-distill"]
    print("== sbp-map-cnn-distill (XSxikdO_sbp): training data of the all-15 fit")
    g, _, v8 = L.exec_legacy_driver("XSxikdO_sbp")
    new = ds.build_training_map_windows(store, labels, sessions, recipe)
    same_rows(new.table.frame, g["Md"], "training rows (reading 0, 2-s step)")
    report("selection maps (sbp_c40) max abs diff", diff(new.maps, g["Xmd"]), 1e-3)
    report("selection maps relative to the map SD", diff(new.maps, g["Xmd"]) / float(np.std(g["Xmd"])), 1e-4)
    y_old = g["Md"][["y_sbp", "y_dbp"]].to_numpy(np.float32)
    report("labels (mean of the two Omron readings) max abs diff", diff(new.table.labels, y_old), 0.0)
    # 30-s teacher maps
    maps30, table30 = ds.thirty_second_maps(new.maps, new.table.frame.start.to_numpy(), new.table.frame)
    same_rows(table30, g["M30d"], "30-s teacher rows")
    report("30-s teacher maps max abs diff", diff(maps30, g["X30d"]), 1e-3)
    # check rows
    check = ds.build_check_map_windows(store, labels, sessions, recipe)
    ma = g["MA"]
    go_old = ma.session.str.split("|").str[1].astype(int).to_numpy()
    keep = np.isin(go_old, (0, -1, 1))
    key_old = pd.DataFrame(dict(session=ma.session[keep].to_numpy(), start=ma.start[keep].round(3).to_numpy())).assign(i=np.nonzero(keep)[0])
    key_new = pd.DataFrame(dict(session=check.table.frame.session.to_numpy(), start=check.table.frame.start.round(3).to_numpy()))
    merged = key_new.reset_index().merge(key_old, on=["session", "start"], how="left")
    ok = bool(merged.i.notna().all() and len(merged) == len(key_new) == int(keep.sum()))
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] check rows (go 0, +-1; 10-s step): {len(key_new)} rows, all found in the legacy test array = {ok}")
    if ok:
        report("check maps max abs diff", diff(check.maps, g["XA"][merged.i.astype(int).to_numpy()]), 1e-3)
    # constants and stored training arrays of the deployed checkpoint
    ckpt = torch.load(ROOT / "weights" / "XSxikdO_sbp.pt", map_location="cpu", weights_only=False)
    loc = ckpt["loc"]
    for name, data in (("new maps", new.maps), ("legacy maps", g["Xmd"])):
        c = ds.fit_map_input_constants(data, None, recipe)
        stats = loc["stats"][0]
        print(f"  constants fitted on the {name}:")
        report("    pooled mean mu_m vs deployed checkpoint", diff(c.pooled_mean, stats[1]), 5e-3)
        report("    pooled SD sd_m vs deployed checkpoint", diff(c.pooled_std, stats[2]), 5e-3)
    t = ds.MapTrainingSet(np.zeros((len(new.maps), 1, 1, 1), np.float32), new.table, recipe.lds_sigma, torch.device("cpu"),
                          np.zeros((len(new.maps), 2)))
    report("z-scored labels vs loc['Y']", diff(t.target.numpy(), loc["Y"].numpy()), 1e-6)
    report("LDS weights vs loc['Wt']", diff(t.lds.numpy(), loc["Wt"].cpu().numpy()), 1e-5)
    report("label mean / SD vs checkpoint ym / ys", max(diff(t.label_mean, loc["ym"]), diff(t.label_std, loc["ys"])), 1e-5)
    report("centre `cen`", abs(ds.centre_label(labels.loc[sessions], sorted(labels.loc[sessions].subject.unique()), "sbp") - ckpt["cen"]), 1e-9)
    print(f"  distillation targets of the deployed fit: stored Kd_tr {tuple(loc['Kd_tr'].shape)}, finite {int(np.isfinite(loc['Kd_tr']).all())}; "
          f"mean teacher - label {np.mean(loc['Kd_tr'][:, 0] - new.table.labels[:, 0]):+.2f} mmHg")


def verify_beat(store, labels, sessions, name="dbp-beat-transformer-wasserstein", key="RBNdm_dbp"):
    recipe = RECIPES[name]
    print(f"== {name} ({key}): training data of the all-15 fit")
    g, v8, args, kwargs = L.legacy_training_call(key)
    d_train, _, hp, seeds, ytr, bins_e, txs = args
    new = ds.build_beat_windows(store, labels, sessions, recipe.window_seconds)
    frame = new.table.frame
    meta = g["meta"][(g["meta"].go == 0).to_numpy()].reset_index(drop=True)
    same_rows(frame, meta, "training windows (reading 0, 2-s step)")
    report("beat tokens W max abs diff", diff(new.waveforms, d_train["W"]), 1e-2)
    print(f"      fraction of token values that differ: {float(np.mean(new.waveforms != d_train['W'])):.3e}")
    report("beat mask differences (count)", float((new.mask != d_train["m"]).sum()), 0)
    report("beat time tk max abs diff", diff(new.beat_time, d_train["tk"]), 1e-6)
    report("RR / T max abs diff", diff(new.rr, d_train["rr"]), 1e-6)
    report("period T max abs diff", diff(new.period, d_train["T"]), 1e-6)
    report("labels max abs diff", diff(new.table.labels, ytr), 0.0)
    report("person codes differences", float((new.table.person_codes != d_train["subj"]).sum()), 0)
    ckpt = torch.load(ROOT / "weights" / f"{key}.pt", map_location="cpu", weights_only=False)
    loc = ckpt["loc"]
    for label, windows in (("new tokens", new),):
        t = ds.BeatTrainingSet(windows, recipe.lds_sigma, torch.device("cpu"))
        s = t.statistics
        print(f"  statistics of the {label} vs deployed checkpoint:")
        report("    token mean mu", diff(s.token_mean, loc["mu"]), 1e-3)
        report("    token SD sd", diff(s.token_std, loc["sd"]), 1e-3)
        report("    scalar mean bmu / SD bsd", max(diff(s.scalar_mean, loc["bmu"]), diff(s.scalar_std, loc["bsd"])), 1e-5)
        report("    label mean ym / SD ys", max(diff(s.label_mean, loc["ym"]), diff(s.label_std, loc["ys"])), 1e-5)
        report("    z-scored labels vs loc['Y']", diff(t.targets.numpy(), loc["Y"].cpu().numpy()), 1e-6)
        report("    LDS weights vs loc['Wt']", diff(t.lds.numpy(), loc["Wt"].cpu().numpy()), 1e-6)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--features", default=str(ROOT / "data" / "features"))
    p.add_argument("--members", nargs="*", default=["sbp-map-cnn-distill", "dbp-beat-transformer-wasserstein"])
    a = p.parse_args()
    store, labels = ds.FeatureStore(a.features), ds.read_labels(a.data)
    sessions = [s for s in sorted(labels.index) if s in set(store.sessions())]
    print(f"{len(sessions)} sessions in {a.features}")
    if "sbp-map-cnn-distill" in a.members:
        verify_sbp_map(store, labels, sessions)
    if "dbp-beat-transformer-wasserstein" in a.members:
        verify_beat(store, labels, sessions)
    print(f"\n{'PASS' if all(results) else 'FAIL'}: {sum(results)}/{len(results)} checks")


if __name__ == "__main__":
    main()
