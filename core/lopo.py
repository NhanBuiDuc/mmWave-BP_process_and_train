"""Leave-one-person-out (LOPO) machinery: the outer folds and the leave-two-out proxy networks.

Where it sits in the data flow:  features -> networks (`training.py`) -> THIS MODULE trains many networks around one held-out person ->
read-outs (`readouts.py`) -> product (`evaluation.py`).  Called by `evaluation.lopo_evaluation` (`evaluate.py`, mode lopo) and by
`train_runs.train_split` (the proxy networks of the split use `train_proxy`).

Inputs  : feature files, Omron labels.   Outputs: `<lopo dir>/folds/<person>/` (nine checkpoints + `oof_<proxy>.npz`) and
`<lopo dir>/pairs/<proxy>/<a>__<b>.npz` (held-out predictions of the proxy networks).  The folder layout is described below.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from core import dataset as ds
from core import recipes, settings, training
from core.recipes import (LOPO_BEAT_READINGS, LOPO_PROXIES, LOPO_PROXY_TARGET, LOPO_SBP_READINGS, NUM_MEMBERS, RECIPES, TRAINING_ORDER)
from core.training import (beat_predict, gpu_name, map_predict_mmhg, peak_gpu_mib, refuse_if_stale, release_gpu, resolve_device, save_fit,
                           training_fingerprint)
from core.utils import echo, fingerprint_path, file_sha256, progress, write_fingerprint

# Legacy method (`final_v8.py`: `ridge_g1`, `choose_a3`, `onefold`; `newn4/autow.py`, `newn15/ridge15.py`, `newloss/lopo_rbn.py` with RB_PAIR),
# reproduced here without shortcuts.  For the held-out person o (outer fold):
#   * the nine networks are trained on the other 14 people (`train_fold`); they predict o's windows.
#   * the read-outs of the fold are fitted ONLY on the 14 training people, from predictions that saw neither o nor the person they predict:
#       - G1 ridge (3 DBP map networks): standardised in-sample embeddings of the 14 people (taken from the fold's networks) -> ridge towards
#         t = (1 - a) y + a m*, where m* needs the beat member's prediction b_i of person i made by the leave-two-out model without {o, i}
#         (`ensemble.fit_g1_ridge`: alpha and lambda by an inner leave-one-person-out over the 14 people on the PRODUCT error);
#       - A3 weights (two SBP map networks): the simplex grid point with the lowest mean over the 14 people i of the product error of the
#         leave-two-out proxy models without {o, i} (`ensemble.choose_a3_weights`).
#   * the leave-two-out ("pair") models are trained on the remaining 13 people, once per unordered pair {a, b} and proxy network
#     (`recipes.LOPO_PROXIES`), and predict both a and b (`train_pair_batch`).
#   * the held-out person's measurements of 10 / 20 / 30 s are predicted with the deployed code path (`ensemble.run_networks`, per-measurement
#     slices of the feature set of each recording) using the fold's networks and read-outs (`evaluation.predict_held_out`).
# Folder layout of a run (`settings.LOPO_DIR` = outputs/lopo):
#   folds/<person>/    nine checkpoints, _fit.csv, _z.npz, oof_<proxy>.npz (the fold's own predictions of the proxy networks), readouts, DONE
#   pairs/<proxy>/<a>__<b>.npz   held-out predictions of the leave-two-out model without a and b (who, go, start, y, p (N, G))
#   inner_*.csv, lopo_oof/l30_*.csv, lopo_*.csv   tables in the formats of the stored legacy files


def _proxy_spec(tag):
    return next((name, changes) for key, name, changes in LOPO_PROXIES if key == tag)


def _person_sessions(labels, store, people):
    """The recording used for the read-out fits of each person: the FIRST recording with a feature file (the 5-min step; the fit tables key their rows by
    (person, window start), so one recording per person keeps the protocol of the released system; see KNOWN_ISSUES)."""
    available = set(store.sessions())
    first = {}
    for s in sorted(labels.index):
        if labels.loc[s].subject in people and s in available:
            first.setdefault(labels.loc[s].subject, s)
    return list(first.values())


def _atomic_savez(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez(temporary, **arrays)
    os.replace(temporary, path)


def proxy_predictions(trained, tag, store, labels, people, device) -> dict:
    """Held-out predictions of a proxy network for the 10-s windows (start a multiple of 10 s) of `people`:
    dict(who (N,), go (N,), start (N,), y (N,) mmHg label of the network's target, p (N, G) mmHg).  SBP map proxies: readings
    `LOPO_SBP_READINGS`; the DBP beat proxy: `LOPO_BEAT_READINGS` (no chest-candidate averaging, as the legacy leave-two-out files)."""
    recipe = trained.recipe
    sessions = _person_sessions(labels, store, set(people))
    if recipe.family == "beat":
        windows = ds.build_beat_windows(store, labels, sessions, recipe.window_seconds, readings=LOPO_BEAT_READINGS, step_s=ds.CHECK_STEP_S)
        p = beat_predict(trained, windows, device)
    else:
        windows = ds.build_map_windows(store, labels, sessions, recipe, readings=LOPO_SBP_READINGS, step_s=ds.CHECK_STEP_S, tag_readings=True)
        p = map_predict_mmhg(trained, windows, device)[:, :, 0 if recipe.target == "sbp" else 1]
    frame = windows.table.frame
    return dict(who=frame.subject.to_numpy().astype(str), go=frame.go.to_numpy(), start=frame.start.to_numpy(float),
                y=frame[recipe.target].to_numpy(float), p=np.asarray(p, np.float32))


def train_fold(held_out_person, n_seeds=NUM_MEMBERS, device="cpu", out_dir=None, log=echo):
    """Outer fold of `held_out_person`: the nine networks on the other 14 people (12 seeds each) saved to `<out_dir>/folds/<person>/`, plus
    the fold's own predictions of the three proxy networks (`oof_<proxy>.npz`; XSxi = the SBP map CNN without distillation is trained in
    addition).  Resumable network by network; returns the fold folder.  Timing of every network: `timing.csv`."""
    fold_dir = Path(out_dir or settings.LOPO_DIR) / "folds" / held_out_person
    fold_dir.mkdir(parents=True, exist_ok=True)
    if (fold_dir / "DONE").exists():
        return fold_dir
    store, labels = ds.open_store(), ds.read_labels()
    dev = resolve_device(str(device))
    jobs = [(name, RECIPES[name].internal_name, None) for name in TRAINING_ORDER] + [("sbp-map-cnn-distill", "XSxi_sbp", {"distillation_weight": 0.0})]
    for name, internal, changes in progress(jobs, desc=f"fold {held_out_person}", unit="network"):
        done = (fold_dir / "oof_XSxi_sbp.npz") if changes else (fold_dir / f"{internal}.pt")
        if done.exists():
            continue
        t0 = time.time()
        fit = training.train_network(name, store, labels, held_out_person, dev, 0, n_seeds, log=lambda s: None, recipe_changes=changes,
                            with_check=RECIPES[name].family == "dbp_map" and not changes)             # only the DBP map networks need check rows (G1 embeddings)
        if internal in LOPO_PROXY_TARGET:                                                       # the fold's own out-of-fold predictions
            pred = proxy_predictions(fit.trained, internal, store, labels, [held_out_person], dev)
            training_people = ds.train_subjects(sorted(labels.subject.unique()), held_out_person)
            pred["cen"] = np.float64(ds.centre_label(labels, training_people, LOPO_PROXY_TARGET[internal]))      # mean label of the 14 people
            _atomic_savez(fold_dir / f"oof_{internal}.npz", **pred)
        if not changes:
            save_fit(fit, fold_dir)
        seconds = time.time() - t0
        with open(fold_dir / "timing.csv", "a") as f:
            f.write(f"{internal},{seconds:.1f},{fit.trained.seconds:.1f},{gpu_name(dev)}\n")
        log(f"[fold {held_out_person}] {internal}: {seconds:.0f} s (training {fit.trained.seconds:.0f} s) on {gpu_name(dev)}, GPU memory peak {peak_gpu_mib(dev):.0f} MiB")
        del fit
        release_gpu()
    (fold_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    return fold_dir


def pair_list(people):
    """All unordered pairs {a, b} of `people` in the order of `recipes.ALL_PEOPLE`."""
    order = [p for p in recipes.ALL_PEOPLE if p in people]
    return [(a, b) for i, a in enumerate(order) for b in order[i + 1:]]


def train_proxy(excluded, predicted, tag, n_seeds=NUM_MEMBERS, device="cpu", out_dir=None, store=None, labels=None, log=echo, seed0=0, overwrite=None):
    """Proxy network `tag` (`recipes.LOPO_PROXIES`) trained WITHOUT the people `excluded` (same recipe and seeds as the outer folds); it predicts the
    windows of the people `predicted` -> `pairs/<tag>/<predicted joined by __>.npz`.  Skips a finished file.
    leave-two-out (LOPO): excluded = predicted = [a, b].   split: excluded = every non-train person + [i], predicted = [i].
    overwrite None (LOPO): a file that exists is reused as it is.  overwrite True / False (split): the file carries a fingerprint (recipe, people,
    seeds, features, labels); a file that does not match is refused unless overwrite is True, and True always retrains."""
    path = Path(out_dir or settings.LOPO_DIR) / "pairs" / tag / ("__".join(predicted) + ".npz")
    store = store or ds.open_store()
    labels = labels if labels is not None else ds.read_labels()
    name, changes = _proxy_spec(tag)
    fp = None
    if overwrite is not None:
        fp = training_fingerprint(name, store, labels, list(excluded), seed0, n_seeds, changes or None, extra=dict(proxy=tag, predicted=list(predicted)))
        if path.exists() and not overwrite:
            training.adopt_legacy_file(path, fp, store, labels, list(excluded), "proxy")
            refuse_if_stale(path, fp)
            return path
    elif path.exists():
        return path
    dev = resolve_device(str(device))
    t0 = time.time()
    fit = training.train_network(name, store, labels, list(excluded), dev, seed0, n_seeds, log=lambda s: None, recipe_changes=changes or None, with_check=False)
    if fp is not None:
        fingerprint_path(path).unlink(missing_ok=True)
    _atomic_savez(path, **proxy_predictions(fit.trained, tag, store, labels, list(predicted), dev))
    if fp is not None:
        write_fingerprint(path, dict(fp, sha256=file_sha256(path)))
    log(f"[proxy {tag}] without {', '.join(excluded)}: {time.time() - t0:.0f} s (training {fit.trained.seconds:.0f} s) on {gpu_name(dev)}, GPU memory peak {peak_gpu_mib(dev):.0f} MiB")
    del fit
    release_gpu()
    return path


def train_pair_batch(tag, people=None, n_seeds=NUM_MEMBERS, device="cpu", out_dir=None, log=echo):
    """All pairs {a, b} that contain at least one of `people` (default all 105 pairs of the 15 people) for the proxy network `tag`: the proxy
    is trained on the 13 people without a and b and predicts both (`pairs/<tag>/<a>__<b>.npz`).  One process runs many pairs (the feature
    files stay open).  Resumable pair by pair."""
    people = list(people or recipes.ALL_PEOPLE)
    pairs = [(a, b) for a, b in pair_list(recipes.ALL_PEOPLE) if a in people or b in people]
    store, labels = ds.open_store(), ds.read_labels()
    store.cache_blocks = True                                       # the same 15 sessions are used by every pair (about 1 GB of beat blocks)
    for a, b in progress(pairs, desc=f"pairs {tag}", unit="pair"):
        train_proxy([a, b], [a, b], tag, n_seeds, device, out_dir, store, labels, log)


