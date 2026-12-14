"""Read-out fitting: the A3 weights (SBP maps) and the G1 ridge (DBP maps) that sit on top of the nine networks, and the files that store them.

Where it sits in the data flow:  networks (`training.py`) -> proxy predictions (`lopo.py`, or the stored `data/reference_predictions/member_lopo`)
-> READ-OUTS (this module, fitting functions in `ensemble.py`) -> `stats.json`, `G1_ridge.npz`, `choices.json` next to the checkpoints
-> ensemble inference (`ensemble.load_ensemble`).  Called by `train_runs.py` (train_all, train_split) and `evaluation.py` (LOPO folds).

Inputs  : the `<block>_z.npz` embeddings of the three DBP map networks, tables of out-of-fold predictions (`inner_*.csv` / `l30_*.csv` / `pairs/`).
Outputs : `G1_ridge.npz`, `G1_ridge_fit.csv`, `stats.json`, `choices.json` in the checkpoint folder (same format as `weights/`).
EXTENSION POINT (add a read-out): add its fit function to `ensemble.py`, call it from `fit_readouts` / `fit_fold_readouts` and store its result in
`build_stats` (`stats.json`); `ensemble.load_readouts` and `combine_*` read it back.  The grids are in `recipes.py` section 7.
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from core import ensemble, map_inputs, recipes, scoring, settings
from core.recipes import (A3_MEMBERS, G1_RIDGE_BLOCKS, LOPO_A3_PROXY, LOPO_BEAT_READINGS, LOPO_OOF_FILE, LOPO_PROXY_FILE, LOPO_SBP_READINGS,
                          NUM_MEMBERS, RECIPES, VERSION, recipe_by_internal_name)
from core.utils import echo

MEMBER_LOPO_DIR = settings.REFERENCE_DIR / "member_lopo"        # stored out-of-fold predictions of the released system (read-outs of train_all)


# ---------------------------------------------------------------------------------------------------------------- nested read-outs
def inner_table(lopo_dir, tag, outer=None, only=None) -> pd.DataFrame:
    """All finished proxy files of `tag` as one table in the format of the stored `inner_*.csv` (columns who, other, go, seed, rseed, start, p, y:
    the model trained without {who, other} predicts `who`).  A file named `<a>__<b>` (leave-two-out) gives other = the second person; a file
    named `<i>` (split: the model without the test people and i) gives other = `outer` (the key of the fold, e.g. SPLIT_KEY).
    only: use the files of these people only (split: the train people)."""
    frames = []
    for path in sorted((Path(lopo_dir) / "pairs" / tag).glob("*.npz")):
        if ".tmp" in path.name:
            continue
        names = path.stem.split("__")
        if only is not None and not set(names) <= set(only):                  # leftover file of another split: not part of this fit
            continue
        z = np.load(path)
        n, G = z["p"].shape
        who = z["who"].astype(str)
        seed = np.tile(np.arange(G), n)
        other = np.where(who == names[0], names[1], names[0]) if len(names) == 2 else np.full(len(who), outer)
        frames.append(pd.DataFrame(dict(who=np.repeat(who, G), other=np.repeat(other, G), go=np.repeat(z["go"], G), seed=seed,
                                        rseed=seed, start=np.repeat(z["start"], G), p=z["p"].reshape(-1).astype(np.float64), y=np.repeat(z["y"], G))))
    return pd.concat(frames, ignore_index=True)


def beat_pair_predictions(inner_beat: pd.DataFrame, outer: str) -> dict:
    """Ridge target inputs of the outer fold `outer` (legacy `RBNDM_PAIR` lookup): person i -> the beat proxy trained without {outer, i}
    predicts i; mean over seeds, readings -1 / 0 / +1 and windows."""
    chosen = inner_beat[(inner_beat.other == outer) & inner_beat.go.isin(LOPO_BEAT_READINGS[1:])]
    return chosen.groupby("who").p.mean().to_dict()


def load_embedding_blocks(directory) -> dict:
    """The three DBP map networks' `<block>_z.npz` of a folder -> dict(z_tr (N, G, 1088) float16 embeddings of the training rows, subjects (N,),
    labels (P,) DBP label of each person in `np.unique(subjects)` order, z_te (N_te, G, 1088) embeddings of the check rows, dims (3,), check =
    the npz of the first block (go_te, start_te, session_te))."""
    blocks = [np.load(Path(directory) / f"{b}_z.npz", allow_pickle=True) for b in G1_RIDGE_BLOCKS]
    for other in blocks[1:]:
        assert np.array_equal(blocks[0]["subj_tr"], other["subj_tr"]), "the blocks were trained on different rows"
    subjects = blocks[0]["subj_tr"].astype(str)
    people = np.unique(subjects)
    labels = np.array([float(blocks[0]["ytr"][subjects == p, 1][0]) for p in people])
    return dict(z_tr=np.concatenate([b["z_tr"] for b in blocks], -1), subjects=subjects, labels=labels,
                z_te=np.concatenate([b["z_te"] for b in blocks], -1), dims=np.array([b["z_tr"].shape[-1] for b in blocks]), check=blocks[0])


def fit_fold_g1(fold_dir, outer, inner_beat, held_out=None, train_people=None) -> dict:
    """G1 ridge of the outer fold: embeddings of the fold's networks (the training people), beat targets from the leave-two-out beat proxies.
    held_out: the people the fold's networks did not see (default [outer]; split: every person that is not a train person).
    train_people: the people the fold's networks were trained on (split with an explicit list); default = everybody but `held_out`."""
    held_out = [outer] if held_out is None else list(held_out)
    block = load_embedding_blocks(fold_dir)
    z, subjects, labels = block["z_tr"], block["subjects"], block["labels"]
    people = np.unique(subjects)
    expected = len(recipes.ALL_PEOPLE) - len(held_out) if train_people is None else len(train_people)
    assert not set(held_out) & set(people) and len(people) == expected, f"fold {outer}: unexpected training people {people}"
    assert train_people is None or set(people) == set(train_people), f"fold {outer}: the networks were trained on {people}, not on {train_people}"
    beat = beat_pair_predictions(inner_beat, outer)
    missing = [p for p in people if p not in beat]
    assert not missing, f"leave-two-out beat predictions missing for {missing} (fold {outer})"
    return ensemble.fit_g1_ridge(z, subjects, labels, np.array([beat[p] for p in people]), float(labels.mean()))


def _columns(frame: pd.DataFrame) -> dict:
    return {c: frame[c].to_numpy() for c in ("who", "go", "seed", "start", "p", "y")}


def fit_fold_a3(inner_sbp: dict, outer, duration_s, n_seeds=NUM_MEMBERS, held_out=None):
    """A3 weights of the outer fold `outer` for one branch from the leave-two-out SBP map proxies (legacy `newn4/autow.choose`, readings as
    the deployed branch).  inner_sbp: proxy tag -> `inner_table`.  Returns (weights (2,), inner criterion)."""
    tags = LOPO_A3_PROXY[duration_s]
    readings = LOPO_SBP_READINGS
    own = {tag: inner_sbp[tag][inner_sbp[tag].other == outer] for tag in tags}
    label = own[tags[0]].groupby("who").y.first().to_dict()
    assert not set([outer] if held_out is None else held_out) & set(label), "a held-out person is in the A3 fit"       # no test person in the read-out
    predictions, labels, centres, persons = [], [], [], []
    for person in sorted(label):
        measured = [scoring.measurement_predictions({**_columns(own[tag][own[tag].who == person]), "cen": np.zeros(int((own[tag].who == person).sum()))},
                    duration_s, readings, n_seeds) for tag in tags]
        assert all(np.array_equal(m[1], measured[0][1]) for m in measured)
        predictions.append(np.stack([m[2] for m in measured], 1))
        labels.append(measured[0][3])
        centres.append(np.full(len(measured[0][3]), np.mean([v for q, v in label.items() if q != person])))     # mean label of the 13 others
        persons.append(measured[0][0])
    w, criterion, _ = ensemble.choose_a3_weights(np.concatenate(predictions), np.concatenate(labels), np.concatenate(centres), np.concatenate(persons),
                                                 duration_s=duration_s)
    return w, criterion


def fit_fold_readouts(fold_dir, outer, lopo_dir, n_seeds=NUM_MEMBERS, log=echo, held_out=None, train_people=None):
    """Nested read-outs of one outer fold from the proxy files of `lopo_dir`; written into the fold folder (`write_readouts`).
    held_out: people unseen by the fold's networks (default [outer]; split: every person that is not a train person, `outer` = SPLIT_KEY)."""
    held_out = [outer] if held_out is None else list(held_out)
    inner_beat = inner_table(lopo_dir, "RBNdm_dbp", outer, train_people)
    assert not set(held_out) & set(inner_beat[inner_beat.other == outer].who), "a held-out person is in the G1 beat targets"                   # no test person in the read-out
    t0 = time.time()
    g1 = fit_fold_g1(fold_dir, outer, inner_beat, held_out, train_people)
    sbp_tags = sorted({tag for tags in LOPO_A3_PROXY.values() for tag in tags})
    inner_sbp = {tag: inner_table(lopo_dir, tag, outer, train_people) for tag in sbp_tags}
    a3 = {}
    for duration in ensemble.DURATIONS_S:
        weights, criterion = fit_fold_a3(inner_sbp, outer, duration, n_seeds, held_out)
        a3[duration] = dict(members=list(A3_MEMBERS[duration]), weights=[float(x) for x in weights], mean_abs_error_in_sample=criterion)
    write_readouts(fold_dir, g1, a3)
    log(f"[fold {outer}] G1 alpha {g1['alpha']} lambda {sorted(set(g1['lam'].tolist()))}, A3 weights "
        + ", ".join(f"{d} s {a3[d]['weights']}" for d in a3) + f" ({time.time() - t0:.0f} s)")
    return g1, a3


# ---------------------------------------------------------------------------------------------------------------- stored read-out files
def _encode(value):
    """numpy array -> {"dtype", "shape", "data"} (stats.json encoding, read back by `ensemble.decode_array`)."""
    if isinstance(value, (np.ndarray, torch.Tensor)):
        value = np.asarray(value.cpu().numpy() if isinstance(value, torch.Tensor) else value)
        return {"dtype": str(value.dtype), "shape": list(value.shape), "data": value.reshape(-1).tolist()}
    if isinstance(value, (tuple, list)):
        return list(value)
    return value.item() if isinstance(value, (np.floating, np.integer)) else value


def build_stats(models_dir, g1, a3) -> dict:
    """`stats.json` of a folder of checkpoints (same content as `weights/stats.json`): centre, per-network label statistics, map input
    constants (cut out of the checkpoints' `loc`), A3 members / weights per branch, G1 summary.  Inference reads no labels."""
    checkpoints = {recipe.internal_name: torch.load(Path(models_dir) / f"{recipe.internal_name}.pt", map_location="cpu", weights_only=False)
                   for recipe in RECIPES.values()}
    centre, members, map_input = {}, {}, {}
    for name, ckpt in checkpoints.items():
        recipe = recipe_by_internal_name(name)
        centre.setdefault(recipe.target, float(ckpt["cen"]))
        assert abs(centre[recipe.target] - float(ckpt["cen"])) < 1e-9, f"{name}: centre differs from the other networks of {recipe.target}"
        members[name] = dict(centre=float(ckpt["cen"]), label_mean=np.asarray(ckpt["loc"]["ym"], np.float64).tolist(),
                             label_std=np.asarray(ckpt["loc"]["ys"], np.float64).tolist(), output_column=int(ckpt["col"]),
                             seeds=[int(s) for s in ckpt["seeds"]], target=recipe.target)
        if recipe.family != "beat":
            constants = map_inputs.MapInputConstants.from_checkpoint_loc(ckpt["loc"])
            map_input[name] = {f.name: _encode(getattr(constants, f.name)) for f in dataclasses.fields(constants)}
    people = sorted(checkpoints["RBNdm_dbp"]["people"])
    g1_entry = dict(alpha=float(g1["alpha"]), lam=[float(x) for x in g1["lam"]], centre=float(g1["centre"]), blocks=list(G1_RIDGE_BLOCKS),
                    dims=[int(d) for d in g1["dims"]], arrays_file="G1_ridge.npz")
    return dict(version=VERSION, centre=centre, training_people=people, members=members, map_input=map_input,
                a3={str(d): v for d, v in a3.items()}, g1=g1_entry)


def write_readouts(models_dir, g1, a3, beat_source="leave-two-out"):
    """Write `G1_ridge.npz` (arrays and fit diagnostics, same keys as `weights/G1_ridge.npz`), `G1_ridge_fit.csv` (G1 output on the check rows),
    `stats.json` and `choices.json` (A3 weights) into `models_dir`, next to the checkpoints; `predict.py --weights-dir` and
    `ensemble.load_ensemble` read them."""
    models_dir = Path(models_dir)
    block = load_embedding_blocks(models_dir)
    g1 = dict(g1, dims=block["dims"])
    np.savez(models_dir / "G1_ridge.npz", mu=g1["mu"], sd=g1["sd"], w=g1["w"], b=g1["b"], alpha=g1["alpha"], alpha_index=g1["alpha_index"], lam=g1["lam"],
             crit=g1["crit"], people=g1["people"], cen=g1["centre"], dims=block["dims"], alphas=g1["alphas"], lams=g1["lams"], bb=g1["beat_oof"],
             mstar=g1["m_star"], y=g1["labels"], blocks=np.array(G1_RIDGE_BLOCKS), beat_oof_source=beat_source, version=VERSION)
    p = ensemble.g1_apply(dict(mu=g1["mu"], sd=g1["sd"], w=g1["w"], b=g1["b"]), block["z_te"])
    check = block["check"]
    pd.DataFrame(dict(go=check["go_te"], start=check["start_te"], session=check["session_te"], **{f"p{g}": p[:, g] for g in range(p.shape[1])})
                 ).to_csv(models_dir / "G1_ridge_fit.csv", index=False)
    with open(models_dir / "stats.json", "w") as f:
        json.dump(build_stats(models_dir, g1, a3), f)
    with open(models_dir / "choices.json", "w") as f:
        json.dump({f"a3_{d}": dict(members=v["members"], w=v["weights"], crit=v["mean_abs_error_in_sample"]) for d, v in a3.items()}
                  | dict(g1=dict(alpha=float(g1["alpha"]), lam=[float(x) for x in g1["lam"]]), beat_source=beat_source), f, indent=1)


def member_oof_table(lopo_dir, tag, people=None) -> pd.DataFrame:
    """Out-of-fold predictions of proxy `tag` of the finished outer folds in the format of the stored `l30_*` member files (who, go, seed, rseed,
    start, p, y, cen, k = 1; cen = mean label of the 14 training people of the fold)."""
    frames = []
    for person in people or recipes.ALL_PEOPLE:
        path = Path(lopo_dir) / "folds" / person / f"oof_{tag}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        n, G = z["p"].shape
        seed = np.tile(np.arange(G), n)
        frames.append(pd.DataFrame(dict(who=person, go=np.repeat(z["go"], G), seed=seed, rseed=seed, start=np.repeat(z["start"], G),
                                        p=z["p"].reshape(-1).astype(np.float64), y=np.repeat(z["y"], G), cen=float(z["cen"]), k=1.0)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fit_readouts(models_dir=settings.TRAINED_DIR, lopo_dir=MEMBER_LOPO_DIR, log=echo):
    """The read-outs (G1 ridge, A3 weights) of networks trained on ALL people, as the deployed ones (legacy `final_v8.ridge` and `choose`).

    G1 ridge: in-sample embeddings `<models_dir>/<block>_z.npz` of the 15 people; the beat target of person i is the beat network's
    OUT-OF-FOLD prediction (`<lopo_dir>/l30_RBNdm_dbp.csv`: model without i; mean over seeds, readings -1 / 0 / +1, windows); alpha / lambda by
    leave-one-person-out over the 15 people.  A3 weights (10 / 20 / 30 s): `<lopo_dir>/l30_XSxi[Q]_sbp.csv`, `l30_PSxi[Q]_sbp.csv`
    (out-of-fold predictions of the two SBP map networks, file name with `Q` = 5 readings for 10 s when it exists), simplex grid search.
    Default `lopo_dir` = the stored predictions of the released system (`data/reference_predictions/member_lopo`); `outputs/lopo/lopo_oof` after
    `evaluate.py` (mode lopo).  Writes `G1_ridge.npz`,
    `G1_ridge_fit.csv`, `stats.json`, `choices.json` into `models_dir`."""
    models_dir, lopo_dir = Path(models_dir), Path(lopo_dir)
    block = load_embedding_blocks(models_dir)
    z, subjects, labels = block["z_tr"], block["subjects"], block["labels"]
    people = np.unique(subjects)
    columns = scoring.read_csv_columns(lopo_dir / "l30_RBNdm_dbp.csv")
    keep = np.isin(columns["go"], LOPO_BEAT_READINGS[1:] + (0,))
    beat = np.array([columns["p"][keep & (columns["who"] == p)].mean() for p in people])
    t0 = time.time()
    g1 = ensemble.fit_g1_ridge(z, subjects, labels, beat, float(labels.mean()))
    log(f"[readouts] G1 ridge over {len(people)} people: alpha {g1['alpha']}, lambda per seed {sorted(set(g1['lam'].tolist()))}, "
        f"inner product MAE {g1['crit'][:, g1['alpha_index']].min(1).mean():.3f} ({time.time() - t0:.0f} s)")
    a3 = {}
    for duration in ensemble.DURATIONS_S:
        per_member = []
        readings = ensemble.READINGS_SBP_MAPS_20S_30S
        for tag in LOPO_A3_PROXY[duration]:
            base = tag.replace("_sbp", "")
            five = duration == 10 and (lopo_dir / f"l30_{base}Q_sbp.csv").exists()                      # stored files: 10 s with 5 readings
            readings = ensemble.READINGS_SBP_10S if five else readings
            path = lopo_dir / (f"l30_{base}Q_sbp.csv" if five else f"l30_{base}_sbp.csv")
            per_member.append(scoring.measurement_predictions(scoring.read_csv_columns(path), duration, readings))
        who, y, cen = per_member[0][0], per_member[0][3], per_member[0][4]
        assert all(np.array_equal(m[0], who) and np.array_equal(m[1], per_member[0][1]) for m in per_member)
        weights, criterion, _ = ensemble.choose_a3_weights(np.stack([m[2] for m in per_member], 1), y, cen, who, duration_s=duration)
        a3[duration] = dict(members=list(A3_MEMBERS[duration]), weights=[float(x) for x in weights], mean_abs_error_in_sample=criterion)
        log(f"[readouts] A3 {duration} s: weights {a3[duration]['weights']}, criterion {criterion:.4f}")
    write_readouts(models_dir, g1, a3, beat_source=str(lopo_dir))
    log(f"[readouts] wrote G1_ridge.npz, G1_ridge_fit.csv, stats.json, choices.json to {models_dir}")
    return g1, a3


def write_inner_tables(out_dir, people=None):
    """Write the leave-two-out tables (`inner_RBNdmp_dbp.csv`, ...) and the outer out-of-fold member tables (`lopo_oof/l30_*.csv`) of a run in the
    formats of the stored legacy files; `fit_readouts(models_dir, <out_dir>/lopo_oof)` fits read-outs from them."""
    out_dir = Path(out_dir)
    (out_dir / "lopo_oof").mkdir(exist_ok=True)
    for tag, file in LOPO_PROXY_FILE.items():
        if (out_dir / "pairs" / tag).exists():
            inner_table(out_dir, tag).to_csv(out_dir / file, index=False)
    for tag, file in LOPO_OOF_FILE.items():
        table = member_oof_table(out_dir, tag, people)
        if len(table):
            table.to_csv(out_dir / "lopo_oof" / file, index=False)


