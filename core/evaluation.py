"""Evaluation drivers of `evaluate.py` (and the automatic evaluation at the end of `train.py`):  split | lopo | per-model | from-csv.  The metrics are in
`scoring.py`, the tables in `report.py`.

    split      the test people of the train / test split, from the TRAINED checkpoints in `split.output/models` (never retrains): every architecture
               on its own (standalone), at every measurement length it supports, and the final ensemble when all nine networks and the read-outs exist
    lopo       leave-one-person-out by RETRAINING (GPU, hours): every person is held out in turn; writes `lopo_<target>_L<d>.csv` and `lopo_metrics.json`
    per-model  error of every individual network (and member) from the finished LOPO run: `per_model_metrics.*`
    from-csv   the report of the last split evaluation rebuilt from its `predictions.csv` (no network is run)

Data flow of one split evaluation
    test recordings (all recordings of the test people from BOTH data roots that have a feature file: 5min and every 9points position)
      -> `window_grid`: the 10-s windows and 20-s token windows that really exist in the recording (nothing is assumed about its length)
      -> `session_outputs`: per recording and network, the raw output of every window (`ensemble.run_network`), stored in `<split.output>/predictions/`
         together with a fingerprint (checkpoint sha256, recording, feature file, device, window counts); a stored output that does not match is recomputed
      -> `measurement_rows`: the measurements of 10 / 20 / 30 s (start = multiple of the length, windows consecutive, none crossing the end of the
         recording) and, for every measurement, the value of every member of every network, the read-outs and the final ensemble
      -> `report.test_report`: tables per measurement length.
The measurements of a length are the same for every network of a report.

Called by `evaluate.py` (all four modes) and by `train.py` (`split_evaluation` after the training of a split).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from core import dataset as ds
from core import ensemble, lopo, readouts, recipes, report, scoring, settings, train_runs
from core.recipes import (DURATIONS, DURATIONS_S, LOPO_PROXIES, NUM_MEMBERS, RECIPES, TRAINING_ORDER, VERSION,
                          recipe_by_internal_name)
from core.training import resolve_device
from core.utils import echo, file_identity, file_sha256, fingerprint_path, fingerprint_problems, progress, say, write_fingerprint

PRODUCT_COLUMNS = ["version", "target", "L", "seed_batch", "scorer", "spec", "subject", "start_s", "end_s", "y", "q", "q_half_a", "q_half_b", "n_seeds",
                   "cen", "k", "member1", "w1", "p1", "member2", "w2", "p2"]


# ====================================================================================================================== choices of the config
def model_names(value) -> list:
    """`train.models` / `evaluate.models` (`all`, one name, a list) -> readable names in training order."""
    wanted = list(TRAINING_ORDER) if value == "all" else ([value] if isinstance(value, str) else list(value))
    return [n for n in TRAINING_ORDER if n in wanted]


# EXTENSION POINT (add a measurement duration): the lengths come from `recipes.DURATIONS`; `measurement_windows` below cuts the measurements and
# `measurement_rows` combines them with the ensemble of that length.
def duration_list(value) -> tuple:
    """`evaluate.duration` / `predict.duration` (`all` or 10 / 20 / 30) -> tuple of measurement lengths."""
    return tuple(DURATIONS_S) if value == "all" else (int(value),)


def native_durations(names) -> tuple:
    """Measurement lengths of the native-input evaluation of the networks `names`: the input window of each network (10 or 20 s) or all three for the
    nine networks."""
    if set(names) == set(TRAINING_ORDER):
        return tuple(DURATIONS_S)
    return tuple(sorted({RECIPES[n].window_seconds for n in names}))


# ====================================================================================================================== recordings and windows
@dataclass
class Eval:
    """What an evaluation needs besides the recording: the loaded networks, where the stored outputs live and how they are fingerprinted."""
    store: ds.FeatureStore
    ens: ensemble.Ensemble
    models_dir: Path
    cache_dir: Path
    device: str
    overwrite: bool
    internals: list
    checkpoint_sha: dict = field(default_factory=dict)
    checkpoint_fp: dict = field(default_factory=dict)
    stale: list = field(default_factory=list)


def eligible_recordings(labels, store, people):
    """(recordings to evaluate, [(name, reason)] of the ones that cannot): every recording of `people` (all data roots) that has a feature file."""
    have = set(store.sessions())
    used, skipped = [], []
    for rec in settings.recordings():
        if rec.name not in labels.index or labels.loc[rec.name].subject not in people:
            continue
        if rec.name in have:
            used.append(rec)
        else:
            skipped.append((rec.name, "no feature file (run process.py; an incomplete adc_data.bin is skipped there)"))
    return used, skipped


def window_grid(store, session):
    """(starts of the 10-s windows, starts of the 20-s token windows) that exist in the feature file of `session`: windows start at multiples of 10 s and end
    before the recording ends, so the number of windows follows the real length (24 for a 240-s 9points step, 30 for a 300-s 5min step)."""
    def grid(key):
        starts = store.get(session, key)
        return np.asarray(starts)[np.isclose(np.asarray(starts) % ds.CHECK_STEP_S, 0)]
    return grid("start_s/0"), grid("tok20/0/start")


def measurement_windows(starts10, starts20, duration):
    """Measurements of `duration` s in a recording: start = m * duration, the duration / 10 consecutive 10-s windows must exist (so a measurement never
    reaches beyond the end of the recording); for 20 / 30 s also the 20-s token windows of the deployed beat protocol (`recipes.DURATIONS[...]["beat_windows"]`
    windows starting every 10 s).  -> list of dict(start_s, w10 (window indices), w20 (token-window indices or None))."""
    at10 = {round(float(s), 3): i for i, s in enumerate(starts10)}
    at20 = {round(float(s), 3): i for i, s in enumerate(starts20)}
    out = []
    for m in range(int(len(starts10) // (duration // 10)) + 1):
        start = m * duration
        w10 = [at10.get(round(start + 10.0 * j, 3)) for j in range(duration // 10)]
        w20 = [at20.get(round(start + 10.0 * j, 3)) for j in range(DURATIONS[duration]["beat_windows"])] if duration >= 20 else None
        if any(i is None for i in w10) or (w20 is not None and any(i is None for i in w20)):
            continue
        out.append(dict(start_s=float(start), w10=w10, w20=w20))
    return out


# ====================================================================================================================== network outputs (stored, fingerprinted)
def members_of(network) -> int:
    """Number of members of a loaded network (the beat Transformers call it `n_members`, the map CNNs `num_members`)."""
    return network.n_members if hasattr(network, "n_members") else network.num_members


def output_fingerprint(ev: Eval, internal, session, grid) -> dict:
    recipe = recipe_by_internal_name(internal)
    return dict(version=VERSION, kind="network-outputs", network=recipe.name, internal=internal, recording=session,
                checkpoint_sha256=ev.checkpoint_sha[internal], training_fingerprint=ev.checkpoint_fp.get(internal),
                feature_file=file_identity(ev.store.path(session)), device=str(ev.device).split(":")[0], num_members=members_of(ev.ens.networks[internal]),
                input_s=recipe.window_seconds, n_windows_10s=len(grid[0]), n_windows_20s=len(grid[1]),
                readings=dict(sbp_map=list(ensemble.STANDALONE_SBP_MAP_READINGS), sbp_beat=list(ensemble.SBP_BEAT_READINGS), dbp=list(ensemble.READINGS_ALL)))


def session_outputs(ev: Eval, session, grid) -> dict:
    """{internal name: {key: array}} of the networks `ev.internals` for one recording: from `<cache_dir>/<internal>/<session>.npz` when its fingerprint
    matches, else computed (the feature file is read only then) and stored."""
    outs, features = {}, None
    for internal in ev.internals:
        path = ev.cache_dir / internal / f"{session}.npz"
        fp = output_fingerprint(ev, internal, session, grid)
        problems = fingerprint_problems(path, dict(fp, sha256=file_sha256(path))) if path.exists() else ["no stored output"]
        if not problems and not ev.overwrite:
            z = np.load(path)
            outs[internal] = {k: z[k] for k in z.files}
            continue
        if path.exists() and not ev.overwrite:
            ev.stale.append(f"{internal}/{session}: {problems[0]}")
        if features is None:
            features = ds.store_features(ev.store, session)
        outs[internal] = ensemble.run_network(internal, features, ev.ens, ev.device)
        path.parent.mkdir(parents=True, exist_ok=True)
        fingerprint_path(path).unlink(missing_ok=True)
        np.savez(str(path) + ".tmp.npz", **outs[internal])
        Path(str(path) + ".tmp.npz").replace(path)
        write_fingerprint(path, dict(fp, sha256=file_sha256(path)))
    return outs


def network_value(spec, outs, window):
    """(G,) value of one network for one measurement: the window values of the measurement averaged as described in `report.py` (components)."""
    o = outs[spec["internal"]]
    recipe = recipe_by_internal_name(spec["internal"])
    w10, w20 = window["w10"], window["w20"]
    if recipe.family == "sbp_map":
        return o["out"][:, w10].mean((0, 1))
    if recipe.family == "dbp_map":
        return np.median(o["head"][:, w10], 0).mean(0)
    if recipe.target == "dbp":
        return o["out"][w10].mean(0)
    return o["out"][:, w20 if recipe.window_seconds == 20 else w10].mean((0, 1))


def measurement_rows(info, label, outs, grid, durations, names, ev: Eval, final, train_labels=None) -> list:
    """Rows (see `report.py`) of one recording: for every length in `durations` and every measurement the member values of the networks `names`
    (those the length supports), and with `final` the A3 / G1 read-outs and the final ensemble computed by the deployed code (`ensemble`):
    `member_values_by_seed` and `combine_products`, per window slice exactly as the deployed inference aggregates windows."""
    rows = []
    g1 = None
    if final:
        g1 = ensemble.g1_from_embeddings(ev.ens, {n: outs[n]["z"] for n in ensemble.DBP_MAP_MEMBERS})            # (9, nW, G)
    for duration in durations:
        specs = [s for s in report.network_specs(duration) if s["supported"] and s["name"] in names]
        cfg = DURATIONS[duration]
        for window in measurement_windows(*grid, duration):
            for target in ("sbp", "dbp"):
                components = {s["key"]: network_value(s, outs, window) for s in specs if s["target"] == target}
                row = dict(target=target, duration_s=duration, subject=info["subject"], recording=info["recording"], root=info["root"], position=info["position"],
                           start_s=window["start_s"], end_s=window["start_s"] + duration, y=float(label[target]),
                           cen=float(ev.ens.centre[target]) if target in ev.ens.centre else float("nan"),
                           train_median=None if train_labels is None else float(np.median(train_labels[target])), components=components, q=None)
                if final:
                    w10 = window["w10"]
                    a3_names, _ = ensemble.a3_weights(ev.ens, duration)
                    beat_windows = w10 if cfg["beat_window_s"] == 10 else window["w20"]
                    part = {n: outs[n]["out"][:, w10] for n in a3_names}
                    part.update(g1=g1[:, w10], dbp_beat=outs[cfg["dbp_beat_member"]]["out"][w10], sbp_beat=outs[cfg["sbp_beat_member"]]["out"][:, beat_windows])
                    by_seed = ensemble.member_values_by_seed(part, duration, ev.ens)
                    product = ensemble.combine_products(part, duration, ev.ens)
                    first, second, shrink, share = (("A3", "sbp_beat", ensemble.SBP_SHRINK[duration], ensemble.SBP_MAP_SHARE[duration]) if target == "sbp"
                                                    else ("g1", "dbp_beat", ensemble.DBP_SHRINK[duration], ensemble.DBP_RIDGE_SHARE[duration]))
                    q = row["cen"] + shrink * (share * by_seed[first] + (1 - share) * by_seed[second] - row["cen"])           # (G,) one product per member
                    assert abs(q.mean() - product[target]) < 1e-6, (target, q.mean(), product[target])
                    half = len(q) // 2
                    row["components"][first] = by_seed[first]                                  # A3 / g1 (the beat parts are the beat networks' own components)
                    row.update(q=float(q.mean()), final_members=q, n_seeds=len(q), q_half_a=float(q[:half].mean()) if half else float("nan"),
                               q_half_b=float(q[half:].mean()) if half else float("nan"),
                               members={("G1" if first == "g1" else first): float(by_seed[first].mean()), second: float(by_seed[second].mean())})
                if not components and not final:
                    continue
                row.setdefault("n_seeds", len(next(iter(row["components"].values()))))
                rows.append(row)
    return rows


def rows_of_recordings(ev: Eval, recordings, labels, durations, names, final, train_labels=None, log=say) -> list:
    """`measurement_rows` of every recording (with the stored network outputs of `session_outputs`)."""
    rows = []
    for rec in progress(recordings, desc="recordings", unit="recording"):
        grid = window_grid(ev.store, rec.name)
        outs = session_outputs(ev, rec.name, grid)
        info = dict(subject=labels.loc[rec.name].subject, recording=rec.name, root=rec.folder.parent.name,
                    position=rec.name.split("__")[1] if "__" in rec.name else "")
        new = measurement_rows(info, labels.loc[rec.name], outs, grid, durations, names, ev, final, train_labels)
        log(f"[evaluate] {rec.name}: {len(grid[0])} windows of 10 s ({len(grid[0]) * 10} s), measurements "
            + ", ".join(f"{d} s: {len({r['start_s'] for r in new if r['duration_s'] == d})}" for d in durations))
        rows += new
    return rows


# ====================================================================================================================== loading the checkpoints of a split
def checkpoint_problems(models_dir, names, train_people, holdout) -> list:
    """Why the checkpoints of `names` in `models_dir` cannot be used for an INDEPENDENT test of the current split: missing file, no fingerprint, a file that
    changed after training, another train / held-out list, another input length.  [] = usable."""
    bad = []
    for name in names:
        r = RECIPES[name]
        path = Path(models_dir) / f"{r.internal_name}.pt"
        if not path.exists():
            bad.append(f"{name}: no checkpoint {path} (train it: python train.py with train.models: {name})")
            continue
        stored_path = fingerprint_path(path)
        if not stored_path.exists():
            bad.append(f"{name}: {path.name} has no fingerprint, so it cannot be shown that the test people were excluded from its training")
            continue
        fp = json.loads(stored_path.read_text())
        if fp.get("sha256") != file_sha256(path):
            bad.append(f"{name}: {path.name} changed after it was trained (sha256 differs from its fingerprint)")
        if fp.get("train_people") != train_people or sorted(fp.get("held_out", [])) != holdout:
            bad.append(f"{name}: trained on {fp.get('train_people')} with {fp.get('held_out')} held out, but the config says train {train_people}, held out {holdout}")
        if fp.get("input_s") != settings.MODELS[name]["input_s"] or fp.get("teacher_s") != settings.MODELS[name].get("teacher_s"):
            bad.append(f"{name}: trained with input {fp.get('input_s')} s / teacher {fp.get('teacher_s')} s, config says {settings.MODELS[name]}")
    return bad


def load_split_ensemble(models_dir, names, device, train_people, holdout, with_final):
    """(Eval pieces) the networks of `names` from `models_dir` after `checkpoint_problems`; with `with_final` also the read-outs (they must have been
    fitted from exactly these checkpoints).  -> (ensemble, final_ok, note)."""
    problems = checkpoint_problems(models_dir, names, train_people, holdout)
    if problems:
        raise SystemExit("the checkpoints cannot be evaluated on the current split:\n  - " + "\n  - ".join(problems))
    internals = [RECIPES[n].internal_name for n in names]
    ens = ensemble.load_networks(models_dir, internals)
    if not with_final:
        return ens, False, ""
    if not ensemble.load_readouts(models_dir, ens):
        return ens, False, "final ensemble NOT evaluated: no A3 / G1 read-outs in the folder (they need all nine networks: train.models: all)"
    stored = Path(models_dir) / "stats.json"
    fp = json.loads(fingerprint_path(stored).read_text()) if fingerprint_path(stored).exists() else {}
    wrong = [n for n in internals if fp.get("networks", {}).get(n) != file_sha256(Path(models_dir) / f"{n}.pt")]
    if wrong or fp.get("train_people") != train_people:
        raise SystemExit(f"the A3 / G1 read-outs in {models_dir} were not fitted from these checkpoints / train people (stale: {wrong or 'train people'}); "
                         f"run python train.py with train.models: all")
    return ens, True, ""


def make_eval(ens, models_dir, cache_dir, device, overwrite, store) -> Eval:
    """`Eval` of loaded networks (sha256 and training fingerprint of every checkpoint recorded for the cache fingerprints)."""
    ev = Eval(store, ens, Path(models_dir), Path(cache_dir), str(device), overwrite, list(ens.networks))
    for internal in ev.internals:
        path = ev.models_dir / f"{internal}.pt"
        ev.checkpoint_sha[internal] = file_sha256(path)
        stored = fingerprint_path(path)
        ev.checkpoint_fp[internal] = json.loads(stored.read_text()) if stored.exists() else None
    return ev


# ====================================================================================================================== split evaluation
def report_stem(names) -> str:
    """File stem of the reports / predictions of a set of networks: the nine networks `test_report`, otherwise `test_report_<names>`."""
    return "test_report" if set(names) == set(TRAINING_ORDER) else "test_report_" + "+".join(names)


def split_evaluation(models="all", duration="all", device="cpu", people="all", per_member=True, per_person=True, overwrite=False, log=echo):
    """Test report of the finished split (no retraining).  models: `all` (every architecture, A3 / G1, final ensemble) or names (those networks only);
    duration: `all` or 10 / 20 / 30 (a list of lengths is accepted).  Returns the report dict."""
    if not settings.SPLIT_ENABLED:
        raise SystemExit("split.enabled is false: all recordings were used for training, so there is no independent test set.  "
                         "Set split.enabled: true (and train) to evaluate.")
    out = train_runs.split_folder()
    names = model_names(models)
    durations = tuple(duration) if isinstance(duration, (list, tuple)) else duration_list(duration)
    labels, store = ds.read_labels(), ds.open_store()
    train_people, test_people, unused = train_runs.split_people(labels, store)
    holdout = sorted(set(test_people) | set(unused))
    chosen_people = test_people if people == "all" else list(people)
    outside = [p for p in chosen_people if p not in test_people]
    if outside:
        raise SystemExit(f"evaluate.people {outside} are not test people ({test_people}); only test people can be scored independently")
    dev = resolve_device(str(device))
    all_nine = set(names) == set(TRAINING_ORDER)
    ens, final, note = load_split_ensemble(out / "models", names, dev, train_people, holdout, all_nine)
    ev = make_eval(ens, out / "models", out / "predictions", dev, overwrite, store)
    recordings, skipped = eligible_recordings(labels, store, chosen_people)
    if not recordings:
        raise SystemExit(f"no test recording of {chosen_people} has a feature file in {store.directory}: run python process.py first")
    n_members = {recipe_by_internal_name(i).name: members_of(ens.networks[i]) for i in ev.internals}
    log(f"[evaluate] TRAINED split checkpoints {out / 'models'}; train people {train_people}; test people {chosen_people}; members per network {sorted(set(n_members.values()))}; "
        f"measurement lengths {list(durations)} s; device {dev}")
    log("[evaluate] test recordings used: " + ", ".join(f"{r.name} ({r.folder.parent.name})" for r in recordings))
    for name, reason in skipped:
        log(f"[evaluate] test recording NOT used: {name}: {reason}")
    if note:
        log(f"[evaluate] {note}")
    train_labels = train_runs.split_train_labels(labels, train_people)
    rows = rows_of_recordings(ev, recordings, labels, durations, names, final, train_labels)
    if ev.stale:
        log(f"[evaluate] {len(ev.stale)} stored network output(s) did not match the current checkpoints / features and were recomputed, e.g. {ev.stale[0]}")
    if not rows and any(s["supported"] and s["name"] in names for d in durations for s in report.network_specs(d)):
        raise SystemExit("no measurement of the requested length fits in the test recordings")
    table = report.test_report(rows, train_labels, durations=durations, model=None if final else names)
    stem = report_stem(names)
    paths = report.save_report(table, out, stem)
    report.save_predictions(rows, out / (stem.replace("test_report", "predictions") + ".csv"))
    log(report.format_report(table, per_member=per_member, per_person=per_person))
    log("saved " + ", ".join(str(p) for p in paths + [out / (stem.replace("test_report", "predictions") + ".csv")]))
    return table


def report_from_csv(models="all", duration="all", people="all", per_member=True, per_person=True, log=echo):
    """`evaluate.mode: from-csv`: the report rebuilt from the stored `predictions.csv` of the last split evaluation (no checkpoint, no feature, no network)."""
    out = train_runs.split_folder()
    names = model_names(models)
    path = out / (report_stem(names).replace("test_report", "predictions") + ".csv")
    if not path.exists():
        raise SystemExit(f"{path} does not exist: run evaluate.py with evaluate.mode: split first")
    durations = duration_list(duration)
    rows = [r for r in report.load_predictions(path) if r["duration_s"] in durations and (people == "all" or r["subject"] in people)]
    if not rows:
        raise SystemExit(f"{path} holds no measurement for durations {durations} and people {people}")
    final = set(names) == set(TRAINING_ORDER) and any(r["q"] is not None for r in rows)
    table = report.test_report(rows, None, durations=durations, model=None if final else names)
    log(f"[evaluate] report rebuilt from {path} ({len(rows)} rows); no network was run")
    log(report.format_report(table, per_member=per_member, per_person=per_person))
    return table


# ====================================================================================================================== leave-one-person-out
def predict_held_out(fold, person, durations=DURATIONS_S, device="cpu", labels=None, store=None, overwrite=False, cache_dir=None):
    """Rows of the held-out `person` with the networks and read-outs of the LOPO fold folder `fold` (written by `lopo.train_fold` +
    `readouts.fit_fold_readouts`): EVERY recording of the person that has a feature file (5min and 9points), every measurement of 10 / 20 / 30 s that
    fits in it, the member values of the nine networks, the A3 / G1 read-outs and the final ensemble.  Network outputs are stored in `<fold>/predictions`
    with a fingerprint (`session_outputs`)."""
    labels = labels if labels is not None else ds.read_labels()
    store = store or ds.open_store()
    ens = ensemble.load_networks(fold, [r.internal_name for r in RECIPES.values()])
    if not ensemble.load_readouts(fold, ens):
        raise SystemExit(f"{fold} has no read-outs (stats.json, G1_ridge.npz): run the fold's read-out fit first")
    ev = make_eval(ens, fold, Path(cache_dir or Path(fold) / "predictions"), device, overwrite, store)
    recordings, _ = eligible_recordings(labels, store, [person])
    assert recordings, f"no feature file of {person}"
    return rows_of_recordings(ev, recordings, labels, durations, list(TRAINING_ORDER), True, None, say)


def run_lopo(out_dir=None, people=None, n_seeds=NUM_MEMBERS, device="cpu", durations=DURATIONS_S, train_missing=True, log=echo):
    """The whole leave-one-person-out evaluation (sequential): outer folds, leave-two-out proxy pairs, nested read-outs, held-out predictions.
    Everything that is on disk is reused.  Returns the rows of `predict_held_out` for all `people`."""
    out_dir = Path(out_dir or settings.LOPO_DIR)
    people = list(people or recipes.ALL_PEOPLE)
    if train_missing:
        for person in people:
            lopo.train_fold(person, n_seeds, device, out_dir, log)
        for tag, _, _ in LOPO_PROXIES:
            lopo.train_pair_batch(tag, people, n_seeds, device, out_dir, log)
    rows = []
    labels, store = ds.read_labels(), ds.open_store()
    for person in people:
        fold = out_dir / "folds" / person
        readouts.fit_fold_readouts(fold, person, out_dir, n_seeds, log)
        rows.extend(predict_held_out(fold, person, durations, device, labels, store))
    readouts.write_inner_tables(out_dir, people)
    return rows


def write_product_csv(path, rows, target, duration):
    """One product CSV (stored format of `data/reference_predictions/v8.2_*_L*.csv`) from the rows of `predict_held_out`."""
    k, share = ((ensemble.SBP_SHRINK[duration], ensemble.SBP_MAP_SHARE[duration]) if target == "sbp"
                else (ensemble.DBP_SHRINK[duration], ensemble.DBP_RIDGE_SHARE[duration]))
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(PRODUCT_COLUMNS)
        for r in rows:
            (first, p1), (second, p2) = r["members"].items()
            spec = f"k={k};{first}:{share},{second}:{1 - share}"
            writer.writerow(["retrained", target, duration, "0-11", "evaluation.run_lopo", spec, r["subject"], r["start_s"], r["end_s"], r["y"], r["q"],
                             r["q_half_a"], r["q_half_b"], r["n_seeds"], r["cen"], k, first, share, p1, second, 1 - share, p2])


def lopo_evaluation(people=None, n_seeds=NUM_MEMBERS, device="cpu", durations=DURATIONS_S, train_missing=True):
    """Leave-one-person-out evaluation by RETRAINING (GPU, hours), the legacy method (see `lopo.py`).

    For every held-out person p of the 15 (or of `people`):
      1. `lopo.train_fold`: the nine networks (12 seeds) on the other 14 people;
      2. leave-two-out proxy networks for every pair {p, i} (13 people) -> nested read-outs of the fold (`readouts.fit_fold_readouts`:
         `ensemble.fit_g1_ridge`, `ensemble.choose_a3_weights`);
      3. `predict_held_out`: every measurement of 10 / 20 / 30 s of every recording of p with the fold's networks and read-outs.
    Writes `lopo_<target>_L<duration>.csv` (the format of `data/reference_predictions/v8.2_*_L*.csv`), `lopo_metrics.json` and prints the metrics
    table.  Finished networks / pairs on disk (`paths.lopo/folds`, `paths.lopo/pairs`) are reused."""
    output_dir = settings.LOPO_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = run_lopo(output_dir, people, n_seeds, device, tuple(durations), train_missing)
    paths = []
    for target in ("sbp", "dbp"):
        for duration in durations:
            selected = [r for r in rows if r["target"] == target and r["duration_s"] == duration]
            if selected:
                paths.append(output_dir / f"lopo_{target}_L{duration}.csv")
                write_product_csv(paths[-1], selected, target, duration)
    results = scoring.score_product_csvs(paths)
    echo(scoring.format_results(results))
    with open(output_dir / "lopo_metrics.json", "w") as f:
        json.dump(results, f, indent=1)
    return rows


def per_model_report(models="all", duration="all", device="cpu", per_member=False, per_person=False, overwrite=False):
    """Error of every network from the finished LOPO run (rows by inference from `folds/<person>/`, network outputs stored in each fold): tables printed
    and saved."""
    lopo = settings.LOPO_DIR
    folds = lopo / "folds"
    people = sorted(p.name for p in folds.iterdir() if (p / "DONE").exists()) if folds.exists() else []
    if not people:
        raise SystemExit(f"no finished leave-one-person-out folds in {folds}: run evaluate.py with mode lopo first")
    durations = duration_list(duration)
    labels, store = ds.read_labels(), ds.open_store()
    rows = []
    for person in progress(people, desc="held-out people", unit="person"):
        rows += predict_held_out(folds / person, person, durations, device, labels, store, overwrite)
    names = model_names(models)
    table = report.test_report(rows, None, 1.0, durations, None if set(names) == set(TRAINING_ORDER) else names)
    echo(report.format_report(table, per_member, per_person))
    paths = report.save_report(table, lopo, "per_model_metrics", markdown=False)
    echo(compare_with_lopo_metrics(table, lopo))
    echo("saved " + ", ".join(str(p) for p in paths))
    return table


def compare_with_lopo_metrics(table, lopo):
    """Check that the final-ensemble rows reproduce `lopo_metrics.json` (the numbers of the ensemble run)."""
    path = Path(lopo) / "lopo_metrics.json"
    if not path.exists():
        return f"(no {path.name} to compare with)"
    stored = {(m["target"], m["duration_s"]): m["mae"] for m in json.load(open(path))}
    lines = ["final ensemble vs lopo_metrics.json (MAE):"]
    for r in table["products"]:
        old = stored.get((r["target"], r["duration_s"]))
        if old is not None:
            lines.append(f"  {r['target']} {r['duration_s']} s: report {r['mae']:.3f}  stored {old:.3f}  deviation {abs(r['mae'] - old):.1e}")
    return "\n".join(lines)
