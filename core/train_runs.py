"""The two training runs of `train.py`: `train_all` (all recordings) and `train_split` (train people only, test people held out of everything).

Where it sits in the data flow:  features -> networks (`training.train_network`) [-> proxy networks (`lopo.train_proxy`) -> read-outs
(`readouts.py`)] -> checkpoints in `paths.models` or `split.output/models` -> `evaluation.py` / `predict.py`.

Inputs  : `config.yaml` blocks `train`, `split`, `models` (through `settings`), feature files, Omron labels.
Outputs : checkpoints with `.fp.json` fingerprints, and (all nine networks) `G1_ridge.npz`, `stats.json`, `choices.json`; `split_people.json`.
EXTENSION POINT (change the test people): `split.test_people` in `config.yaml`; the rule that decides who trains is `split_people` below.
"""
from __future__ import annotations

import json
from pathlib import Path

from core import dataset as ds
from core import loop_features, preprocessing, settings
from core.lopo import train_proxy
from core.readouts import MEMBER_LOPO_DIR, fit_fold_readouts, fit_readouts
from core.recipes import LOPO_A3_PROXY, LOPO_PROXIES, NUM_MEMBERS, RANGE_FFT_CHUNK_FRAMES, RECIPES, TRAINING_ORDER, VERSION
from core.training import resolve_device, train_or_reuse
from core.utils import echo, fingerprint_path, fingerprint_problems, file_sha256, progress, write_fingerprint


# ====================================================================================================================== preparation before a training
def ensure_features(log=echo):
    """Make the feature files that are missing (`process.auto: true`, the default): every recording of `data.roots` without a feature file is processed
    here, as `python process.py` would do it, so that `python train.py` works on a fresh machine and after new sessions were added.  A recording whose
    adc_data.bin is incomplete is skipped with a warning.  `process.auto: false` only reports what is missing."""
    if settings.DEMO:
        return
    store = ds.open_store()
    have = set(store.sessions())
    missing = [r for r in settings.recordings() if r.name not in have]
    if missing and settings.PROCESS["auto"]:
        cfg = settings.PROCESS
        log(f"[prepare] {len(missing)} recording(s) have no feature file: running the data processing now (set process.auto: false to stop this): "
            f"{', '.join(r.name for r in missing[:5])}{' ...' if len(missing) > 5 else ''}")
        preprocessing.process_recordings(missing, settings.FEATURES_DIR, cfg["device"], cfg["threads"], False, None, RANGE_FFT_CHUNK_FRAMES)
    elif missing:
        log(f"[prepare] {len(missing)} recording(s) have no feature file and process.auto is false: they are not used ({', '.join(r.name for r in missing[:5])} ...)")
    loop_features.process_recordings([r for r in settings.recordings() if r.name in set(ds.open_store().sessions())], settings.FEATURES_DIR, settings.PROCESS["threads"], None)


def check_split(store, labels, train_people, test_people, names):
    """Stop BEFORE a long training when the split cannot work: no test person has a feature file (nothing could be evaluated; some missing = warning), no
    train person, or too few train people for the nested read-outs (all nine networks need at least two)."""
    have = {labels.loc[s].subject for s in store.sessions() if s in labels.index}
    silent = [p for p in test_people if p not in have]
    if len(silent) == len(test_people):
        raise SystemExit(f"none of the test people {silent} has a feature file, so nothing could be evaluated after the training.  Run python process.py "
                         f"(their recordings may be incomplete: check the warnings) or change split.test_people.")
    if silent:
        echo(f"[check] WARNING: test people {silent} have no feature file: they are not scored (the others are)")
    need = 2 if set(names) == set(TRAINING_ORDER) else 1
    if len(train_people) < need:
        raise SystemExit(f"only {len(train_people)} train people have features ({train_people}); {need} are needed" + (" for the A3 / G1 read-outs" if need == 2 else ""))


# ====================================================================================================================== all recordings
def train_all(names, device="cpu", n_seeds=NUM_MEMBERS, out_dir=None, recipe_changes=None, log=echo, seed0=0, overwrite=False):
    """`split.enabled: false`: the networks `names` (readable names of `recipes.RECIPES`) on ALL recordings of all people -> `out_dir`
    (default `paths.models`: TRAINED checkpoints).  When all nine networks were trained, the read-outs follow (`fit_readouts`), so that the
    folder is complete and `predict.py` can use it (`predict.weights_source: trained`).  recipe_changes: the `demo: true` sizes (no read-outs).
    A finished checkpoint with the same fingerprint is reused unless `overwrite`; a stale one is refused (`train_or_reuse`).
    There is no independent test set in this mode: nothing is evaluated."""
    out_dir = Path(out_dir or settings.TRAINED_DIR)
    ensure_features(log)
    store, labels = ds.open_store(), ds.read_labels()
    bar = progress(list(names), desc="networks", unit="network")
    for name in bar:
        bar.set_postfix_str(name)
        train_or_reuse(name, out_dir, store, labels, None, device, seed0, n_seeds, overwrite, log, recipe_changes)
    if set(names) == set(TRAINING_ORDER) and not recipe_changes:
        fit_readouts(out_dir, MEMBER_LOPO_DIR, log)


# ====================================================================================================================== train / test split
# `split:` of config.yaml.  The test people are held out of EVERY model that is fitted:
#   * the networks are trained on the train people only (`models/`); a distillation network also trains its 30-s teacher inside the train people;
#   * the read-outs (G1 ridge, A3 weights; only when ALL nine networks are trained) are fitted inside the train people exactly like an outer LOPO
#     fold: the proxy networks of the nested fit are trained without the test people AND without one train person i, and predict i (`train_proxy`,
#     files `pairs/<proxy>/<i>.npz`);
#   * the test people are only predicted and scored (`evaluation.py`).
# Folder `split.output` (TRAINED checkpoints):  models/ (checkpoints with `.fp.json` fingerprints, G1_ridge.npz, stats.json, ...), pairs/<proxy>/<i>.npz,
# predictions/ (stored network outputs of the test recordings), reports (`test_report_*`, `predictions.csv`), split_people.json (information only).
SPLIT_KEY = "__test__"          # value of the `other` column of the proxy tables of the split (the "outer fold" is the whole test set)
MANIFEST = "split_people.json"


def split_folder() -> Path:
    return settings.SPLIT_DIR


def split_people(labels, store=None) -> tuple:
    """(train people, test people, unused people) of the split: `split.test_people` of config.yaml; `split.train_people` is `rest` (every other
    subject of `labels`) or a list (the others are not used at all).  A person is a SUBJECT: all recordings of a subject (5min and 9points) go to
    the same side.  store: only people with at least one feature file count as train people (a person whose recordings were all skipped by
    process.py cannot be trained on)."""
    test = list(settings.TEST_PEOPLE)
    everybody = set(labels.subject)
    listed = list(test) + ([] if settings.TRAIN_PEOPLE == "rest" else list(settings.TRAIN_PEOPLE))
    unknown = [p for p in listed if p not in everybody]
    if unknown:
        raise SystemExit(f"split.test_people / split.train_people name people that are not in the labels: {unknown}; the people are {sorted(everybody)}")
    train = sorted(everybody - set(test)) if settings.TRAIN_PEOPLE == "rest" else sorted(settings.TRAIN_PEOPLE)
    if store is not None:
        have = {labels.loc[s].subject for s in store.sessions() if s in labels.index}
        train = [p for p in train if p in have]
    return train, test, sorted(everybody - set(train) - set(test))


def split_train_labels(labels, train_people) -> dict:
    """One label per training person (mean of the person's recordings), per target: the training median of the baseline is taken over these."""
    return {t: labels[labels.subject.isin(train_people)].groupby("subject")[t].mean().to_numpy() for t in ("sbp", "dbp")}


def readouts_fingerprint(models, out, train_people, holdout, n_seeds, seed0) -> dict:
    """What the read-outs of a split folder (G1 ridge, A3 weights in `stats.json`) were fitted from: the nine checkpoints and every proxy file."""
    proxies = {f"{tag}/{p.name}": file_sha256(p) for tag, _, _ in LOPO_PROXIES for p in sorted((out / "pairs" / tag).glob("*.npz"))
               if ".tmp" not in p.name and p.stem in train_people}
    return dict(version=VERSION, networks={r.internal_name: file_sha256(models / f"{r.internal_name}.pt") for r in RECIPES.values()}, proxies=proxies,
                train_people=train_people, held_out=holdout, num_members=n_seeds, seed0=seed0, a3_proxies=LOPO_A3_PROXY)


def train_split(device="cpu", n_seeds=NUM_MEMBERS, names=None, seed0=0, overwrite=False, log=echo) -> dict:
    """Training of the split mode.  names: readable names of the networks to train (default all nine).
    * a subset: ONLY those networks (and the 30-s teacher of a distillation network) are trained, with the configured train people, `seed0` and
      `n_seeds` members; no proxy network, no A3 / G1 fit.
    * all nine: the networks, then the nested read-outs (A3 weights, G1 ridge) fitted inside the train people.
    A checkpoint / proxy file with the same fingerprint is reused unless `overwrite`; a stale one stops the run (`refuse_if_stale`).
    Returns dict(names, readouts (bool), train_people, test_people)."""
    names = list(names or TRAINING_ORDER)
    out = split_folder()
    models = out / "models"
    ensure_features(log)
    store, labels = ds.open_store(), ds.read_labels()
    train_people, test_people, unused = split_people(labels, store)
    check_split(store, labels, train_people, test_people, names)
    holdout = sorted(set(test_people) | set(unused))                 # everybody the networks must not see
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).write_text(json.dumps(dict(train_people=train_people, test_people=test_people, unused_people=unused), indent=1))
    have = set(store.sessions())
    by_side = {side: [r.name for r in settings.recordings() if labels.loc[r.name].subject in people and r.name in have]
               for side, people in (("train", train_people), ("test", test_people))}
    log(f"[split] train people {train_people}; test people {test_people}" + (f"; not used {unused}" if unused else ""))
    log(f"[split] recordings with features: {len(by_side['train'])} train, {len(by_side['test'])} test (the test recordings are never read by a training)")
    dev = resolve_device(str(device))
    for name in progress(names, desc="split networks", unit="network"):
        train_or_reuse(name, models, store, labels, holdout, dev, seed0, n_seeds, overwrite, log, with_check=RECIPES[name].family == "dbp_map")  # check rows: G1 embeddings
    if set(names) != set(TRAINING_ORDER):
        log(f"[split] {len(names)} of {len(TRAINING_ORDER)} networks trained: the A3 / G1 read-outs and the final ensemble need all nine (train.models: all); "
            f"no proxy network was trained")
        return dict(names=names, readouts=False, train_people=train_people, test_people=test_people)
    store.cache_blocks = True
    for tag, _, _ in LOPO_PROXIES:
        for person in progress(train_people, desc=f"proxy {tag}", unit="person"):
            train_proxy(holdout + [person], [person], tag, n_seeds, device, out, store, labels, log, seed0, overwrite)
    fp = readouts_fingerprint(models, out, train_people, holdout, n_seeds, seed0)
    stats = models / "stats.json"
    if not overwrite and not fingerprint_problems(stats, fp):
        log("[split] read-outs reused (fingerprint of the networks and proxy files matches)")
    else:
        fingerprint_path(stats).unlink(missing_ok=True)
        fit_fold_readouts(models, SPLIT_KEY, out, n_seeds, log, held_out=holdout, train_people=train_people)
        write_fingerprint(stats, fp)
    return dict(names=names, readouts=True, train_people=train_people, test_people=test_people)
