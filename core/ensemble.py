"""Ensemble of the 9 networks: aggregation over readings / windows / seeds, A3 map weights, G1 ridge, beat members, final products.

Deployed v8.2 products (legacy `final_v8.Predictor.predict_features` + `final_v82.Predictor82.predict_features`).  Notation: cen = centre
(mean Omron label of the 15 training people, SBP 112.267 / DBP 74.233), R = readings, nW = windows of 10 s (or 20-s token windows),
G = 12 seeds (members of every network).

    SBP  = cen + 1.1 * (0.85 * A3 + 0.15 * beat_sbp - cen)
    DBP  = cen + 1.3 * (0.4375 * G1 + 0.5625 * beat_dbp - cen)

    A3        = sum_m w_m * mean_{R, nW, G}( map-network m )          two SBP map networks, weights w (stats.json, "a3")
                (readings 0, +-1/2, +-1/4 bin = G5 at 10 s; 0, +-1/2 bin = G3 at 20 / 30 s)
    beat_sbp  = mean_{R5, nW, G} sum_j wbr_j * P(reading, chest candidate j)    chest-candidate TTA of the SBP beat Transformer
                (10 s: SbpBeatTransformer10s on the 10-s windows;  20 / 30 s: SbpBeatTransformer20s on every 20-s window)
    G1        = mean_{nW, G} median_R( ridge_g(concat of the embeddings of the 3 DBP map networks) )     R = all 9 readings
    beat_dbp  = mean_{nW, G} sum_j wbr_j * median_R P(reading, candidate j)       DbpBeatTransformerWasserstein, 9 readings

Inference reads no labels and no dataset: the centre, A3 weights and input standardisations come from `weights/stats.json`
(written by `readouts.write_readouts`), the ridge arrays from `weights/G1_ridge.npz`, the network constants from the checkpoints.

Also here: the fitting functions of the two read-outs that are "trained" on out-of-fold predictions (`fit_g1_ridge`, `choose_a3_weights`),
used by `readouts.py`.

Position in the data flow: model inputs -> networks (`models/`) -> ENSEMBLE (this file: aggregation, A3, G1, products) -> SBP / DBP in mmHg.
Called by `prediction.py` and `evaluation.py` (inference), `readouts.py` (fitting functions).
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from core import feature_extraction as fe
from core import map_inputs
from core.models import NETWORK_CLASSES
from core.models.dbp_transformer import dbp_beat_member_value
from core.models.sbp_transformer import sbp_beat_member_value
from core.recipes import (A3_GRID_STEP, DURATIONS, DURATIONS_S, G1_ALPHAS, G1_RIDGE_PENALTIES, INTERNAL_NAME, MAP_BATCH,
                          recipe_by_internal_name)
from core.utils import progress, say, summary

# ====================================================================================================== constants (one block)
# Every per-branch value is read from `recipes.DURATIONS` (`DURATIONS[d]`); edit recipes.py to change a branch.
# DURATIONS_S = (10, 20, 30): the measurement lengths of the three branches (recipes.py)

# --- final products: value = centre + SHRINK * (sum_i weight_i * member_i - centre), per branch
SBP_SHRINK = {d: DURATIONS[d]["sbp"]["shrink"] for d in DURATIONS_S}
SBP_MAP_SHARE = {d: DURATIONS[d]["sbp"]["map_share"] for d in DURATIONS_S}        # A3 (map networks); the beat member gets the rest
DBP_SHRINK = {d: DURATIONS[d]["dbp"]["shrink"] for d in DURATIONS_S}
DBP_RIDGE_SHARE = {d: DURATIONS[d]["dbp"]["ridge_share"] for d in DURATIONS_S}    # G1 ridge (3 DBP map networks); the beat member gets the rest

# --- readings (reading id = offset code of the sub-bin range grid, see preprocessing.Constants.READING_OFFSET_BINS)
READINGS_ALL = tuple(DURATIONS[10]["readings"]["dbp"])                 # 9 readings: DBP maps, DBP beat member
READINGS_SBP_10S = tuple(DURATIONS[10]["readings"]["sbp_maps"])        # (0, -1, 1, 3, -3): SBP maps at 10 s
READINGS_SBP_MAPS_20S_30S = tuple(DURATIONS[20]["readings"]["sbp_maps"])   # (0, -1, 1): SBP maps at 20 s and 30 s

# --- members
SBP_MAP_MEMBERS = {d: tuple(DURATIONS[d]["sbp_map_members"]) for d in DURATIONS_S}   # A3 members
DBP_MAP_MEMBERS = tuple(DURATIONS[10]["dbp_map_members"])   # concatenated embeddings 384 + 320 + 384 = 1088 -> G1 ridge (same in all branches)
DBP_BEAT_MEMBER = DURATIONS[10]["dbp_beat_member"]
CLASS_OF_INTERNAL = {INTERNAL_NAME[name]: cls for name, cls in NETWORK_CLASSES.items()}    # checkpoint stem -> class (`models.NETWORK_CLASSES`)

# --- fitting grids and the inference chunk are in recipes.py (section 7); the penalty grid is used as an array
G1_RIDGE_PENALTIES = np.array(G1_RIDGE_PENALTIES)


# ====================================================================================================== loading
@dataclass
class Ensemble:
    """All inference-time objects: networks (eval mode), checkpoint statistics, map input constants, ridge arrays, stats.json."""
    networks: dict = field(default_factory=dict)        # internal name -> network (map networks: always CPU)
    checkpoint_stats: dict = field(default_factory=dict)  # internal name -> stats dict / BeatStatistics returned by from_checkpoint
    map_constants: dict = field(default_factory=dict)   # internal name -> map_inputs.MapInputConstants
    ridge: dict = field(default_factory=dict)           # G1_ridge.npz arrays: mu, sd, w (12, 1088), b (12,)
    stats: dict = field(default_factory=dict)           # weights/stats.json
    centre: dict = field(default_factory=dict)          # {"sbp": ..., "dbp": ...}


def decode_array(value):
    """stats.json encoding of an array ({"dtype", "shape", "data"}) -> numpy; anything else unchanged."""
    if isinstance(value, dict) and "data" in value:
        return np.asarray(value["data"], dtype=value["dtype"]).reshape(value["shape"])
    return value


def map_constants_from_json(entry):
    """stats.json "map_input" entry -> `map_inputs.MapInputConstants`."""
    fields = {key: decode_array(value) for key, value in entry.items()}
    fields["search_region"] = tuple(fields["search_region"])
    return map_inputs.MapInputConstants(**fields)


def load_ensemble(weights_dir) -> Ensemble:
    """Load the 9 networks, the input constants and the read-out arrays from `weights_dir` (`weights/` = deployed, or a folder of trained checkpoints)."""
    weights_dir = Path(weights_dir)
    with open(weights_dir / "stats.json") as f:
        stats = json.load(f)
    ensemble = Ensemble(stats=stats, centre=dict(stats["centre"]))
    for name, cls in progress(CLASS_OF_INTERNAL.items(), total=len(CLASS_OF_INTERNAL), desc="load checkpoints", unit="network", leave=False):
        network, checkpoint_stats = cls.from_checkpoint(str(weights_dir / f"{name}.pt"))
        centre = checkpoint_stats.centre if hasattr(checkpoint_stats, "centre") else checkpoint_stats["cen"]
        assert abs(centre - stats["members"][name]["centre"]) < 1e-9, f"{name}: checkpoint centre differs from stats.json"
        ensemble.networks[name], ensemble.checkpoint_stats[name] = network, checkpoint_stats
        if name in stats["map_input"]:
            ensemble.map_constants[name] = map_constants_from_json(stats["map_input"][name])
    ridge = np.load(weights_dir / "G1_ridge.npz", allow_pickle=True)
    ensemble.ridge = {key: np.asarray(ridge[key], np.float64) for key in ("mu", "sd", "w", "b")}
    assert [str(b) for b in ridge["blocks"]] == list(DBP_MAP_MEMBERS) == stats["g1"]["blocks"]
    return ensemble


def a3_weights(ensemble, duration_s):
    """(member names, weights) of the A3 map combination of one branch (stats.json "a3")."""
    entry = ensemble.stats["a3"][str(duration_s)]
    assert tuple(entry["members"]) == SBP_MAP_MEMBERS[duration_s]
    return tuple(entry["members"]), np.asarray(entry["weights"], np.float64)


# ====================================================================================================== running the networks
def map_head_predictions(network, cube):
    """SBP map network on an input cube (n, 14, 9, 40) float32 -> (n, G) mmHg (CPU, chunks of MAP_BATCH rows)."""
    with torch.no_grad():
        chunks = [network.predict_mmhg(torch.as_tensor(cube[i:i + MAP_BATCH])) for i in range(0, len(cube), MAP_BATCH)]
    return np.concatenate(chunks)


def map_embeddings(network, cube):
    """DBP map network on its input cube -> frozen window embeddings (n, G, D) stored as float16 (the training files are float16 and
    the ridge was fitted on them, so the cast is part of the deployed path)."""
    with torch.no_grad():
        chunks = [network.embed(torch.as_tensor(cube[i:i + MAP_BATCH])).numpy() for i in range(0, len(cube), MAP_BATCH)]
    return np.concatenate(chunks).astype(np.float16)


def map_embeddings_and_heads(network, cube):
    """Like `map_embeddings`, plus the network's OWN regression head in mmHg (n, G) (same formula as `network.predict_mmhg`).  The head of a DBP
    map network is not a deployed output (the product uses the G1 ridge on the embeddings); the per-model report shows it for information."""
    embeddings, heads = [], []
    with torch.no_grad():
        for i in range(0, len(cube), MAP_BATCH):
            z = network.embed(torch.as_tensor(cube[i:i + MAP_BATCH]))
            out = network.head(z).numpy() * np.asarray(network.label_std) + np.asarray(network.label_mean)
            embeddings.append(z.numpy())
            heads.append(out[:, :, network.target_column])
    return np.concatenate(embeddings).astype(np.float16), np.concatenate(heads)


def g1_apply(ridge, embeddings):
    """G1 read-out.  embeddings (n, G, 1088) (the 3 blocks concatenated) -> (n, G) mmHg:
    per seed g: ((z_g - mu_g) / sd_g) @ w_g + b_g   (mu, sd: training mean / SD of the standardised features; ridge solution w, b)."""
    z = np.asarray(embeddings).astype(np.float64)
    return np.stack([((z[:, g] - ridge["mu"][g]) / ridge["sd"][g]) @ ridge["w"][g] + ridge["b"][g] for g in range(z.shape[1])], 1)


# EXTENSION POINT (a new network in the final ensemble): run it here, add its member name to `recipes.DURATIONS[d]` and its weight in `combine_sbp` /
# `combine_dbp`; the weights of the A3 / G1 read-outs must then be fitted again (`readouts.py`).
def run_networks(features, duration_s, ensemble, device="cpu", sbp_map_readings=None, with_heads=False):
    """Run the 9 networks on the feature dict of one measurement (`feature_extraction.extract_features`) and aggregate WITHIN each
    network.  Returns a dict of float64 arrays:
        "<A3 member>"        (R, nW, G)   SBP map heads, R = 5 (10 s) / 3 (20, 30 s) readings, nW = duration / 10
        "g1"                 (9, nW, G)   G1 ridge output per reading
        "dbp_beat"           (nW, G)      beat read-out: per candidate the median over the 9 readings, weighted over the candidates
        "sbp_beat"           (5, nW20, G) beat TTA read-out per reading (nW20 = nW at 10 s, nW // 2 20-s token windows at 20 / 30 s)
        "candidates_dbp", "candidates_sbp"   dict(index, fraction, weight) of the chest candidates (diagnostics)
        "head_<DBP map network>"  (9, nW, G)  own regression head of each DBP map network, only with `with_heads=True` (per-model report)
    Map networks run on the CPU; the beat Transformers on `device`.
    sbp_map_readings: readings of the SBP map networks; default = the deployed ones (5 at 10 s, 3 at 20 / 30 s).  Only the leave-one-person-out
    evaluation sets it (the training feature files hold the SBP maps of the readings 0, -1, +1 only)."""
    assert duration_s in DURATIONS_S
    cfg = DURATIONS[duration_s]
    readings_all = tuple(cfg["readings"]["dbp"])
    raw = {}
    n_windows = len(features["start"])
    # ---- SBP map networks (A3 members): chest-anchored crop of the SBP map of every reading -> head -> mmHg
    readings = sbp_map_readings or tuple(cfg["readings"]["sbp_maps"])
    for name in progress(SBP_MAP_MEMBERS[duration_s], desc="SBP map networks", unit="network", leave=False):
        cube, _, _ = map_inputs.sbp_map_input(features, readings, ensemble.map_constants[name])
        raw[name] = map_head_predictions(ensemble.networks[name], cube).reshape(len(readings), n_windows, -1)
        say(f"[{name}] input cube {summary(x=cube)} (readings x windows, channels, bins, cells) -> {summary(head=raw[name])} (R, nW, G) mmHg")
    # ---- DBP map networks -> embeddings -> G1 ridge
    embeddings = []
    for name in progress(cfg["dbp_map_members"], desc="DBP map networks", unit="network", leave=False):
        constants = ensemble.map_constants[name]
        if name == "NXa2n_dbp":
            cube, _, _ = map_inputs.dbp_selector_input(features, readings_all, constants)
        else:
            cube, _, _ = map_inputs.dbp_multistream_input(features, readings_all, constants, name)
        if with_heads:
            z, head = map_embeddings_and_heads(ensemble.networks[name], cube)
            raw[f"head_{name}"] = head.reshape(len(readings_all), n_windows, -1)
            embeddings.append(z)
        else:
            embeddings.append(map_embeddings(ensemble.networks[name], cube))
        say(f"[{name}] input cube {summary(x=cube)} -> embeddings {summary(z=embeddings[-1])}")
    raw["g1"] = g1_apply(ensemble.ridge, np.concatenate(embeddings, -1)).reshape(len(readings_all), n_windows, -1)
    say(f"[G1 ridge] embeddings of 3 networks -> {summary(g1=raw['g1'])} (readings, nW, G) mmHg")
    # ---- DBP beat member: candidates from the 10-s tokens of reading 0, 9 readings, median over readings
    tokens10 = features["tok10"]
    index, fraction, weight, _ = fe.chest_candidates(tokens10[0]["bpl"])
    name = cfg["dbp_beat_member"]
    raw["dbp_beat"] = dbp_beat_member_value(ensemble.networks[name], ensemble.checkpoint_stats[name], tokens10, index, fraction, weight,
                                            readings_all, device)
    say(f"[{name}] beat tokens -> {summary(dbp_beat=raw['dbp_beat'])} (nW, G) mmHg")
    raw["candidates_dbp"] = dict(index=index, fraction=fraction, weight=weight)
    # ---- SBP beat member with chest-candidate TTA: 10-s tokens at 10 s, 20-s tokens at 20 / 30 s
    tokens = tokens10 if cfg["beat_window_s"] == 10 else features["tok20"]
    index, fraction, weight, _ = fe.chest_candidates(tokens[0]["bpl"])
    name = cfg["sbp_beat_member"]
    raw["sbp_beat"] = sbp_beat_member_value(ensemble.networks[name], ensemble.checkpoint_stats[name], tokens, index, fraction, weight,
                                            tuple(cfg["readings"]["sbp_beat"]), device)
    say(f"[{name}] beat tokens -> {summary(sbp_beat=raw['sbp_beat'])} (readings, nW, G) mmHg")
    raw["candidates_sbp"] = dict(index=index, fraction=fraction, weight=weight)
    return {key: (np.asarray(v, np.float64) if isinstance(v, np.ndarray) else v) for key, v in raw.items()}


# ====================================================================================================== one network on its own (standalone evaluation)
# `run_networks` above is the DEPLOYED path of one measurement length (it runs the networks of that length's final ensemble).  The functions below
# run ONE network, independent of any ensemble and of any measurement length, on the 10-s windows (or the 20-s token windows) of a recording; the
# evaluation then averages the windows of every measurement (`evaluation.py`).  The calls are the same as in `run_networks` (same input builders,
# same chunking), so the outputs of a deployed member are identical to the ones of `run_networks` (checked by tests/regression.py).
SBP_BEAT_READINGS = tuple(DURATIONS[10]["readings"]["sbp_beat"])          # (0, -1, 1, 3, -3): the SBP beat networks' own protocol (TTA)
STANDALONE_SBP_MAP_READINGS = (0, -1, 1)        # the training feature files hold the SBP maps of these readings only (see KNOWN_ISSUES)


def load_networks(weights_dir, internal_names) -> Ensemble:
    """Only the networks `internal_names` of a folder of checkpoints (no stats.json, no G1 ridge needed).  Map input constants come from each
    checkpoint's own `loc` (`train.py` writes the same numbers into stats.json).  `centre` holds the centre of every loaded target."""
    weights_dir = Path(weights_dir)
    ensemble = Ensemble()
    for name in internal_names:
        path = weights_dir / f"{name}.pt"
        if not path.exists():
            raise SystemExit(f"no checkpoint {path}: train it first (python train.py with train.models: {recipe_name(name)})")
        network, checkpoint_stats = CLASS_OF_INTERNAL[name].from_checkpoint(str(path))
        ensemble.networks[name], ensemble.checkpoint_stats[name] = network, checkpoint_stats
        centre = checkpoint_stats.centre if hasattr(checkpoint_stats, "centre") else checkpoint_stats["cen"]
        ensemble.centre.setdefault(recipe_by_internal_name(name).target, float(centre))
        if recipe_by_internal_name(name).family != "beat":
            ensemble.map_constants[name] = map_inputs.MapInputConstants.from_checkpoint_loc(torch.load(path, map_location="cpu", weights_only=False)["loc"])
    return ensemble


def recipe_name(internal_name):
    return recipe_by_internal_name(internal_name).name


def load_readouts(weights_dir, ensemble: Ensemble):
    """Add `stats.json` (A3 weights, centres) and the G1 ridge of a folder to `ensemble`; False when the folder has no read-outs (not all nine trained)."""
    weights_dir = Path(weights_dir)
    stats_path = weights_dir / "stats.json"
    if not (stats_path.exists() and stats_path.stat().st_size > 0 and (weights_dir / "G1_ridge.npz").exists()):     # empty file = an interrupted fit
        return False
    try:
        ensemble.stats = json.loads(stats_path.read_text())
    except json.JSONDecodeError:
        return False
    ensemble.centre = dict(ensemble.stats["centre"])
    ridge = np.load(weights_dir / "G1_ridge.npz", allow_pickle=True)
    ensemble.ridge = {key: np.asarray(ridge[key], np.float64) for key in ("mu", "sd", "w", "b")}
    assert [str(b) for b in ridge["blocks"]] == list(DBP_MAP_MEMBERS) == ensemble.stats["g1"]["blocks"]
    return True


def run_network(name, features, ensemble, device="cpu", readings=None):
    """One network (internal name) on the windows of `features` (layout of `feature_extraction.extract_features`, any number of windows).  Returns
    a dict of float arrays (the keys depend on the family):
        SBP map network    "out" (R, nW, G)   own head in mmHg for each reading of `readings` (default STANDALONE_SBP_MAP_READINGS)
        DBP map network    "head" (9, nW, G)  own regression head in mmHg (all 9 readings);   "z" (9, nW, G, D) float16 frozen embeddings (G1 ridge input)
        DBP beat network   "out" (nW, G)      chest-candidate read-out, median over the 9 readings (deployed protocol)
        SBP beat network   "out" (5, nW, G)   chest-candidate read-out per reading (SBP_BEAT readings); 10-s network on the 10-s tokens (nW windows),
                                              20-s network on the 20-s tokens (nW20 windows)"""
    recipe = recipe_by_internal_name(name)
    n_windows = len(features["start"])
    if recipe.family == "sbp_map":
        readings = tuple(readings or STANDALONE_SBP_MAP_READINGS)
        cube, _, _ = map_inputs.sbp_map_input(features, readings, ensemble.map_constants[name])
        out = map_head_predictions(ensemble.networks[name], cube).reshape(len(readings), n_windows, -1)
        say(f"[{name}] input cube {summary(x=cube)} (readings x windows, channels, bins, cells) -> {summary(head=out)} (R, nW, G) mmHg")
        return dict(out=np.asarray(out, np.float64))
    if recipe.family == "dbp_map":
        constants = ensemble.map_constants[name]
        if name == "NXa2n_dbp":
            cube, _, _ = map_inputs.dbp_selector_input(features, READINGS_ALL, constants)
        else:
            cube, _, _ = map_inputs.dbp_multistream_input(features, READINGS_ALL, constants, name)
        z, head = map_embeddings_and_heads(ensemble.networks[name], cube)
        say(f"[{name}] input cube {summary(x=cube)} -> embeddings {summary(z=z)}, own head {summary(head=head)}")
        return dict(head=np.asarray(head.reshape(len(READINGS_ALL), n_windows, -1), np.float64), z=z.reshape(len(READINGS_ALL), n_windows, *z.shape[1:]))
    if name == DBP_BEAT_MEMBER:
        tokens = features["tok10"]
        index, fraction, weight, _ = fe.chest_candidates(tokens[0]["bpl"])
        out = dbp_beat_member_value(ensemble.networks[name], ensemble.checkpoint_stats[name], tokens, index, fraction, weight, READINGS_ALL, device)
        return dict(out=np.asarray(out, np.float64))
    tokens = features["tok10"] if recipe.window_seconds == 10 else features["tok20"]
    index, fraction, weight, _ = fe.chest_candidates(tokens[0]["bpl"])
    out = sbp_beat_member_value(ensemble.networks[name], ensemble.checkpoint_stats[name], tokens, index, fraction, weight, SBP_BEAT_READINGS, device)
    return dict(out=np.asarray(out, np.float64))


def g1_from_embeddings(ensemble, z_by_network):
    """G1 read-out from the stored embeddings of the three DBP map networks (`run_network` key "z", each (9, nW, G, D)) -> (9, nW, G) mmHg."""
    z = np.concatenate([z_by_network[name] for name in DBP_MAP_MEMBERS], -1)             # (9, nW, G, 1088)
    n_readings, n_windows = z.shape[:2]
    return g1_apply(ensemble.ridge, z.reshape(n_readings * n_windows, *z.shape[2:])).reshape(n_readings, n_windows, -1)


# ====================================================================================================== member values and products
def member_values(raw, duration_s, ensemble):
    """Aggregate every network's output to ONE number (mmHg) per member:
        A3 = sum_m w_m mean_R(map m) averaged over windows and seeds;   sbp_beat = mean over everything;
        g1 = mean over windows and seeds of the median over the 9 readings;   dbp_beat = mean over windows and seeds."""
    names, weights = a3_weights(ensemble, duration_s)
    values = {name: float(raw[name].mean()) for name in names}
    values["A3"] = float(sum(w * raw[name].mean(0) for w, name in zip(weights, names)).mean())      # mean over R first: (nW, G)
    values["sbp_beat"] = float(raw["sbp_beat"].mean())
    values["g1"] = float(np.median(raw["g1"], 0).mean())
    values["dbp_beat"] = float(raw["dbp_beat"].mean())
    return values


def member_values_by_seed(raw, duration_s, ensemble):
    """Same aggregation as `member_values` but the seed axis is kept: every value is an array (G,) (mean over readings / windows only).
    Used by the leave-one-person-out evaluation to score the two seed halves (mean over seeds = `member_values` up to rounding)."""
    names, weights = a3_weights(ensemble, duration_s)
    values = {"A3": sum(w * raw[name].mean(0) for w, name in zip(weights, names)).mean(0)}            # (R, nW, G) -> (nW, G) -> (G,)
    values["sbp_beat"] = raw["sbp_beat"].mean((0, 1))
    values["g1"] = np.median(raw["g1"], 0).mean(0)
    values["dbp_beat"] = raw["dbp_beat"].mean(0)
    return values


def combine_sbp(centre, a3, beat, duration_s):
    """SBP = cen + 1.1 * (0.85 * A3 + 0.15 * beat - cen)   (constants of the branch `duration_s`, recipes.DURATIONS)."""
    share = SBP_MAP_SHARE[duration_s]
    return float(centre + SBP_SHRINK[duration_s] * (share * a3 + (1.0 - share) * beat - centre))


def combine_dbp(centre, g1, beat, duration_s):
    """DBP = cen + 1.3 * (0.4375 * G1 + 0.5625 * beat - cen)   (constants of the branch `duration_s`, recipes.DURATIONS)."""
    share = DBP_RIDGE_SHARE[duration_s]
    return float(centre + DBP_SHRINK[duration_s] * (share * g1 + (1.0 - share) * beat - centre))


def combine_products(raw, duration_s, ensemble):
    """-> dict(sbp, dbp, members) for one measurement.  The shrinkage towards the centre (k > 1 expands, see KNOWN_ISSUES) and the
    weights are the LOPO-chosen constants above."""
    members = member_values(raw, duration_s, ensemble)
    sbp = combine_sbp(ensemble.centre["sbp"], members["A3"], members["sbp_beat"], duration_s)
    dbp = combine_dbp(ensemble.centre["dbp"], members["g1"], members["dbp_beat"], duration_s)
    return dict(sbp=sbp, dbp=dbp, members=members, duration_s=duration_s)


# ====================================================================================================== fitting of the read-outs
def weight_grid(n_members, step=A3_GRID_STEP):
    """All weight vectors on the simplex with spacing `step`: (n_points, n_members), rows sum to 1 (legacy `final_v8._grid`; the row
    order is the tie-break order)."""
    n = int(round(1 / step))
    points = [c for c in itertools.product(range(n + 1), repeat=n_members - 1) if sum(c) <= n]
    return np.array([list(c) + [n - sum(c)] for c in points], float) / n


def choose_a3_weights(member_predictions, labels, centres, persons, shrink=None, step=A3_GRID_STEP, hand=None, duration_s=10):
    """Weights of the A3 combination from out-of-fold predictions (legacy `final_v8.choose_a3` / `final_v82.choose_a3_g5`).

    member_predictions (n, M): leave-one-person-out prediction of each map network for n measurements (mean over seeds, readings and
    10-s windows of the measurement); labels (n,) the person's Omron label; centres (n,) the fold centre (mean label of the other
    people); persons (n,) person id.  For every grid weight w the criterion is
        mean over people of mean over the person's measurements of | c + shrink * (sum_m w_m p_m - c) - y |
    and the weights with the lowest criterion win; ties (|difference| <= 1e-12) go to the weights closest (L1) to `hand`
    (default equal weights).  shrink: default = the SBP shrink of the branch `duration_s` (recipes.DURATIONS).
    Returns (weights (M,), criterion at the weights, criterion of every grid point)."""
    shrink = SBP_SHRINK[duration_s] if shrink is None else shrink
    p = np.asarray(member_predictions, float)
    n_members = p.shape[1]
    hand = np.full(n_members, 1.0 / n_members) if hand is None else np.asarray(hand, float)
    grid = weight_grid(n_members, step)
    c, y = np.asarray(centres, float), np.asarray(labels, float)
    q = c[:, None] + shrink * (p @ grid.T - c[:, None])                                  # (n, n_grid)
    _, person_index = np.unique(np.asarray(persons).astype(str), return_inverse=True)
    counts = np.bincount(person_index)
    person_error = np.stack([np.bincount(person_index, weights=np.abs(q[:, j] - y)) / counts for j in range(q.shape[1])], 1)   # (P, n_grid)
    error = person_error.mean(0)
    candidates = np.nonzero(error <= error.min() + 1e-12)[0]
    best = candidates[np.argmin(np.abs(grid[candidates] - hand).sum(1))]
    return grid[best], float(error[best]), error


def fit_g1_ridge(embeddings, subjects, labels, beat_oof, centre, alphas=G1_ALPHAS, penalties=G1_RIDGE_PENALTIES,
                 shrink=None, ridge_share=None):
    """Fit the G1 ridge read-out (legacy `final_v8.ridge_g1`).

    embeddings (N, G, D) in-sample window embeddings of the training people (D = 1088, the 3 DBP blocks concatenated); subjects (N,)
    person id per row; labels (P,) DBP label of each person and beat_oof (P,) the beat member's out-of-fold DBP prediction of each person
    (mean over seeds, readings -1 / 0 / +1 and windows), both aligned with `np.unique(subjects)`; centre = mean DBP label.
    The ridge is trained to complete the beat member inside the product  q = c + k (W m + (1 - W) b - c)  (k = shrink, W = ridge_share):
        m*  = c + ((y - c) - k (1 - W) (b - c)) / (k W)          the value the ridge output should have for a perfect product
        t_a = (1 - a) y + a m*                                   regression target, a in `alphas`
    Per seed g: standardise the features, ridge with penalty lam * n.  The inner leave-one-person-out loop (Gram matrix by
    subtraction) scores every (a, lam) with the PRODUCT error |c + k (W m_hat + (1 - W) b - c) - y| (mean over the people); alpha is
    chosen once (mean over seeds of the minimum over lam), lam per seed; then refit on all people.
    Returns dict(mu (G, D), sd (G, D), w (G, D), b (G,), alpha, lam (G,), crit (G, A, L), people, centre, ...)."""
    from scipy.linalg import cho_factor, cho_solve
    shrink = DBP_SHRINK[10] if shrink is None else shrink                  # one ridge for the three branches: the constants of the 10-s branch
    ridge_share = DBP_RIDGE_SHARE[10] if ridge_share is None else ridge_share      # (equal in all branches, recipes.DURATIONS)
    z_train = np.asarray(embeddings).astype(np.float64)
    subjects = np.asarray(subjects).astype(str)
    people = np.unique(subjects)
    y_people = np.asarray(labels, float)
    b_people = np.asarray(beat_oof, float)
    assert len(people) == len(y_people) == len(b_people)
    penalties = np.asarray(penalties, float)
    alphas = np.asarray(alphas, float)
    m_star = centre + ((y_people - centre) - shrink * (1 - ridge_share) * (b_people - centre)) / (shrink * ridge_share)
    person_of_row = np.searchsorted(people, subjects)
    targets = np.stack([(1 - a) * y_people + a * (m_star if a > 0 else 0) for a in alphas], 1)       # (P, A)
    row_targets = targets[person_of_row]                                                             # (N, A)
    n_seeds = z_train.shape[1]
    criterion = np.zeros((n_seeds, len(alphas), len(penalties)))
    means, sds = [], []
    for g in range(n_seeds):
        x = z_train[:, g]
        mean, sd = x.mean(0), x.std(0) + 1e-6
        x = (x - mean) / sd
        means.append(mean)
        sds.append(sd)
        gram, x_sum, xy = x.T @ x, x.sum(0), x.T @ row_targets
        for j, person in enumerate(people):
            held = person_of_row == j
            x_held = x[held]
            n_rest = int((~held).sum())
            gram_rest = gram - x_held.T @ x_held                                                     # Gram of the other people
            sum_rest = x_sum - x_held.sum(0)
            target_mean = (row_targets.sum(0) - row_targets[held].sum(0)) / n_rest                    # (A,) mean target of the others
            rhs = xy - x_held.T @ row_targets[held] - sum_rest[:, None] * target_mean[None]           # centred normal equations
            x_held_mean = x_held.mean(0)
            for li, penalty in enumerate(penalties):
                factor = cho_factor(gram_rest + penalty * n_rest * np.eye(gram_rest.shape[0]), lower=False, check_finite=False)
                weights = cho_solve(factor, rhs, check_finite=False)
                m_hat = target_mean + x_held_mean @ weights                                          # (A,)
                criterion[g, :, li] += np.abs(centre + shrink * (ridge_share * m_hat + (1 - ridge_share) * b_people[j] - centre)
                                              - y_people[j]) / len(people)
    alpha_index = int(np.argmin(criterion.min(2).mean(0)))
    weights_out, bias_out, lam_index = [], [], []
    for g in range(n_seeds):
        li = int(np.argmin(criterion[g, alpha_index]))
        x = (z_train[:, g] - means[g]) / sds[g]
        t = row_targets[:, alpha_index]
        n = len(t)
        factor = cho_factor(x.T @ x + penalties[li] * n * np.eye(x.shape[1]), lower=False, check_finite=False)
        weights_out.append(cho_solve(factor, x.T @ t - t.mean() * x.sum(0), check_finite=False))
        bias_out.append(t.mean())
        lam_index.append(li)
    return dict(mu=np.stack(means), sd=np.stack(sds), w=np.stack(weights_out), b=np.array(bias_out), alpha=float(alphas[alpha_index]),
                alpha_index=alpha_index, lam=penalties[lam_index], crit=criterion, people=people, centre=float(centre),
                alphas=alphas, lams=penalties, beat_oof=b_people, m_star=m_star, labels=y_people)
