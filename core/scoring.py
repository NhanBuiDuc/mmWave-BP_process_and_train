"""Scoring of radar blood-pressure predictions: the metrics shared by the reports, the leave-one-person-out evaluation and the read-out fits.

Metrics (identical to the official scorers):
  person error = mean over the person's measurements of |q - y|;  MAE = mean of the person errors (every person weighs the same);
  ME = mean of (q - y) over all pooled measurements;  SD = standard deviation (ddof 1) of (q - y), pooled;
  RMSE = sqrt(mean of (q - y)^2) over all pooled measurements (pooled, NOT subject-balanced: every measurement weighs the same);
  "-S" variants = the same with the person `samchen` left out (14 people);
  baseline = training median: for person i the median label of the other people (constant over i's measurements);
  halves = MAE of the mean over the first / last 6 seeds of the batch (columns q_half_a / q_half_b).

Two stored CSV formats are read (detected from the header):
  * product CSV  (version, target, L, seed_batch, subject, start_s, y, q, q_half_a, q_half_b, cen, k, memberN, wN, pN):
    one row per held-out measurement.  The product is rebuilt from its members, q = cen + k * (sum_i w_i p_i - cen)  (checked against the
    stored q), then scored (`score_product_csvs`).
  * member CSV  (who, go, seed, start, p, y, cen, k): raw LOPO output of one network (one row per person x reading x seed x 10-s window).
    `measurement_predictions` turns it into one prediction per measurement (mean over the chosen readings, seeds and the 10-s windows).

Position in the data flow: predictions -> METRICS (this file) -> tables (`report.py`).  Called by `report.py`, `evaluation.py`, `readouts.py`.
EXTENSION POINT (add a metric): add it to `score_predictions`, then a column to `report.py` (`NETWORK_COLUMNS`, `_row`).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from core.recipes import NUM_MEMBERS
from core.utils import progress, say

LEFT_OUT_PERSON = "samchen"                     # the "-S" scores leave this person out (label far above the others)


# ====================================================================================================== reading CSVs
def read_csv_columns(path):
    """CSV -> dict column -> numpy array (float where every non-empty cell parses as float, else str; empty cells become NaN)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    say(f"[read csv] {Path(path).name}: {len(rows)} rows x {len(rows[0]) if rows else 0} columns")
    columns = {}
    for name in rows[0].keys():
        cells = [r[name] for r in rows]
        try:
            columns[name] = np.array([float(c) if c != "" else np.nan for c in cells], float)
        except ValueError:
            columns[name] = np.array(cells, dtype=object)
    return columns


def group_rows(columns, keys):
    """Split a column dict into {key tuple: column dict} (insertion order of first appearance)."""
    labels = list(zip(*[columns[k] for k in keys]))
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(label, []).append(i)
    return {label: {name: values[np.array(rows)] for name, values in columns.items()} for label, rows in groups.items()}


# ====================================================================================================== metrics
def person_means(values, persons):
    """Mean of `values` per person: (sorted unique persons, means)."""
    persons = np.asarray(persons).astype(str)
    names, index = np.unique(persons, return_inverse=True)
    return names, np.bincount(index, weights=values) / np.bincount(index)


def score_predictions(persons, y, q, q_half_a=None, q_half_b=None):
    """MAE / ME / SD (+ -S variants, halves) of the measurement predictions q against the labels y.  See the module docstring."""
    persons, y, q = np.asarray(persons).astype(str), np.asarray(y, float), np.asarray(q, float)
    error = q - y
    names, person_error = person_means(np.abs(error), persons)
    keep = persons != LEFT_OUT_PERSON
    out = dict(n_people=len(names), n_measurements=len(y), mae=float(person_error.mean()), me=float(error.mean()),
               rmse=float(np.sqrt(np.mean(error ** 2))), sd=float(error.std(ddof=1) if len(error) > 1 else np.nan), mae_without_samchen=float(person_error[names != LEFT_OUT_PERSON].mean()),
               me_without_samchen=float(error[keep].mean()), sd_without_samchen=float(error[keep].std(ddof=1)))
    for key, half in zip(("mae_half_a", "mae_half_b"), (q_half_a, q_half_b)):
        out[key] = float(person_means(np.abs(np.asarray(half, float) - y), persons)[1].mean()) if half is not None and np.isfinite(half).all() else float("nan")
    return out


def training_median_baseline(persons, y):
    """MAE of the training-median baseline: person i is predicted by the median label of the other people.  Labels are constant
    within a person (one recording); with several recordings per person the person's mean label is the reference.  -> (MAE over people, MAE without samchen)."""
    persons, y = np.asarray(persons).astype(str), np.asarray(y, float)
    names = np.unique(persons)
    labels = np.array([y[persons == n].mean() for n in names])                 # a person with several recordings (5min + 9points): mean label
    error = np.array([np.abs(np.median(np.delete(labels, i)) - y[persons == n]).mean() for i, n in enumerate(names)])
    return float(error.mean()), float(error[names != LEFT_OUT_PERSON].mean())


# ====================================================================================================== stored product CSVs
def product_from_members(rows):
    """Rebuild q = cen + k * (sum_i w_i p_i - cen) from the member columns (member1/w1/p1, member2/w2/p2, ...) of a product CSV."""
    indices = sorted(int(c[1:]) for c in rows if c.startswith("p") and c[1:].isdigit())
    weighted = sum(rows[f"w{i}"] * rows[f"p{i}"] for i in indices)
    return rows["cen"] + rows["k"] * (weighted - rows["cen"])


def score_product_csvs(paths):
    """Score every (target, L, seed batch) of the product CSVs.  -> list of dicts (metrics + 'rebuild_max_dev' = max |rebuilt q - stored q|)."""
    results = []
    for path in progress(paths, desc="product CSVs", unit="csv", leave=False):
        columns = read_csv_columns(path)
        for (version, target, duration, batch), rows in group_rows(columns, ("version", "target", "L", "seed_batch")).items():
            q_rebuilt = product_from_members(rows)
            persons = rows["subject"]
            result = score_predictions(persons, rows["y"], rows["q"], rows.get("q_half_a"), rows.get("q_half_b"))
            result.update(version=version, target=target, duration_s=int(duration), seed_batch=str(batch),
                          rebuild_max_dev=float(np.abs(q_rebuilt - rows["q"]).max()),
                          rebuilt_mae=score_predictions(persons, rows["y"], q_rebuilt)["mae"])
            result["baseline_mae"], result["baseline_mae_without_samchen"] = training_median_baseline(persons, rows["y"])
            results.append(result)
    return results


def measurement_predictions(member_columns, duration_s, readings, n_seeds=NUM_MEMBERS):
    """Raw member LOPO CSV (columns who, go, seed, start, p, y, cen) -> one prediction per held-out measurement of `duration_s`.

    Per (person, 10-s window start) the mean over the chosen readings and all seeds; a measurement [s, s + L) of L = 10 / 20 / 30 s
    starts at multiples of L inside the recording (the end is the end of its last window: 300 s for a 5-minute step) and averages the L/10 consecutive 10-s windows (legacy `final_v8._meas_oof`).
    Returns (persons, starts, p, y, cen) arrays, one entry per measurement."""
    who, go, start = member_columns["who"].astype(str), member_columns["go"], member_columns["start"]
    keep = np.isin(go, list(readings))
    cells = {}
    for w, s, p, y, c, g, sd in zip(who[keep], start[keep], member_columns["p"][keep], member_columns["y"][keep], member_columns["cen"][keep],
                                    go[keep], member_columns["seed"][keep]):
        cell = cells.setdefault((w, round(float(s), 6)), dict(p=[], y=y, cen=c, go=set(), seed=set()))
        cell["p"].append(p)
        cell["go"].add(g)
        cell["seed"].add(sd)
    for key, cell in cells.items():
        assert len(cell["go"]) == len(readings) and len(cell["seed"]) == n_seeds, f"incomplete window {key}"
    persons, starts, preds, ys, cens = [], [], [], [], []
    last_end = {}                                                       # end of the last window of every person (300 s for a 5-minute step)
    for (w, s) in cells:
        last_end[w] = max(last_end.get(w, 0.0), s + 10.0)
    for (w, s), cell in sorted(cells.items()):
        if not (np.isclose(s % duration_s, 0) and s + duration_s <= last_end[w] + 1e-9):
            continue
        windows = [cells[(w, round(s + off, 6))] for off in range(0, duration_s - 10 + 1, 10)]
        persons.append(w)
        starts.append(s)
        preds.append(np.mean([np.mean(win["p"]) for win in windows]))
        ys.append(cell["y"])
        cens.append(cell["cen"])
    return np.array(persons), np.array(starts), np.array(preds), np.array(ys), np.array(cens)


def format_results(results):
    lines = ["version target   L batch  |   MAE (halves)          | ME / SD       | -S MAE (ME / SD)       | baseline MAE | rebuild dev"]
    for r in results:
        lines.append(f"{r['version']:6s} {r['target']:5s} {r['duration_s']:3d} {r['seed_batch']:6s} | {r['mae']:.3f} ({r['mae_half_a']:.3f} / {r['mae_half_b']:.3f}) | "
                     f"{r['me']:+.2f} / {r['sd']:.2f} | {r['mae_without_samchen']:.3f} ({r['me_without_samchen']:+.2f} / {r['sd_without_samchen']:.2f}) | "
                     f"{r['baseline_mae']:.3f}        | {r['rebuild_max_dev']:.1e}")
    return "\n".join(lines)


