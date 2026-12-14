"""Evaluation of the radar blood-pressure products.  Modes (`evaluate.mode` of config.yaml, or one flag):
        python evaluate.py --per-model [--model <readable name>] [--duration 10|20|30] [--per-member] [--per-person] [--json F] [--csv F]
        python evaluate.py --split                    (test report of the train / test split, see `train.py`)
    --per-model: error of every individual network (and of its 12 members) from the finished LOPO run: tables + `outputs/lopo/per_model_metrics.*`
    (`report_models.py`).  --split: the same tables for the test people of `split:` (`outputs/split/test_report.*`).  Both need no retraining.

(a) --from-csv  (seconds, CPU, no GPU):  recompute the reported MAE / ME / SD from STORED out-of-fold (leave-one-person-out) predictions.
        python evaluate.py --from-csv data/reference_predictions/v8.2_*_L*.csv
    Accepts two CSV formats (detected from the header):
      * product CSV  (version, target, L, seed_batch, subject, start_s, y, q, q_half_a, q_half_b, cen, k, memberN, wN, pN):
        one row per held-out measurement.  The product is rebuilt from its members, q = cen + k * (sum_i w_i p_i - cen)  (the
        "per-measurement ensemble"; checked against the stored q), then scored.
      * member CSV  (who, go, seed, start, p, y, cen, k): raw LOPO output of one network (one row per person x reading x seed x 10-s
        window).  It is turned into one prediction per measurement (mean over the chosen readings, seeds and the 10-s windows of the
        measurement, `measurement_predictions`) and scored as  q = cen + shrink * (p - cen)  (--duration, --readings, --shrink).

    Metrics (identical to the official scorers and to handover/06 compute_metrics.py):
      person error = mean over the person's measurements of |q - y|;  MAE = mean of the 15 person errors (every person weighs the same);
      ME = mean of (q - y) over all pooled measurements;  SD = standard deviation (ddof 1) of (q - y), pooled;
      "-S" variants = the same with the person `samchen` left out (14 people);
      baseline = training median: for person i the median label of the other people (constant over i's measurements);
      halves = MAE of the mean over the first / last 6 seeds of the batch (columns q_half_a / q_half_b).

(b) --lopo  (GPU, hours; NOT run by the tests):  leave-one-person-out evaluation by RETRAINING, see `lopo_evaluation` and `train.py`.  Trains the
    networks of every fold and the leave-two-out proxy networks, fits the nested read-outs, predicts all measurements of the held-out person
    and writes product CSVs that mode (a) can score, plus the metrics table.
        python evaluate.py --lopo --data-root <5min folder> --output-dir outputs/lopo [--people bao phat ...] [--seeds 12] [--device cuda:3] [--no-train]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import settings
from utils import add_flags, configure, echo, progress, say

HERE = Path(__file__).resolve().parent
LEFT_OUT_PERSON = "samchen"                     # the "-S" scores leave this person out (label far above the others)
HALF_COLUMNS = ("q_half_a", "q_half_b")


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
               sd=float(error.std(ddof=1)), mae_without_samchen=float(person_error[names != LEFT_OUT_PERSON].mean()),
               me_without_samchen=float(error[keep].mean()), sd_without_samchen=float(error[keep].std(ddof=1)))
    for key, half in zip(("mae_half_a", "mae_half_b"), (q_half_a, q_half_b)):
        out[key] = float(person_means(np.abs(np.asarray(half, float) - y), persons)[1].mean()) if half is not None and np.isfinite(half).all() else float("nan")
    return out


def training_median_baseline(persons, y):
    """MAE of the training-median baseline: person i is predicted by the median label of the other people.  Labels are constant
    within a person.  -> (MAE over people, MAE without samchen)."""
    persons, y = np.asarray(persons).astype(str), np.asarray(y, float)
    names, first = np.unique(persons, return_index=True)
    labels = y[first]
    assert all(np.ptp(y[persons == n]) == 0 for n in names), "label must be constant within a person"
    error = np.array([abs(np.median(np.delete(labels, i)) - labels[i]) for i in range(len(names))])
    return float(error.mean()), float(error[names != LEFT_OUT_PERSON].mean())


# ====================================================================================================== mode (a): from CSV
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


def measurement_predictions(member_columns, duration_s, readings, n_seeds=12):
    """Raw member LOPO CSV (columns who, go, seed, start, p, y, cen) -> one prediction per held-out measurement of `duration_s`.

    Per (person, 10-s window start) the mean over the chosen readings and all seeds; a measurement [s, s + L) of L = 10 / 20 / 30 s
    starts at multiples of L inside the 5-minute step and averages the L/10 consecutive 10-s windows (legacy `final_v8._meas_oof`).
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
    last_end = {}                                                       # end of the last window of each person (300 s for a 5-minute step)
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


def score_member_csv(path, duration_s, readings, shrink):
    """Score one raw member LOPO CSV as q = cen + shrink * (p - cen) per measurement."""
    persons, _, p, y, cen = measurement_predictions(read_csv_columns(path), duration_s, readings)
    result = score_predictions(persons, y, cen + shrink * (p - cen))
    result["baseline_mae"], result["baseline_mae_without_samchen"] = training_median_baseline(persons, y)
    return result


def format_results(results):
    lines = ["version target   L batch  |   MAE (halves)          | ME / SD       | -S MAE (ME / SD)       | baseline MAE | rebuild dev"]
    for r in results:
        lines.append(f"{r['version']:6s} {r['target']:5s} {r['duration_s']:3d} {r['seed_batch']:6s} | {r['mae']:.3f} ({r['mae_half_a']:.3f} / {r['mae_half_b']:.3f}) | "
                     f"{r['me']:+.2f} / {r['sd']:.2f} | {r['mae_without_samchen']:.3f} ({r['me_without_samchen']:+.2f} / {r['sd_without_samchen']:.2f}) | "
                     f"{r['baseline_mae']:.3f}        | {r['rebuild_max_dev']:.1e}")
    return "\n".join(lines)


def from_csv_mode(args):
    first = read_csv_columns(args.from_csv[0])
    if "q" in first and "subject" in first:
        results = score_product_csvs(args.from_csv)
        print(format_results(results))
    else:
        assert {"who", "go", "seed", "p"} <= set(first), "unknown CSV format (need a product CSV or a member LOPO CSV)"
        results = []
        for path in progress(args.from_csv, desc="member CSVs", unit="csv", leave=False):
            duration = int(args.duration) if str(args.duration).isdigit() else 10
            r = score_member_csv(path, duration, tuple(args.readings), args.shrink)
            results.append(r)
            echo(f"{Path(path).name}: L {args.duration or 10} s, readings {args.readings}, shrink {args.shrink}:  MAE {r['mae']:.3f}  ME {r['me']:+.2f}  "
                  f"SD {r['sd']:.2f}  -S MAE {r['mae_without_samchen']:.3f}  baseline {r['baseline_mae']:.3f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)
    return results


# ====================================================================================================== mode (b): LOPO by retraining
PRODUCT_COLUMNS = ["version", "target", "L", "seed_batch", "scorer", "spec", "subject", "start_s", "end_s", "y", "q", "q_half_a", "q_half_b", "n_seeds",
                   "cen", "k", "member1", "w1", "p1", "member2", "w2", "p2"]


def write_product_csv(path, rows, target, duration):
    """One product CSV (stored format of `data/reference_predictions/v8.2_*_L*.csv`) from the rows of `train.predict_held_out`."""
    import ensemble                                         # noqa: PLC0415
    k, share = ((ensemble.SBP_SHRINK[duration], ensemble.SBP_MAP_SHARE[duration]) if target == "sbp"
                else (ensemble.DBP_SHRINK[duration], ensemble.DBP_RIDGE_SHARE[duration]))
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(PRODUCT_COLUMNS)
        for r in rows:
            (first, p1), (second, p2) = r["members"].items()
            spec = f"k={k};{first}:{share},{second}:{1 - share}"
            writer.writerow(["retrained", target, duration, "0-11", "train.run_lopo", spec, r["subject"], r["start_s"], r["start_s"] + duration, r["y"], r["q"],
                             r["q_half_a"], r["q_half_b"], r["n_seeds"], r["cen"], k, first, share, p1, second, 1 - share, p2])


def lopo_evaluation(data_root, output_dir, people=None, n_seeds=12, device="cuda:3", durations=(10, 20, 30), train_missing=True, features=None):
    """Leave-one-person-out evaluation by RETRAINING (GPU, hours), the legacy method (see the section "leave-one-person-out" of `train.py`).

    For every held-out person p of the 15 (or of `people`):
      1. `train.train_fold`: the nine networks (12 seeds) on the other 14 people;
      2. leave-two-out proxy networks for every pair {p, i} (13 people) -> nested read-outs of the fold (`train.fit_fold_readouts`:
         `ensemble.fit_g1_ridge`, `ensemble.choose_a3_weights`);
      3. `train.predict_held_out`: all 30 / 15 / 10 measurements of 10 / 20 / 30 s with the fold's networks and read-outs.
    Writes `lopo_<target>_L<duration>.csv` (the format of `data/reference_predictions/v8.2_*_L*.csv`, scored by `--from-csv`), `lopo_metrics.json`
    and prints the metrics table.  Finished networks / pairs on disk (`output_dir/folds`, `output_dir/pairs`) are reused: with train_missing=False
    only the read-outs and the predictions are computed (CPU for the maps; the beat networks run on `device`)."""
    import train                                           # noqa: PLC0415  (only this mode needs the training code)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = train.run_lopo(data_root, output_dir, people, n_seeds, device, features, tuple(durations), train_missing)
    paths = []
    for target in ("sbp", "dbp"):
        for duration in durations:
            selected = [r for r in rows if r["target"] == target and r["duration_s"] == duration]
            if selected:
                paths.append(output_dir / f"lopo_{target}_L{duration}.csv")
                write_product_csv(paths[-1], selected, target, duration)
    results = score_product_csvs(paths)
    echo(format_results(results))
    with open(output_dir / "lopo_metrics.json", "w") as f:
        json.dump(results, f, indent=1)
    return rows


# ====================================================================================================== per-model report and split report
def per_model_mode(args):
    """`--per-model`: error of every network from the finished LOPO run (rows by inference from `folds/<person>/`, cached in `per_model/`)."""
    import report_models                                    # noqa: PLC0415
    import train                                            # noqa: PLC0415  (runs the networks of the folds on the held-out people)

    lopo = Path(args.output_dir or settings.path_of("lopo"))
    people = args.people or sorted(p.name for p in (lopo / "folds").iterdir() if (p / "DONE").exists())
    durations = tuple(settings.durations()) if args.duration == "all" else (int(args.duration),)
    model = None if args.model == "all" else args.model
    rows = train.held_out_rows({p: lopo / "folds" / p for p in people}, people, lopo / "per_model", "rows_", args.data_root, tuple(settings.durations()),
                               args.device, args.features)
    report = report_models.test_report(rows, None, args.shrink, durations, model)
    person_table = report_models.model_person_rows(rows, model, durations, args.shrink) if model else None
    echo(report_models.format_report(report, args.per_member, args.per_person, person_table))
    paths = []
    if model is None and len(durations) == len(settings.durations()):
        paths = report_models.save_report(report, lopo, "per_model_metrics", markdown=False)
        echo(compare_with_lopo_metrics(report, lopo))
    if args.json:
        report_models.write_json(report, args.json)
        paths.append(args.json)
    if args.csv:
        report_models.write_csv(report, args.csv)
        paths.append(args.csv)
    if paths:
        echo("saved " + ", ".join(str(p) for p in paths))
    return report


def compare_with_lopo_metrics(report, lopo):
    """Check that the final-product rows reproduce `lopo_metrics.json` (the numbers of the ensemble run)."""
    path = Path(lopo) / "lopo_metrics.json"
    if not path.exists():
        return f"(no {path.name} to compare with)"
    stored = {(m["target"], m["duration_s"]): m["mae"] for m in json.load(open(path))}
    lines = ["final product vs lopo_metrics.json (MAE):"]
    for r in report["products"]:
        old = stored.get((r["target"], r["duration_s"]))
        if old is not None:
            lines.append(f"  {r['target']} {r['duration_s']} s: report {r['mae']:.3f}  stored {old:.3f}  deviation {abs(r['mae'] - old):.1e}")
    return "\n".join(lines)


def split_mode(args):
    """`--split`: recompute the test report of the train / test split from the files of `split.output` (no training)."""
    import train                                            # noqa: PLC0415
    durations = tuple(settings.durations()) if args.duration == "all" else (int(args.duration),)
    model = None if args.model == "all" else args.model
    return train.split_report(args.data_root, args.device, args.features, model=model, durations=durations,
                              per_member=args.per_member, per_person=args.per_person)


# ====================================================================================================== CLI
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    cfg = settings.load()["evaluate"]                      # defaults: `evaluate:` of config.yaml
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--from-csv", nargs="+", metavar="CSV", help="score stored out-of-fold predictions (product or member CSVs)")
    mode.add_argument("--lopo", action="store_true", help="leave-one-person-out by retraining (GPU, hours)")
    mode.add_argument("--per-model", action="store_true", help="error of every individual network from the finished LOPO run (no retraining)")
    mode.add_argument("--split", action="store_true", help="test report of the train / test split from `split.output` (no retraining)")
    ap.add_argument("--model", default=cfg.get("models", "all"), help="(--per-model, --split) one readable network or all")
    ap.add_argument("--per-member", action=argparse.BooleanOptionalAction, default=cfg.get("per_member", True), help="also print member metrics")
    ap.add_argument("--per-person", action=argparse.BooleanOptionalAction, default=cfg.get("per_person", True), help="also print per-person metrics")
    ap.add_argument("--json", help="(--from-csv, --per-model) also write the metrics to this JSON file")
    ap.add_argument("--csv", help="(--per-model) also write the table to this CSV file")
    ap.add_argument("--duration", default=cfg.get("duration", "all"), choices=("all", "10", "20", "30"), help="measurement length(s); "
                    "(--from-csv, member CSV) measurement length (default 10)")
    ap.add_argument("--readings", type=int, nargs="+", default=[0, -1, 1, 3, -3], help="(--from-csv, member CSV) readings averaged")
    ap.add_argument("--shrink", type=float, default=1.0, help="(--from-csv, member CSV) q = cen + shrink * (p - cen)")
    ap.add_argument("--data-root", help="(--lopo) folder with the 5-minute session folders")
    ap.add_argument("--output-dir", help="(--lopo) folder for the retrained product CSVs")
    ap.add_argument("--people", nargs="*", help="(--lopo) held-out people (default: all 15)")
    ap.add_argument("--seeds", type=int, default=cfg["seeds"], help="(--lopo) seeds per network")
    ap.add_argument("--device", default=cfg["device"], help="(--lopo) cpu or cuda:N (N >= 1); trains missing networks / runs the beat networks there")
    ap.add_argument("--no-train", action="store_true", help="(--lopo) only fit the read-outs and predict from the finished folds / pairs on disk")
    ap.add_argument("--features", default=None, help="(--lopo) training feature folder (default data/features)")
    add_flags(ap)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    configure(args.no_progress, args.quiet)
    cfg = settings.load()["evaluate"]
    if not (args.from_csv or args.lopo or args.per_model or args.split):      # nothing given: `evaluate.mode` of config.yaml
        if cfg["mode"] == "from-csv":
            args.from_csv = list(cfg["from_csv"])
        elif cfg["mode"] == "per-model":
            args.per_model = True
        elif cfg["mode"] == "split":
            args.split = True
        else:
            args.lopo = True
    if args.per_model or cfg["mode"] == "per-model" and not (args.split or args.lopo or args.from_csv):
        args.per_model = True
        per_model_mode(args)
    elif args.split:
        split_mode(args)
    elif args.from_csv:
        from_csv_mode(args)
    else:
        people = args.people or (None if cfg["people"] == "all" else list(cfg["people"]))
        output_dir = args.output_dir or settings.path_of("lopo")
        lopo_evaluation(args.data_root, output_dir, people, args.seeds, args.device, train_missing=not args.no_train, features=args.features)


if __name__ == "__main__":
    main()
