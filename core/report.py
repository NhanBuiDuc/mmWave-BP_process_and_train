"""Error of every individual network (and of its members) and of the final ensemble on held-out people: one report for the train / test split,
the leave-one-person-out run and the single-network training.

    rows   = held-out measurements, one dict per (target, duration, recording, measurement), made by `evaluation.measurement_rows`:
             target, duration_s, subject, recording, root, position, start_s, end_s, y, cen, n_seeds,
             components {key: (G,) value of every member}, q (final product, or None), members, q_half_a / q_half_b
    report = test_report(rows, train_labels)         tables as lists of dicts, one block per measurement length
    print(format_report(report));  save_report(report, folder, "test_report");  save_predictions(rows, path)

Components (all in mmHg, one value per member; G = number of members, any number): the key of a network is its internal name (`recipes.py`).
    SBP map network      its own head, mean over the readings 0, -1, +1 (stored maps) and over the 10-s windows of the measurement
    SBP beat network     chest-candidate TTA over 5 readings, mean over readings and windows (10-s tokens for the 10-s network, 20-s tokens for the 20-s network)
    DBP beat network     chest-candidate TTA over 9 readings (median over the readings), mean over the 10-s windows
    DBP map network      its OWN regression head ("head only"): median over the 9 readings, mean over the 10-s windows.  The final ensemble does not use
                         this head, it uses the network's embedding through the G1 ridge
    A3                   sum_m w_m * (map network m), the SBP map part of the final ensemble (deployed members of that measurement length)
    g1                   G1 ridge on the embeddings of the three DBP map networks (DBP part of the final ensemble)
    final                the final ensemble q = cen + shrink * (share * first + (1 - share) * beat - cen), computed per member; the seed ensemble
                         is the mean over the members (the stored `q`)
Protocol column: `deployed` = the aggregation of the deployed final ensemble of that measurement length (`ensemble.run_networks`);
`standalone-mean-of-windows` = NEW, only for the evaluation of one network that is not part of that length's deployed ensemble: the network runs on every
10-s window (20-s token window for the 20-s network) of the measurement with the readings of its own protocol and the window values are averaged;
`standalone-head-only` = the DBP map network's own head.  A network that needs more data than the measurement holds is `N/A` (the 20-s beat network at 10 s).

Metrics (`scoring.score_predictions`): n = number of measurements; MAE = mean over people of the person's mean |error| (subject-balanced);
RMSE = sqrt(mean error^2) over ALL pooled measurements; ME = mean error and SD = standard deviation (ddof 1) of the error over all pooled
measurements; "-S" leaves out the person `samchen` (blank when he is not scored); baseline = MAE of the training-median constant.  The seed ensemble is the
mean of the member predictions, scored once (never an average of member MAEs); the member rows score each member alone.  Network and read-out rows are
scored as q = cen + shrink * (p - cen) with shrink = 1 by default.

Position in the data flow: measurement rows (`evaluation.py`) -> TABLES AND FILES (this file) -> `test_report*.md / .csv / .json`, `predictions*.csv`.
Called by `evaluation.py` (and printed by `train.py` / `evaluate.py`).  Metrics come from `scoring.py`.
EXTENSION POINT (add a metric or a column): `scoring.score_predictions` + the `*_COLUMNS` tuples and `_row` below.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from core import scoring
from core.recipes import DURATIONS, DURATIONS_S, RECIPES, TRAINING_ORDER

HEAD_NOTE = "head only: the final ensemble uses this network's embedding through the G1 ridge, not its head"
DEPLOYED, MEAN_OF_WINDOWS, HEAD_ONLY = "deployed", "standalone-mean-of-windows", "standalone-head-only"
READOUTS = (("sbp", "A3 map part (SBP)", "A3"), ("dbp", "G1 ridge part (DBP)", "g1"))
SERIES_COLUMNS = ("section", "network", "internal", "target", "duration_s", "protocol", "status", "member", "n_people", "n_measurements", "mae", "rmse", "me", "sd",
                  "mae_s", "baseline_mae", "note")


# ====================================================================================================== which network can be evaluated at which length
# EXTENSION POINT (a new network in the report): the rows are generated from `recipes.RECIPES` (one per network, readable + internal name), the protocol
# rule per family is below; a network of a new family needs a branch here and in `evaluation.network_value`.
def network_specs(duration):
    """One dict per architecture (all nine, in training order) for the measurement length `duration`: name, internal, target, key, protocol, note,
    supported, reason.  Support is a property of the architecture's input, not of the final ensemble: a network is evaluated at every length for
    which a valid aggregation of its windows exists."""
    cfg = DURATIONS[duration]
    specs = []
    for name in TRAINING_ORDER:
        r = RECIPES[name]
        spec = dict(name=name, internal=r.internal_name, target=r.target, key=r.internal_name, supported=True, reason="")
        if r.family == "sbp_map":
            deployed = r.internal_name in cfg["sbp_map_members"]
            spec.update(protocol=DEPLOYED if deployed else MEAN_OF_WINDOWS,
                        note="member of A3" if deployed else "not in the final ensemble of this length; mean over the 10-s windows (readings 0, -1, +1)")
        elif r.family == "dbp_map":
            spec.update(protocol=HEAD_ONLY, note=HEAD_NOTE)
        elif r.target == "dbp" or r.internal_name == cfg["sbp_beat_member"]:
            spec.update(protocol=DEPLOYED, note="beat network of the final ensemble (chest-candidate TTA)")
        elif r.window_seconds == 10:
            spec.update(protocol=MEAN_OF_WINDOWS, note="not in the final ensemble of this length; mean over the 10-s windows (TTA, 5 readings)")
        elif duration < r.window_seconds:
            spec.update(protocol="N/A", note="", supported=False,
                        reason=f"needs a {r.window_seconds}-s token window; the measurement is {duration} s")
        else:
            spec.update(protocol=MEAN_OF_WINDOWS, note=f"not in the final ensemble of this length; mean over the {r.window_seconds}-s token windows")
        specs.append(spec)
    return specs


# ====================================================================================================== stored rows
def save_rows(path, rows):
    """Held-out rows -> JSON (arrays as lists)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(rows, f, default=lambda value: value.tolist())


def load_rows(path):
    """JSON written by `save_rows` -> rows with numpy arrays in `components`."""
    with open(path) as f:
        rows = json.load(f)
    for row in rows:
        row["components"] = {name: np.asarray(value, float) for name, value in row["components"].items()}
    return rows


PREDICTION_COLUMNS = ("target", "duration_s", "subject", "recording", "root", "position", "start_s", "end_s", "y", "cen", "train_median", "component", "member",
                      "prediction")


def save_predictions(rows, path):
    """Every prediction behind a report as a long CSV: one line per (measurement, component, member); member `ensemble` = mean over the members.
    Components: the networks (internal names), A3, g1 and `final`.  `train_median` = the constant of the baseline (blank in leave-one-person-out)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(PREDICTION_COLUMNS)
        for r in rows:
            head = [r["target"], r["duration_s"], r["subject"], r["recording"], r.get("root", ""), r.get("position", ""), r["start_s"], r["end_s"], r["y"], r["cen"],
                    r.get("train_median", "")]
            components = dict(r["components"])
            if r.get("q") is not None:
                components["final"] = np.asarray(r["final_members"], float) if "final_members" in r else np.full(len(next(iter(components.values()))), r["q"])
            for key, values in components.items():
                writer.writerow(head + [key, "ensemble", f"{float(np.mean(values)):.9g}"])
                for g, value in enumerate(values):
                    writer.writerow(head + [key, g, f"{float(value):.9g}"])


def load_predictions(path):
    """`save_predictions` CSV -> rows (components as (G,) arrays; `final` -> q) ready for `test_report`."""
    cells, order = {}, []
    with open(path, newline="") as f:
        for line in csv.DictReader(f):
            key = (line["target"], int(line["duration_s"]), line["recording"], float(line["start_s"]))
            if key not in cells:
                cells[key] = dict(target=line["target"], duration_s=int(line["duration_s"]), subject=line["subject"], recording=line["recording"], root=line["root"],
                                  position=line["position"], start_s=float(line["start_s"]), end_s=float(line["end_s"]), y=float(line["y"]), cen=float(line["cen"]),
                                  train_median=float(line["train_median"]) if line["train_median"] != "" else None, members={})
                order.append(key)
            if line["member"] != "ensemble":
                cells[key]["members"].setdefault(line["component"], {})[int(line["member"])] = float(line["prediction"])
    rows = []
    for key in order:
        cell = cells[key]
        components = {name: np.array([values[g] for g in sorted(values)]) for name, values in cell.pop("members").items()}
        final = components.pop("final", None)
        rows.append(dict(cell, components=components, q=None if final is None else float(final.mean()), final_members=final,
                         n_seeds=len(next(iter(components.values())))))
    return rows


# ====================================================================================================== scoring
def baseline_mae(persons, y, train_labels=None):
    """Training-median baseline of the same measurements.  train_labels None: leave-one-person-out (median label of the OTHER scored people, as
    `scoring.training_median_baseline`); else the constant median of `train_labels` (one label per training person)."""
    if train_labels is None:
        return scoring.training_median_baseline(persons, y)[0]
    return float(scoring.person_means(np.abs(np.median(train_labels) - np.asarray(y, float)), persons)[1].mean())


def series_metrics(persons, y, member_q, ensemble_q):
    """Metrics of the ensemble prediction `ensemble_q` (n,) and of each member column of `member_q` (n, G): n_people, n_measurements, mae, rmse, me, sd,
    mae_s, and `members` = list of the same metrics for member 0 .. G-1 (G is whatever the rows hold)."""
    score = scoring.score_predictions(persons, y, ensemble_q)
    has_s = "samchen" in set(persons)
    members = [scoring.score_predictions(persons, y, member_q[:, g]) for g in range(member_q.shape[1])]
    return dict(n_people=score["n_people"], n_measurements=score["n_measurements"], mae=score["mae"], rmse=score["rmse"], me=score["me"], sd=score["sd"],
                mae_s=score["mae_without_samchen"] if has_s else float("nan"),
                members=[dict(n_measurements=m["n_measurements"], mae=m["mae"], rmse=m["rmse"], me=m["me"], sd=m["sd"]) for m in members])


def chosen_rows(rows, target, duration):
    """The rows of one target and duration in a fixed order (person, recording, start)."""
    return sorted((r for r in rows if r["target"] == target and r["duration_s"] == duration), key=lambda r: (r["subject"], r["recording"], r["start_s"]))


def component(chosen, key):
    """(n, G) matrix of one component over the chosen measurements, or None when a row does not hold it."""
    if not chosen or any(key not in r["components"] for r in chosen):
        return None
    return np.stack([r["components"][key] for r in chosen])


def product_members(chosen, duration):
    """(n, G): the final product computed with every single member, q_g = cen + k (share first_g + (1 - share) second_g - cen)."""
    cfg = DURATIONS[duration]
    target = chosen[0]["target"]
    first, second = ("A3", cfg["sbp_beat_member"]) if target == "sbp" else ("g1", cfg["dbp_beat_member"])
    k, share = (cfg["sbp"]["shrink"], cfg["sbp"]["map_share"]) if target == "sbp" else (cfg["dbp"]["shrink"], cfg["dbp"]["ridge_share"])
    a, b = component(chosen, first), component(chosen, second)
    if a is None or b is None:
        return None
    cen = np.array([r["cen"] for r in chosen])[:, None]
    return cen + k * (share * a + (1 - share) * b - cen)


def _arrays(chosen):
    return np.array([r["subject"] for r in chosen]), np.array([r["y"] for r in chosen], float), np.array([r["cen"] for r in chosen], float)


def _nan_metrics():
    nan = float("nan")
    return dict(n_people=0, n_measurements=0, mae=nan, rmse=nan, me=nan, sd=nan, mae_s=nan, members=[])


def _row(section, network, internal, target, duration, protocol, note, chosen, member_q, ensemble_q, baseline, status="ok"):
    head = dict(section=section, network=network, internal=internal, target=target, duration_s=duration, protocol=protocol, note=note, baseline_mae=baseline)
    if status != "ok":
        return {**head, **_nan_metrics(), "status": status}
    if member_q is None:
        return {**head, **_nan_metrics(), "status": "NOT COMPUTABLE", "note": "component missing in the stored rows"}
    persons, y, _ = _arrays(chosen)
    return {**head, **series_metrics(persons, y, member_q, ensemble_q), "status": "ok"}


# ====================================================================================================== the report
def test_report(rows, train_labels=None, shrink=1.0, durations=None, model=None):
    """All tables of the report for the held-out `rows`, one block per measurement length.
    train_labels: {"sbp": labels, "dbp": labels} of the training people (baseline = their median; split mode) or None (leave-one-person-out).
    model: None = every architecture, the A3 / G1 read-outs and the final ensemble; a list of readable names = those architectures only.
    Returns dict(networks, readouts, products, persons) (lists of dicts, each row carries `duration_s`) plus `durations` and `shrink`."""
    durations = tuple(durations or sorted({r["duration_s"] for r in rows}) or DURATIONS_S)
    chosen_names = None if model is None else ([model] if isinstance(model, str) else list(model))
    report = dict(networks=[], readouts=[], products=[], persons=[], shrink=shrink, durations=list(durations))
    for duration in durations:
        for target in ("sbp", "dbp"):
            chosen = chosen_rows(rows, target, duration)
            specs = [s for s in network_specs(duration) if s["target"] == target and (chosen_names is None or s["name"] in chosen_names)]
            if not chosen:                                  # no measurement at this length: a network that cannot run here is still listed as N/A
                nan = float("nan")
                report["networks"] += [_row("network", s["name"], s["internal"], target, duration, s["protocol"], s["reason"], [], None, None, nan, "N/A")
                                       for s in specs if not s["supported"]]
                continue
            persons, y, cen = _arrays(chosen)
            medians = {r["train_median"] for r in chosen if r.get("train_median") is not None}
            if train_labels is None and len(medians) == 1:                  # report rebuilt from a stored predictions file
                base = float(scoring.person_means(np.abs(next(iter(medians)) - y), persons)[1].mean())
            else:
                base = baseline_mae(persons, y, None if train_labels is None else train_labels[target])

            def scored(key):
                matrix = component(chosen, key)
                if matrix is None:
                    return None, None
                q = cen[:, None] + shrink * (matrix - cen[:, None])
                return q, q.mean(1)

            for s in specs:
                if not s["supported"]:
                    report["networks"].append(_row("network", s["name"], s["internal"], target, duration, s["protocol"], s["reason"], chosen, None, None, base, "N/A"))
                    continue
                q, ens = scored(s["key"])
                report["networks"].append(_row("network", s["name"], s["internal"], target, duration, s["protocol"], s["note"], chosen, q, ens, base))
                report["persons"] += person_rows(chosen, duration, target, ens, train_labels, s["name"])
            if chosen_names is None:
                for t, label, key in READOUTS:
                    if t == target:
                        q, ens = scored(key)
                        report["readouts"].append(_row("readout", label, "", target, duration, DEPLOYED, "read-out part of the final ensemble", chosen, q, ens, base))
                members = product_members(chosen, duration)
                final = None if any(r.get("q") is None for r in chosen) else np.array([r["q"] for r in chosen])
                if members is not None and final is not None:
                    assert np.abs(members.mean(1) - final).max() < 1e-4, "product rebuilt from the members differs from the stored product"
                    report["products"].append(_row("product", f"final ensemble {target.upper()}", "", target, duration, DEPLOYED,
                                                   "shrink and shares of the branch; seed ensemble = mean of the member products", chosen, members, final, base))
                    report["persons"] += person_rows(chosen, duration, target, final, train_labels, "final ensemble")
    return report


def person_rows(chosen, duration, target, final_q, train_labels=None, label="final ensemble"):
    """Per-person table of one series (`final_q` = its seed-ensemble prediction of every chosen measurement)."""
    persons, y, _ = _arrays(chosen)
    out = []
    for person in sorted(set(persons)):
        pick = persons == person
        if train_labels is not None:
            constant = float(np.median(train_labels[target]))
        else:
            labels = {p: float(y[persons == p].mean()) for p in set(persons) if p != person}
            constant = float(np.median(list(labels.values()))) if labels else float("nan")
        error = final_q[pick] - y[pick]
        out.append(dict(network=label, target=target, duration_s=duration, person=person, n_measurements=int(pick.sum()),
                        n_recordings=len({r["recording"] for r, p in zip(chosen, pick) if p}), label=float(y[pick].mean()),
                        mean_prediction=float(final_q[pick].mean()), mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error ** 2))),
                        me=float(error.mean()), baseline_mae=float(np.abs(constant - y[pick]).mean())))
    return out


def all_table(report):
    """networks + readouts + products as one list of dicts."""
    return report["networks"] + report["readouts"] + report["products"]


# ====================================================================================================== output
def _cell(value, digits=3):
    if isinstance(value, float):
        return "nan" if np.isnan(value) else f"{value:.{digits}f}"
    return str(value)


def _fmt(value, column, signed):
    if column in signed and isinstance(value, float) and not np.isnan(value):
        return f"{value:+.2f}"
    return _cell(value)


def format_table(table, columns, signed=("me",)):
    """Aligned text table of a list of dicts."""
    cells = [[_fmt(r.get(c, ""), c, signed) for c in columns] for r in table]
    widths = [max(len(c), *(len(row[i]) for row in cells)) if cells else len(c) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths)), "  ".join("-" * w for w in widths)]
    lines += ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)) for row in cells]
    return "\n".join(lines)


def format_markdown(table, columns, signed=("me",)):
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for r in table:
        lines.append("| " + " | ".join(_fmt(r.get(c, ""), c, signed) for c in columns) + " |")
    return "\n".join(lines)


NETWORK_COLUMNS = ("target", "network", "protocol", "n_measurements", "mae", "rmse", "me", "sd", "mae_s", "baseline_mae", "note")
READOUT_COLUMNS = ("target", "network", "n_measurements", "mae", "rmse", "me", "sd", "mae_s", "baseline_mae", "note")
MEMBER_COLUMNS = ("member", "n_measurements", "mae", "rmse", "me", "sd")
PERSON_COLUMNS = ("network", "target", "person", "n_recordings", "n_measurements", "label", "mean_prediction", "mae", "rmse", "me", "baseline_mae")


def member_blocks(rows):
    """One table per series: `Member 0 .. Member G-1` and `Seed Ensemble` with n, MAE, RMSE, ME, SD (G is the number of members of the rows)."""
    out = []
    for r in rows:
        if r["status"] != "ok":
            continue
        lines = [dict(member=f"Member {g}", **m) for g, m in enumerate(r["members"])]
        lines.append(dict(member="Seed Ensemble", n_measurements=r["n_measurements"], mae=r["mae"], rmse=r["rmse"], me=r["me"], sd=r["sd"]))
        out.append((f"{r['target'].upper()} {r['network']} ({r['protocol']})", lines))
    return out


def sections(report, per_member=False, per_person=False, markdown=False, person_table=None):
    """The tables of the report as (title, text) pairs: first the notes, then for every measurement length its own block (networks, read-outs and
    final ensemble, members, per person)."""
    fmt = format_markdown if markdown else format_table
    notes = ["MAE = mean over people of the person's mean |error| (subject-balanced); RMSE = sqrt(mean error^2) over all pooled measurements; ME / SD = mean / standard "
             "deviation (ddof 1) of the error over all pooled measurements; n = measurements; -S leaves samchen out; baseline = MAE of the training median.",
             f"Network and read-out rows: q = cen + {report['shrink']:g} * (p - cen).  Seed ensemble = mean of the member predictions, scored once; "
             "Member i = member i alone.",
             "Protocol: deployed = aggregation of the deployed final ensemble of that length; standalone-mean-of-windows = new, a network that is not in that "
             "length's final ensemble, run on every window of the measurement and averaged; standalone-head-only = own regression head of a DBP map network "
             "(not used by the final ensemble, which takes its embedding through the G1 ridge).  N/A = the measurement is shorter than the network's input.",
             "Every network of a block is scored on the same measurements."]
    out = [("Notes", "\n".join(notes))]
    for duration in report.get("durations") or sorted({r["duration_s"] for r in all_table(report)}):
        mine = lambda rows: [r for r in rows if r["duration_s"] == duration]                 # noqa: E731
        head = f"MEASUREMENT {duration} s"
        networks = sorted(mine(report["networks"]), key=lambda r: (r["target"] != "sbp", TRAINING_ORDER.index(r["network"])))
        if networks:
            n = max((r["n_measurements"] for r in networks), default=0)
            out.append((f"{head}: networks, seed ensemble ({n} measurements)", fmt(networks, NETWORK_COLUMNS)))
        if mine(report["readouts"]) or mine(report["products"]):
            out.append((f"{head}: A3 / G1 read-outs and final ensemble", fmt(mine(report["readouts"]) + mine(report["products"]), READOUT_COLUMNS)))
        if per_member:
            for title, lines in member_blocks(networks + mine(report["readouts"]) + mine(report["products"])):
                out.append((f"{head}: members of {title}", fmt(lines, MEMBER_COLUMNS)))
        if per_person:
            table = person_table if person_table is not None else report["persons"]
            out.append((f"{head}: per person", fmt([r for r in table if r["duration_s"] == duration], PERSON_COLUMNS)))
    return out


def format_report(report, per_member=False, per_person=False, person_table=None):
    """Printable text of the report: the notes, then one banner `MEASUREMENT <d> s` per measurement length followed by its tables."""
    blocks, shown = [], set()
    for title, text in sections(report, per_member, per_person, False, person_table):
        if title.startswith("MEASUREMENT"):
            duration = title.split(":")[0]
            if duration not in shown:
                shown.add(duration)
                blocks.append("#" * 100 + f"\n##  {duration}\n" + "#" * 100)
        blocks.append(f"== {title} ==\n{text}")
    return "\n\n".join(blocks)


def write_csv(report, path):
    """Every series of the report as a CSV file in long format: one `seed ensemble` line and one line per member (columns `member`)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(SERIES_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for r in all_table(report):
            writer.writerow(dict(r, member="seed ensemble"))
            for g, m in enumerate(r["members"]):
                writer.writerow(dict(r, **m, member=g, mae_s="", baseline_mae="", n_people=""))


def write_json(report, path):
    """The whole report (all tables incl. the per-person rows and the member metrics) as a JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=1, default=lambda value: value.tolist())


def save_report(report, folder, stem, markdown=True):
    """`<stem>.csv`, `<stem>.json` and optionally `<stem>.md` (all tables) into `folder`.  -> paths"""
    folder = Path(folder)
    write_csv(report, folder / f"{stem}.csv")
    write_json(report, folder / f"{stem}.json")
    paths = [folder / f"{stem}.csv", folder / f"{stem}.json"]
    if markdown:
        text = "\n\n".join(f"## {title}\n\n{body}" for title, body in sections(report, True, True, True))
        (folder / f"{stem}.md").write_text(text + "\n")
        paths.append(folder / f"{stem}.md")
    return paths
