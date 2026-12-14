"""Error of every individual network (and of its 12 members) on held-out people: one report for the leave-one-person-out run and for the
train / test split.

    rows = held-out measurements, one dict per (target, duration, person, measurement) as returned by `train.predict_held_out(..., with_heads=True)`:
        target, duration_s, subject, start_s, y, q (final product), cen, n_seeds, components {name: (12,) value of every member}
    report = test_report(rows)                       tables as lists of dicts
    print(format_report(report));  save_report(report, folder, "per_model_metrics")

Components (all in mmHg, one value per member seed, the measurement is built exactly like the product: mean over the readings used by the branch
and over the 10-s windows (or 20-s token windows) of the measurement, see `ensemble.member_values_by_seed`):
    <internal name of an SBP map network>   its own head, mean over readings and windows
    sbp_beat / dbp_beat                     the beat Transformers (chest-candidate TTA, `ensemble.run_networks`)
    A3                                      sum_m w_m * map network m       (SBP map part of the product)
    g1                                      G1 ridge on the embeddings of the three DBP map networks (DBP ridge part of the product)
    head_<internal name of a DBP map net>   the network's OWN regression head: NOT a deployed output (the product only uses its embedding
                                            through the G1 ridge), shown for information and marked "head only"
Metrics are those of `evaluate.score_predictions`: MAE = mean over people of the person's mean |error|; ME = mean error and SD (ddof 1) of the
error over all measurements; "-S" leaves out the person `samchen` (only when he is among the scored people).  A network's MAE / ME / SD are those of
the ensemble of its 12 members; the member columns give the MAE of each single member (seed spread).  Network and read-out rows are scored as
q = cen + shrink * (p - cen) with shrink = 1 by default (the product itself uses the shrink of its branch, `durations:` of config.yaml).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import evaluate
import settings
from config import recipe_by_internal_name

HEAD_NOTE = "head only, not used in the product (G1 ridge uses its embedding)"
READOUTS = (("sbp", "A3 map part (SBP)", "A3"), ("dbp", "G1 ridge part (DBP)", "g1"),
            ("sbp", "beat member part (SBP, TTA)", "sbp_beat"), ("dbp", "beat member part (DBP, TTA)", "dbp_beat"))
SECTIONS = ("network", "readout", "product")
FIRST_COLUMNS = ("section", "network", "internal", "target", "duration_s", "n_people", "n_measurements", "mae", "me", "sd", "mae_s", "baseline_mae",
                 "member_mae_mean", "member_mae_min", "member_mae_max", "note")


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


# ====================================================================================================== scoring
def baseline_mae(persons, y, train_labels=None):
    """Training-median baseline of the same measurements.  train_labels None: leave-one-person-out (median label of the OTHER scored people, as
    `evaluate.training_median_baseline`); else the constant median of `train_labels` (one label per training person)."""
    if train_labels is None:
        return evaluate.training_median_baseline(persons, y)[0]
    return float(evaluate.person_means(np.abs(np.median(train_labels) - np.asarray(y, float)), persons)[1].mean())


def series_metrics(persons, y, member_q, ensemble_q):
    """Metrics of the ensemble prediction `ensemble_q` (n,) and the MAE of each member column of `member_q` (n, G)."""
    score = evaluate.score_predictions(persons, y, ensemble_q)
    has_s = "samchen" in set(persons)
    members = [float(evaluate.person_means(np.abs(member_q[:, g] - y), persons)[1].mean()) for g in range(member_q.shape[1])]
    out = dict(n_people=score["n_people"], n_measurements=score["n_measurements"], mae=score["mae"],
               rmse=float(np.sqrt(np.mean((np.asarray(ensemble_q) - np.asarray(y)) ** 2))), me=score["me"], sd=score["sd"], n_members=int(member_q.shape[1]),
               mae_s=score["mae_without_samchen"] if has_s else float("nan"), member_mae_mean=float(np.mean(members)),
               member_mae_min=float(np.min(members)), member_mae_max=float(np.max(members)))
    out.update({f"member_mae_{g}": m for g, m in enumerate(members)})
    return out


def chosen_rows(rows, target, duration):
    """The rows of one target and duration in a fixed order (person, start)."""
    return sorted((r for r in rows if r["target"] == target and r["duration_s"] == duration), key=lambda r: (r["subject"], r["start_s"]))


def component(chosen, key):
    """(n, G) matrix of one component over the chosen measurements, or None when a row does not hold it."""
    if not chosen or any(key not in r["components"] for r in chosen):
        return None
    return np.stack([r["components"][key] for r in chosen])


def product_members(chosen, duration):
    """(n, G): the final product computed with every single member seed, q_g = cen + k (share first_g + (1 - share) second_g - cen)."""
    cfg = settings.duration(duration)
    target = chosen[0]["target"]
    first, second = ("A3", "sbp_beat") if target == "sbp" else ("g1", "dbp_beat")
    k, share = (cfg["sbp"]["shrink"], cfg["sbp"]["map_share"]) if target == "sbp" else (cfg["dbp"]["shrink"], cfg["dbp"]["ridge_share"])
    a, b = component(chosen, first), component(chosen, second)
    if a is None or b is None:
        return None
    cen = np.array([r["cen"] for r in chosen])[:, None]
    return cen + k * (share * a + (1 - share) * b - cen)


def _arrays(chosen):
    return np.array([r["subject"] for r in chosen]), np.array([r["y"] for r in chosen], float), np.array([r["cen"] for r in chosen], float)


def _row(section, network, internal, target, duration, note, chosen, member_q, ensemble_q, baseline):
    head = dict(section=section, network=network, internal=internal, target=target, duration_s=duration, note=note, baseline_mae=baseline)
    if member_q is None:
        nan = float("nan")
        return {**head, **dict(n_people=0, n_measurements=0, mae=nan, rmse=nan, me=nan, sd=nan, mae_s=nan, member_mae_mean=nan, member_mae_min=nan,
                               member_mae_max=nan), "note": "NOT COMPUTABLE: component missing in the stored rows"}
    persons, y, _ = _arrays(chosen)
    return {**head, **series_metrics(persons, y, member_q, ensemble_q)}


def network_specs(duration):
    """All standalone architectures technically supported at measurement duration, plus own DBP heads.

    Standalone map aggregation averages each model's native 10-s windows and available readings
    over a measurement. The 20-s SBP beat model uses its native overlapping 20-s windows; it is
    unavailable for 10-s measurements. Final product membership remains configured separately.
    """
    specs = [("sbp", name, name, "standalone map head; mean of valid 10-s windows")
             for name in ("XSxikdO_sbp", "PSxikdO_sbp", "PSxi_sbp")]
    specs.append(("sbp", "RBSt_Laug_sbp", "standalone_RBSt_Laug_sbp", "standalone 10-s beat model; native-window aggregation"))
    if duration >= 20:
        specs.append(("sbp", "RBS20t_sbp", "standalone_RBS20t_sbp", "standalone 20-s beat model; native overlapping-window aggregation"))
    specs += [("dbp", name, name, HEAD_NOTE + "; mean of valid 10-s windows")
              for name in ("BSXaDHn_dbp", "NXa2n_dbp", "BSXaHA_dbp")]
    specs.append(("dbp", "RBNdm_dbp", "dbp_beat", "beat network = deployed read-out (TTA)"))
    return specs


# ====================================================================================================== the report
def test_report(rows, train_labels=None, shrink=1.0, durations=None, model=None):
    """All tables of the report for the held-out `rows`.
    train_labels: {"sbp": labels, "dbp": labels} of the training people (baseline = their median; split mode) or None (leave-one-person-out).
    model: restrict the network rows to this readable name.  Returns dict(networks, readouts, products, persons) (lists of dicts)."""
    durations = tuple(durations or settings.durations())
    report = dict(networks=[], readouts=[], products=[], persons=[], shrink=shrink)
    for duration in durations:
        for target in ("sbp", "dbp"):
            chosen = chosen_rows(rows, target, duration)
            if not chosen:
                continue
            persons, y, cen = _arrays(chosen)
            base = baseline_mae(persons, y, None if train_labels is None else train_labels[target])

            def scored(key):
                matrix = component(chosen, key)
                if matrix is None:
                    return None, None
                q = cen[:, None] + shrink * (matrix - cen[:, None])
                return q, q.mean(1)

            for t, internal, key, note in network_specs(duration):
                readable = recipe_by_internal_name(internal).name
                if t == target and (model is None or model == readable):
                    q, ens = scored(key)
                    report["networks"].append(_row("network", readable, internal, target, duration, note, chosen, q, ens, base))
            if model is None:
                for t, label, key in READOUTS:
                    if t == target:
                        q, ens = scored(key)
                        report["readouts"].append(_row("readout", label, "", target, duration, "deployed read-out part of the product", chosen, q, ens, base))
                members = product_members(chosen, duration)
                final = np.array([r["q"] for r in chosen])
                if members is not None:
                    assert np.abs(members.mean(1) - final).max() < 1e-4, "product rebuilt from the members differs from the stored product"
                report["products"].append(_row("product", f"final product {target.upper()}", "", target, duration,
                                               "ensemble product (shrink and shares of the branch)", chosen, members, final, base))
            report["persons"] += person_rows(chosen, duration, target, final_q=np.array([r["q"] for r in chosen]), train_labels=train_labels,
                                             label="final product")
    return report


def person_rows(chosen, duration, target, final_q=None, key=None, shrink=1.0, train_labels=None, label="final product", network=None):
    """Per-person table of one series: the final product (`final_q`) or one component (`key`)."""
    persons, y, cen = _arrays(chosen)
    if final_q is None:
        matrix = component(chosen, key)
        if matrix is None:
            return []
        final_q = (cen[:, None] + shrink * (matrix - cen[:, None])).mean(1)
    out = []
    for person in sorted(set(persons)):
        pick = persons == person
        constant = None
        if train_labels is not None:
            constant = float(np.median(train_labels[target]))
        else:
            others = [float(y[persons == p][0]) for p in sorted(set(persons)) if p != person]
            constant = float(np.median(others)) if others else float("nan")
        error = final_q[pick] - y[pick]
        out.append(dict(network=network or label, target=target, duration_s=duration, person=person, n_measurements=int(pick.sum()), label=float(y[pick][0]),
                        mean_prediction=float(final_q[pick].mean()), mae=float(np.abs(error).mean()), me=float(error.mean()),
                        baseline_mae=abs(constant - float(y[pick][0]))))
    return out


def model_person_rows(rows, model, durations=None, shrink=1.0, train_labels=None):
    """Per-person table of one readable network (`--per-person --model`)."""
    out = []
    for duration in tuple(durations or settings.durations()):
        for target, internal, key, _ in network_specs(duration):
            if recipe_by_internal_name(internal).name == model:
                out += person_rows(chosen_rows(rows, target, duration), duration, target, key=key, shrink=shrink, train_labels=train_labels, network=model)
    return out


def all_table(report):
    """networks + readouts + products as one list of dicts (the CSV)."""
    return report["networks"] + report["readouts"] + report["products"]


# ====================================================================================================== output
def _cell(value, digits=3):
    if isinstance(value, float):
        return "nan" if np.isnan(value) else f"{value:.{digits}f}"
    return str(value)


def format_table(table, columns, signed=("me",)):
    """Aligned text table of a list of dicts."""
    cells = [[(f"{r[c]:+.2f}" if c in signed and isinstance(r[c], float) and not np.isnan(r[c]) else _cell(r[c])) for c in columns] for r in table]
    widths = [max(len(c), *(len(row[i]) for row in cells)) if cells else len(c) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths)), "  ".join("-" * w for w in widths)]
    lines += ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)) for row in cells]
    return "\n".join(lines)


def format_markdown(table, columns, signed=("me",)):
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for r in table:
        lines.append("| " + " | ".join((f"{r[c]:+.2f}" if c in signed and isinstance(r[c], float) and not np.isnan(r[c]) else _cell(r[c])) for c in columns) + " |")
    return "\n".join(lines)


MAIN_COLUMNS = ("network", "internal", "target", "duration_s", "n_measurements", "mae", "rmse", "me", "sd", "mae_s", "member_mae_mean", "member_mae_min",
                "member_mae_max", "baseline_mae")
PRODUCT_COLUMNS = ("network", "duration_s", "n_measurements", "mae", "rmse", "me", "sd", "mae_s", "baseline_mae", "member_mae_min", "member_mae_max")
PERSON_COLUMNS = ("network", "target", "duration_s", "person", "n_measurements", "label", "mean_prediction", "mae", "me", "baseline_mae")


def member_table(report):
    """One row per series with a dynamically sized member metric column for each available group member."""
    out = []
    for r in report["networks"] + report["readouts"] + report["products"]:
        if np.isnan(r["mae"]):
            continue
        row = dict(network=r["network"], target=r["target"], duration_s=r["duration_s"], mean=r["member_mae_mean"], min=r["member_mae_min"],
                   max=r["member_mae_max"], ensemble=r["mae"])
        member_ids = [int(k.removeprefix("member_mae_")) for k in r if k.startswith("member_mae_") and k.removeprefix("member_mae_").isdigit()]
        row.update({f"m{g}": r[f"member_mae_{g}"] for g in range(r.get("n_members", max(member_ids, default=-1) + 1))
                    if f"member_mae_{g}" in r})
        out.append(row)
    return out


def sections(report, per_member=False, per_person=False, markdown=False, person_table=None):
    """The tables of the report as (title, text) pairs."""
    fmt = format_markdown if markdown else format_table
    notes = [f"Network / read-out rows: q = cen + {report['shrink']:g} * (p - cen), metrics of the seed ensemble; member columns = MAE of "
             "the single members; -S leaves samchen out (blank when he is not scored); baseline = training median.",
             "RMSE is pooled over all measurement errors; MAE is subject-balanced; ME / SD are pooled. Rows marked 'head only' are the own regression "
             "head of a DBP map network: not a deployed output (the product uses the G1 ridge on its embedding). Rows marked NOT COMPUTABLE could not be rebuilt."]
    out = [("Notes", "\n".join(notes)), ("Networks (their own error)", fmt(report["networks"], MAIN_COLUMNS + ("note",)))]
    if report["readouts"]:
        out.append(("Deployed read-out parts", fmt(report["readouts"], MAIN_COLUMNS)))
        out.append(("Final ensemble product", fmt(report["products"], PRODUCT_COLUMNS)))
    if per_member:
        members = member_table(report)
        member_columns = ("network", "target", "duration_s") + tuple(f"m{g}" for g in range(max((len([k for k in row if k.startswith("m") and k[1:].isdigit()]) for row in members), default=0))) + ("mean", "min", "max", "ensemble")
        out.append(("Member MAE and seed ensemble MAE", fmt(members, member_columns)))
    if per_person:
        out.append(("Per person", fmt(person_table if person_table is not None else report["persons"], PERSON_COLUMNS)))
    return out


def format_report(report, per_member=False, per_person=False, person_table=None):
    """Printable text of the report."""
    return "\n\n".join(f"== {title} ==\n{text}" for title, text in sections(report, per_member, per_person, False, person_table))


def write_csv(report, path):
    """All network / read-out / product rows of the report as a CSV file (member MAEs in the last 12 columns)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        max_members = max((max((int(k.removeprefix("member_mae_")) for k in row if k.startswith("member_mae_") and k.removeprefix("member_mae_").isdigit()), default=-1) + 1
                           for row in all_table(report)), default=0)
        writer = csv.DictWriter(f, fieldnames=list(FIRST_COLUMNS) + ["rmse"] + [f"member_mae_{g}" for g in range(max_members)], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_table(report))


def write_json(report, path):
    """The whole report (all tables incl. the per-person rows) as a JSON file."""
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
