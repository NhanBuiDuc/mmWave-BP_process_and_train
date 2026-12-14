"""Regression test: run the same checks on the OLD layout (modules at top level) and on the NEW layout (modules in core/) and compare.

    python tests/regression.py --tree <path to a mmwave_bp tree> --label before      # old tree
    python tests/regression.py --tree <path to a mmwave_bp tree> --label after       # new tree
    python tests/regression.py --compare [--before before] [--after after]          # table of two result files

Everything runs on the CPU and reads the tree under test (it never writes into it).  Results go to `outputs/regression/<label>.json` of THIS tree.
Checks (letters of the brief):
  a  predict       Bao 0-10 s, Bao 0-20 s (and Phat 0-10 s with --phat) from the raw ADC through the whole chain
  b  preprocessing the real preprocessing and the 23-step runner against tests/fixtures/bao_L10 (max abs diff, 0 expected)
  c  models        the nine networks on the fixture inputs against the fixture outputs
  d  scores        MAE of the stored prediction CSVs and of the LOPO product CSVs, plus a report table on a synthetic frame
  e  readouts      G1 ridge and A3 weights fitted again from the stored out-of-fold files
  f  training      tiny deterministic CPU training of several networks: md5 of the weights
  g  split         subjects of the train / test split, and no information of the test people reaches any fitted model
  h  held-out      the held-out path (evaluation.predict_held_out) on the mini Bao feature file with the deployed weights vs the numbers of the
                   previous implementation (tests/fixtures/heldout_mini_before.json): final products and every component must be identical;
                   the networks run alone (ensemble.run_network) must equal the networks run by the deployed code (ensemble.run_networks)
Checks of the evaluation / training rewrite (new layout only; demo scale on CPU: tiny recipes, the 30-s mini feature files, a synthetic dataset of
7 people with recordings in both data roots, see tests/synthetic.py; no real recording is read except Bao for the predict checks):
  i  individual    train.py with train.models = ONE architecture (SBP map, distillation + teacher, DBP map, 20-s beat): only that network (+ teacher) is trained,
                   no proxy / A3 / G1, seeds / seed0 / device / overwrite respected, automatic evaluation per member + seed ensemble
  j  all nine      train.py with train.models = all: nine networks + proxies without the test people, A3 / G1 from train people, three measurement reports
  k  standalone    evaluate.py: one architecture at every length (10-s, 20-s, N/A rule, head only), all lengths, from-csv, identical measurement sets
  l  predict       predict.py duration all == the single durations; deployed vs trained header
  m  coverage      both data roots, 9points positions, real recording length (no 300-s assumption), a real 30-s slice of a 9points recording
  n  cache         stored outputs / checkpoints reused only when their fingerprint matches (checkpoint, features, split, seeds, overwrite)
  o  config        config.yaml validation: unsupported models / ensemble / devices / values are refused with a clear message
  p  lopo          evaluate.mode lopo / per-model at demo scale (the explicit LOPO workflow still runs; split mode never retrains)
  q  compat        files written by the code BEFORE the handover refactor are still accepted: training fingerprints (golden values in
                   tests/fixtures/compat), a stored checkpoint (fingerprint, state-dict keys, loading) and the numbers mirrored in core/models
                   equal the recipes.  `--record-compat` writes the golden files (run it once on the OLD tree).
"""
import argparse
import contextlib
import dataclasses
import hashlib
import io
import importlib
import inspect
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.dont_write_bytecode = True                     # never write __pycache__ into the tree under test

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
OWN_TREE = HERE.parent
FIXTURES = HERE / "fixtures"
THREADS = 4
RESULTS = {}


# ====================================================================================================== layout handling
def tree_config(tree) -> dict:
    """config.yaml of a tree with every device set to cpu (the tests hide the GPUs; a `cuda:N` / `auto` device would be refused or resolved at import)."""
    cfg = yaml.safe_load((Path(tree) / "config.yaml").read_text())
    for block in ("process", "train", "evaluate", "predict"):
        if isinstance(cfg.get(block), dict):
            cfg[block]["device"] = "cpu"
    cfg["train"].update(batch_size=None, overwrite=False)                   # the tests assume the deployed batch sizes and no forced retraining
    return cfg


class Layout:
    """Imports the modules of a tree, whatever its layout (old: top-level modules, new: package `core`)."""

    def __init__(self, tree):
        self.tree = Path(tree).resolve()
        self.new = (self.tree / "core").is_dir()
        if self.new and "MMWAVE_CONFIG" not in os.environ:                    # the tree's config with CPU devices (outputs/tmp_tests/cfg_tree.yaml)
            TMP.mkdir(parents=True, exist_ok=True)
            cpu_copy = TMP / "cfg_tree.yaml"
            cpu_copy.write_text(yaml.safe_dump(tree_config(self.tree), sort_keys=False))
            os.environ["MMWAVE_CONFIG"] = str(cpu_copy)
        sys.path.insert(0, str(self.tree))
        sys.path.insert(1, str(FIXTURES))
        names = dict(pre="preprocessing", fe="feature_extraction", ens="ensemble", steps="preprocessing_steps", ds="dataset", utils="utils",
                     models="models", recipes="config", train="train", scoring="evaluate", report="report_models")
        if self.new:
            names.update(recipes="recipes", train="training", scoring="scoring", report="report", evaluation="evaluation", settings="settings",
                         prediction="prediction", dataset="dataset")
            names = {key: f"core.{value}" for key, value in names.items()}
        for key, value in names.items():
            setattr(self, key, importlib.import_module(value))
        if self.new:                                   # modules of the split of training.py (absent in older snapshots: fall back to `training`)
            for key in ("readouts", "lopo", "train_runs"):
                try:
                    setattr(self, key, importlib.import_module(f"core.{key}"))
                except ModuleNotFoundError:
                    setattr(self, key, self.train)
        self.config = tree_config(self.tree)
        self.weights = self.tree / "weights"
        self.reference = self.tree / "data" / "reference_predictions"
        self.roots = [Path(p) for p in self.config["data"]["roots"]]
        self.bao = Path(self.config["predict"]["session_dir"])
        self.phat = self.bao.with_name(self.bao.name.replace("Bao", "Phat"))
        self.utils.configure(True, True)               # no tqdm, no shape lines

    def predict_entry(self, session, start_s, duration):
        """The function behind `predict.py` / the old `predict.main`: -> dict(sbp, dbp, ...)."""
        if self.new:
            return importlib.import_module("core.prediction").predict(session, start_s, duration, "cpu", "deployed", THREADS)
        predict = importlib.import_module("predict")
        return predict.main(["--session-dir", str(session), "--start-s", str(start_s), "--duration", str(duration), "--threads", str(THREADS),
                             "--no-progress", "--quiet"])


# ====================================================================================================== small helpers
def md5_of(obj):
    """md5 over every numpy array found in `obj` (dict keys sorted, lists / tuples in order)."""
    h = hashlib.md5()

    def walk(x, path):
        if isinstance(x, dict):
            for key in sorted(x, key=str):
                walk(x[key], f"{path}/{key}")
        elif isinstance(x, (list, tuple)):
            for i, value in enumerate(x):
                walk(value, f"{path}[{i}]")
        elif isinstance(x, np.ndarray):
            h.update(path.encode())
            h.update(str(x.dtype).encode() + str(x.shape).encode())
            h.update(np.ascontiguousarray(x).tobytes())
    walk(obj, "")
    return h.hexdigest()


def flat(obj, prefix=""):
    """Nested dict of arrays -> {'a/b/c': array}."""
    out = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            out.update(flat(value, f"{prefix}{key}/"))
    elif isinstance(obj, np.ndarray):
        out[prefix[:-1]] = obj
    return out


def maxdiff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return float("inf")
    if a.dtype == bool or b.dtype == bool:
        return float((a != b).sum())
    return float(np.abs(a.astype(np.complex128) - b.astype(np.complex128)).max()) if a.size else 0.0


def record(name, value):
    RESULTS[name] = value
    print(f"  {name}: {value}", flush=True)


# ====================================================================================================== a, b: chain from the raw ADC
_chain = {}


def chain(L, session, start_s, duration):
    """raw ADC -> grids -> readings -> features (cached: used by checks a and b)."""
    key = (str(session), start_s, duration)
    if key not in _chain:
        pre, fe = L.pre, L.fe
        adc, invalid = pre.load_measurement(session, start_s, duration)
        grids = pre.compute_range_grids(adc, threads=THREADS)
        raw, filled = pre.build_readings(grids, invalid)
        features = fe.extract_features(raw, filled, invalid, duration, device="cpu", num_threads=THREADS)
        _chain[key] = dict(adc=adc, invalid=invalid, grids=grids, raw=raw, filled=filled, features=features)
    return _chain[key]


def test_predict(L, cases):
    for tag, session, duration in cases:
        c = chain(L, session, 0, duration)
        members = L.ens.load_ensemble(L.weights)
        raw = L.ens.run_networks(c["features"], duration, members, "cpu")
        result = L.ens.combine_products(raw, duration, members)
        record(f"a.{tag}.chain.sbp", round(float(result["sbp"]), 6))
        record(f"a.{tag}.chain.dbp", round(float(result["dbp"]), 6))
        record(f"a.{tag}.chain.raw_md5", md5_of({k: v for k, v in raw.items() if isinstance(v, np.ndarray)}))
        entry = L.predict_entry(session, 0, duration)
        record(f"a.{tag}.entry.sbp", round(float(entry["sbp"]), 6))
        record(f"a.{tag}.entry.dbp", round(float(entry["dbp"]), 6))


def test_preprocessing(L):
    from load import load_case
    case = load_case("bao_L10")
    c = chain(L, L.bao, 0, 10)
    record("b.chain.adc_vs_fixture", maxdiff(c["adc"], case["adc"]))
    record("b.chain.invalid_vs_fixture", maxdiff(c["invalid"], case["invalid"]))
    for name, array, ref in zip(("grid512", "grid1024", "grid2048"), c["grids"], (case["grid512"], case["grid1024"], case["grid2048"])):
        record(f"b.chain.{name}_vs_fixture", maxdiff(array, ref))
    record("b.chain.readings_vs_fixture", max(max(maxdiff(c["raw"][go], case["raw_readings"][go]), maxdiff(c["filled"][go], case["filled_readings"][go]))
                                               for go in case["raw_readings"]))
    feats, worst, compared = flat(c["features"]), {}, 0
    for key, ref in case["features"].items():
        if key in feats:
            group = key.split("/")[0] + "/" + (key.split("/")[2] if key.count("/") >= 2 else "")
            worst[group] = max(worst.get(group, 0.0), maxdiff(feats[key], ref))
            compared += 1
    record("b.chain.features_arrays_compared", compared)
    record("b.chain.features_vs_fixture_max", max(worst.values()))
    record("b.chain.features_md5", md5_of(c["features"]))
    # the 23-step runner
    steps = L.steps
    results = steps.run_preprocessing(L.bao, 0, 10, threads=THREADS, progress=False, verbose=False)
    record("b.steps.adc_vs_fixture", maxdiff(results["load"]["adc"], case["adc"]))
    record("b.steps.grids_vs_fixture", max(maxdiff(results[n][k], case[k]) for n, k in
                                           (("range-grids", "grid512"), ("fine-grids-quarter", "grid1024"), ("fine-grids-eighth", "grid2048"))))
    maps, tokens, worst_map, worst_tok, n_arrays = {}, {}, 0.0, 0.0, 0
    for name in ("selection-maps", "bsm-stream", "coherence-streams", "coherence-streams-b", "channel-grouped-streams", "high-frequency-stream",
                 "fine-readings-dbp", "fine-readings-sbp", "fine-readings-grouped"):
        for go, entry in (results.get(name) or {}).get("maps", {}).items():
            maps.setdefault(go, {}).update(entry)
    for go, entry in maps.items():
        for name, value in entry.items():
            if name == "chest":
                continue
            key = {"xr_rx": f"grp/{go}/xr_rx", "xra_rx": f"grp/{go}/xra_rx", "sbp_c40": f"sbp/{go}"}.get(name, f"dbp/{go}/{name}")
            worst_map, n_arrays = max(worst_map, maxdiff(value, case["features"][key])), n_arrays + 1
    for window_s in (10, 20):
        merged = dict((results.get("beat-tokens") or {}).get(f"tok{window_s}", {}))
        merged.update((results.get("beat-tokens-fine") or {}).get(f"tok{window_s}", {}))
        for go, entry in merged.items():
            for name, value in entry.items():
                key = f"tok{window_s}/{go}/{name}"
                if key in case["features"]:
                    worst_tok, n_arrays = max(worst_tok, maxdiff(value, case["features"][key])), n_arrays + 1
    record("b.steps.maps_vs_fixture", worst_map)
    record("b.steps.tokens_vs_fixture", worst_tok)
    record("b.steps.arrays_compared", n_arrays)
    record("b.steps.loop_tokens_shape", list(results["loop-beat-tokens"]["loop10_W"].shape))
    record("b.steps.md5", md5_of(results))
    # the runner equals the direct chain
    both = [maxdiff(maps[0][name], feats[f"dbp/0/{name}"]) for name in ("m40", "bsm", "xr", "xra", "hf")]
    record("b.steps_vs_chain_max", max(both))


# ====================================================================================================== c: network forwards
def test_models(L):
    import torch
    from load import load_case
    torch.set_num_threads(THREADS)
    models = L.models
    beat_blocks = importlib.import_module(models.__name__ + ".beat_blocks")
    map_members = {"XSxikdO_sbp": (models.SbpMapCnnDistill, "head"), "PSxikdO_sbp": (models.SbpPrototypeMapDistill, "head"),
                   "PSxi_sbp": (models.SbpPrototypeMap, "head"), "BSXaDHn_dbp": (models.DbpMultiStreamCnn, "embed"),
                   "NXa2n_dbp": (models.DbpLearnedBinSelectorCnn, "embed"), "BSXaHA_dbp": (models.DbpSubBinAugmentedCnn, "embed")}
    beat_members = {"RBSt_Laug_sbp": models.SbpBeatTransformer10s, "RBS20t_sbp": models.SbpBeatTransformer20s,
                    "RBNdm_dbp": models.DbpBeatTransformerWasserstein}
    loaded = {name: cls.from_checkpoint(str(L.weights / f"{name}.pt")) for name, (cls, _) in map_members.items()}
    loaded.update({name: cls.from_checkpoint(str(L.weights / f"{name}.pt")) for name, cls in beat_members.items()})
    worst = {}
    outputs = {}
    for case_name in ("bao_L10", "bao_L20", "phat_L10"):
        c = load_case(case_name, adc=False)
        inputs, refs = c["inputs"], c["outputs"]
        for name, (cls, kind) in map_members.items():
            if f"{name}/z" not in inputs:
                continue
            net, _ = loaded[name]
            z = torch.tensor(np.asarray(inputs[f"{name}/z"]), dtype=torch.float32)
            xg = z[:, None].expand(-1, net.num_members, *z.shape[1:]).contiguous()
            with torch.no_grad():
                if kind == "head":
                    out, ref = net.predict_mmhg(xg), refs[f"{name}/head_out"]
                else:
                    out, ref = net.embed(xg), refs[f"{name}/embed_out"]
            out = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
            worst[f"{case_name}.{name}"] = maxdiff(out, ref)
            outputs[f"{case_name}/{name}"] = out
        for name in beat_members:
            net, stats = loaded[name]
            calls = sorted({tuple(k.split("/")[:3]) for k in inputs.keys() if k.startswith(f"{name}/") and k.endswith("/W")})
            for member, ctx, index in calls:
                p = f"{member}/{ctx}/{index}"
                block = beat_blocks.BeatBlock(np.asarray(inputs[f"{p}/W"]), np.asarray(inputs[f"{p}/m"]), np.asarray(inputs[f"{p}/tk"]),
                                              np.asarray(inputs[f"{p}/rr"]), np.asarray(inputs[f"{p}/T"]))
                out = net.predict(stats, block)
                worst[f"{case_name}.{p}"] = maxdiff(out, refs[f"{p}/raw_out"])
                outputs[f"{case_name}/{p}"] = np.asarray(out)
    record("c.n_forward_checks", len(worst))
    record("c.max_abs_diff_vs_fixture", max(worst.values()))
    record("c.worst_check", max(worst, key=worst.get))
    for name, value in worst.items():
        RESULTS[f"c.detail.{name}"] = value
    record("c.outputs_md5", md5_of(outputs))


# ====================================================================================================== d: scores
def synthetic_rows(L, n_members=12):
    """Held-out rows of three people (one with two recordings), all durations / targets, random components: input of the report code."""
    report, rng, rows = L.report, np.random.default_rng(0), []
    people = {"bao": (108.0, 74.0), "phat": (123.0, 77.5), "samchen": (146.5, 110.0)}
    for duration in (10, 20, 30):
        for target, tcol in (("sbp", 0), ("dbp", 1)):
            keys = sorted({s["key"] for s in report.network_specs(duration) if s["target"] == target and s["supported"]} | {"A3", "g1"})
            for person, label in people.items():
                for recording in ((person, person + "__P1") if person == "phat" else (person,)):
                    for m in range(3):
                        components = {key: label[tcol] + rng.normal(0, 4, n_members) for key in keys}
                        rows.append(dict(target=target, duration_s=duration, subject=person, recording=recording, root="5min", position="", start_s=float(m * duration),
                                         end_s=float(m * duration + duration), y=label[tcol], q=0.0, cen=112.0 if tcol == 0 else 74.0, n_seeds=n_members, components=components))
    for duration in (10, 20, 30):
        for target in ("sbp", "dbp"):
            chosen = report.chosen_rows(rows, target, duration)
            q = report.product_members(chosen, duration)
            for row, value in zip(chosen, q):
                row["q"], row["final_members"] = float(value.mean()), value
    return rows


def test_scores(L):
    scoring = L.scoring
    paths = sorted(L.reference.glob("v8.2_*_L*.csv"))
    for r in scoring.score_product_csvs(paths):
        tag = f"d.reference.{r['target']}.L{r['duration_s']}.{r['seed_batch']}"
        record(f"{tag}.mae", round(r["mae"], 6))
        record(f"{tag}.mae_halves", [round(r["mae_half_a"], 6), round(r["mae_half_b"], 6)])
        record(f"{tag}.rebuild_max_dev", float(f"{r['rebuild_max_dev']:.3g}"))
    for r in scoring.score_product_csvs(sorted((FIXTURES / "lopo_products").glob("lopo_*_L*.csv"))):
        tag = f"d.lopo.{r['target']}.L{r['duration_s']}"
        record(f"{tag}.mae", round(r["mae"], 6))
        record(f"{tag}.mae_without_samchen", round(r["mae_without_samchen"], 6))
    rows = synthetic_rows(L)
    train_labels = {"sbp": np.array([105.0, 110.0, 120.0]), "dbp": np.array([70.0, 75.0, 80.0])}
    rep = L.report.test_report(rows, train_labels)
    text = L.report.format_report(rep, per_member=True, per_person=True)
    record("d.report.n_rows", [len(rep["networks"]), len(rep["readouts"]), len(rep["products"])])
    record("d.report.n_person_rows_gt0", len(rep["persons"]) > 0)
    record("d.report.text_md5", hashlib.md5(text.encode()).hexdigest())
    record("d.report.product_maes", [round(r["mae"], 6) for r in rep["products"]])
    # metric definitions, recomputed by hand for one series; ensemble metrics from the aggregated prediction, never an average of member MAEs
    chosen = L.report.chosen_rows(rows, "sbp", 20)
    row = next(r for r in rep["networks"] if r["target"] == "sbp" and r["duration_s"] == 20 and r["internal"] == "XSxikdO_sbp")
    matrix = L.report.component(chosen, "XSxikdO_sbp")
    persons = np.array([r["subject"] for r in chosen])
    y = np.array([r["y"] for r in chosen])
    error = matrix.mean(1) - y
    by_person = [np.abs(error[persons == p]).mean() for p in sorted(set(persons))]
    record("d.metrics.mae_is_subject_balanced", abs(row["mae"] - float(np.mean(by_person))) < 1e-9)
    record("d.metrics.rmse_is_pooled", abs(row["rmse"] - float(np.sqrt(np.mean(error ** 2)))) < 1e-9)
    record("d.metrics.me_sd_pooled", abs(row["me"] - float(error.mean())) < 1e-9 and abs(row["sd"] - float(error.std(ddof=1))) < 1e-9)
    record("d.metrics.n_measurements", row["n_measurements"] == len(chosen))
    record("d.metrics.ensemble_is_not_mean_of_member_maes", abs(row["mae"] - float(np.mean([m["mae"] for m in row["members"]]))) > 1e-6)
    # dynamic number of members (no hard-coded 12): 5 members -> 5 member lines
    five = L.report.test_report(synthetic_rows(L, 5), train_labels)
    record("d.members.dynamic_count", [len(r["members"]) for r in five["networks"][:2]] == [5, 5] and "Member 4" in L.report.format_report(five, per_member=True)
           and "Member 5" not in L.report.format_report(five, per_member=True))
    # network_specs: nine architectures at every length, 20-s beat network N/A at 10 s, protocols
    protocols = {d: {s["name"]: (s["protocol"] if s["supported"] else "N/A") for s in L.report.network_specs(d)} for d in (10, 20, 30)}
    for d in (10, 20, 30):
        record(f"d.specs.{d}.n_networks", len(protocols[d]))
    record("d.specs.protocols", {d: sorted(protocols[d].items()) for d in (10, 20, 30)})
    # stored predictions: report rebuilt from the CSV equals the report of the rows (from-csv)
    with tempfile.TemporaryDirectory(dir=os.environ.get("REGRESSION_TMP")) as tmp:
        path = Path(tmp) / "predictions.csv"
        L.report.save_predictions(rows, path)
        again = L.report.test_report(L.report.load_predictions(path), None)
        record("d.from_csv.product_maes_equal", [round(r["mae"], 6) for r in again["products"]] == [round(r["mae"], 6) for r in rep["products"]])
        record("d.from_csv.network_maes_equal", bool(np.allclose([r["mae"] for r in again["networks"]], [r["mae"] for r in rep["networks"]], atol=1e-5, equal_nan=True)))
        L.report.save_report(rep, tmp, "t")
        header = (Path(tmp) / "t.csv").read_text().splitlines()[0]
        record("d.csv.long_format", "member" in header and "rmse" in header and "protocol" in header)


# ====================================================================================================== e: read-out fitting
def test_readouts(L):
    stored_stats = json.loads((L.weights / "stats.json").read_text())
    stored = np.load(L.weights / "G1_ridge.npz", allow_pickle=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get("REGRESSION_TMP")) as tmp:
        tmp = Path(tmp)
        for source in L.weights.glob("*"):
            if source.suffix == ".pt" or source.name.endswith("_z.npz"):
                (tmp / source.name).symlink_to(source)             # scratch folder only; fit_readouts writes new files next to them
        t0 = time.time()
        L.readouts.fit_readouts(tmp, L.reference / "member_lopo", lambda s: None)
        new_stats = json.loads((tmp / "stats.json").read_text())
        new = np.load(tmp / "G1_ridge.npz", allow_pickle=True)
        record("e.seconds", round(time.time() - t0))
        record("e.g1.alpha", float(new["alpha"]))
        record("e.g1.alpha_stored", float(stored["alpha"]))
        record("e.g1.lambda_set", sorted(set(float(x) for x in new["lam"])))
        record("e.g1.w_vs_stored_max", maxdiff(new["w"], stored["w"]))
        record("e.g1.b_vs_stored_max", maxdiff(new["b"], stored["b"]))
        record("e.g1.w_md5", md5_of({"w": new["w"], "b": new["b"], "mu": new["mu"], "sd": new["sd"]}))
        for d in ("10", "20", "30"):
            record(f"e.a3.{d}.weights", [round(x, 6) for x in new_stats["a3"][d]["weights"]])
            record(f"e.a3.{d}.stored", [round(x, 6) for x in stored_stats["a3"][d]["weights"]])
            record(f"e.a3.{d}.weights_equal_stored", bool(new_stats["a3"][d]["weights"] == stored_stats["a3"][d]["weights"]))


# ====================================================================================================== f: tiny CPU training
TINY = dict(steps=6, batch_size=8, warmup_steps=1, swa_every=1, batch_norm_refresh_batches=2)       # the `demo` sizes
TRAIN_NETWORKS = ("sbp-prototype-map", "sbp-map-cnn-distill", "sbp-beat-transformer-10s", "dbp-multistream-cnn", "dbp-learned-bin-selector-cnn")


def state_md5(fit):
    import torch
    h = hashlib.md5()
    state = fit.checkpoint["state"]
    for key in sorted(state):
        h.update(key.encode())
        h.update(np.ascontiguousarray(state[key].detach().cpu().float().numpy()).tobytes())
    if fit.check_table is not None:
        h.update(np.ascontiguousarray(fit.check_table[[c for c in fit.check_table.columns if c.startswith("p")]].to_numpy(np.float64)).tobytes())
    return h.hexdigest()


def mini_setup(L):
    import torch
    torch.set_num_threads(THREADS)
    store = L.ds.FeatureStore(FIXTURES / "mini_features")
    labels = L.ds.read_labels(L.roots[0])
    return store, labels


def train_once(L, name, store, labels, holdout=None):
    import torch
    return L.train.train_network(name, store, labels, holdout, torch.device("cpu"), 0, 2, log=lambda s: None, recipe_changes=TINY)


def test_training(L):
    store, labels = mini_setup(L)
    record("f.sessions", store.sessions())
    for name in TRAIN_NETWORKS:
        t0 = time.time()
        first, second = state_md5(train_once(L, name, store, labels)), state_md5(train_once(L, name, store, labels))
        record(f"f.{name}.state_md5", first)
        record(f"f.{name}.repeat_identical", first == second)
        record(f"f.{name}.seconds", round((time.time() - t0) / 2, 1))


# ====================================================================================================== g: split / leakage
class GuardStore:
    """FeatureStore wrapper that records which sessions are read and refuses the forbidden one."""

    def __init__(self, store, forbidden):
        self.store, self.forbidden, self.accessed = store, forbidden, set()

    def __getattr__(self, name):
        attribute = getattr(self.store, name)
        if name in ("get", "file", "loop_tokens", "starts", "windows_at_step") and callable(attribute):
            def guarded(session, *a, **k):
                self.accessed.add(session)
                if session == self.forbidden:
                    raise AssertionError(f"forbidden session {session} was read")
                return attribute(session, *a, **k)
            return guarded
        return attribute


def test_split(L):
    ds, train = L.ds, L.train
    test_people = list(L.config["split"]["test_people"])
    labels = ds.read_labels()                                       # both data roots
    recordings = L.recordings_of_roots()
    train_names, test_names = ds.split_recordings(recordings, test_people)
    subject_of = {r.name: labels.loc[r.name].subject for r in recordings}
    train_subjects, test_subjects = {subject_of[n] for n in train_names}, {subject_of[n] for n in test_names}
    record("g.i.n_recordings", [len(train_names), len(test_names)])
    record("g.i.test_subjects", sorted(test_subjects))
    record("g.i.disjoint_subjects", not (train_subjects & test_subjects))
    record("g.i.every_recording_of_a_test_person_is_test", all((subject_of[r.name] in test_people) == (r.name in test_names) for r in recordings))
    record("g.i.ha_9points_all_on_train_side", all(n in train_names for n in subject_of if subject_of[n] == "ha"))
    record("g.i.recordings_from_both_roots", sorted({r.folder.parent.name for r in recordings}))
    # (ii) networks: train with the test person held out; the test person's features and labels must never be touched
    store, mini_labels = mini_setup(L)
    forbidden = next(s for s in store.sessions() if "Phat" in s)
    other = next(s for s in store.sessions() if "Bao" in s)
    for name in ("sbp-prototype-map", "sbp-beat-transformer-10s", "dbp-multistream-cnn"):
        guard = GuardStore(store, forbidden)
        poisoned = mini_labels.copy()
        poisoned.loc[forbidden, ["sbp", "dbp", "sbp1", "dbp1", "sbp2", "dbp2"]] = np.nan
        import torch
        fit = L.train.train_network(name, guard, poisoned, ["phat"], torch.device("cpu"), 0, 2, log=lambda s: None, recipe_changes=TINY)
        clean = state_md5(train_once(L, name, store, mini_labels, ["phat"]))
        record(f"g.ii.{name}.test_session_never_read", forbidden not in guard.accessed and other in guard.accessed)
        record(f"g.ii.{name}.same_weights_with_test_labels_NaN", state_md5(fit) == clean)
        centre = float(fit.checkpoint["cen"])
        expected = float(mini_labels.loc[other, L.recipes.RECIPES[name].target])
        record(f"g.ii.{name}.centre_is_train_people_only", abs(centre - expected) < 1e-9)
        record(f"g.ii.{name}.people_in_checkpoint", sorted(fit.checkpoint["people"]))
    # unlabelled mean-teacher pool must skip the test people
    class FakeStore:
        def trial_sessions(self):
            return ["trial_Bao_x", "trial_Phat_x", "trial_YingLi_x", "trial_Manh_x"]

        def get(self, name, key):
            return np.zeros(3) if key.startswith("start") else np.zeros((3, 12, 18, 40))
    pool = ds.build_unlabelled_pool(FakeStore(), L.recipes.RECIPES["dbp-multistream-cnn"], {"phat", "yingli", "farchan"})
    record("g.ii.unlabelled_pool_sessions", sorted(set(pool.table.frame.session)))
    # (iii) the whole split flow with every training call recorded (training itself stubbed out; nothing is written into the tree)
    calls, proxy_people, readouts = [], [], []
    scratch = Path(tempfile.mkdtemp(dir=os.environ.get("REGRESSION_TMP")))
    fake_fit = type("F", (), dict(trained=type("T", (), dict(seconds=0.0))(), checkpoint={}, check_table=None, embeddings=None))()

    def fake_train_network(name, st, lb, holdout=None, *a, **k):
        calls.append((name, list(holdout or [])))
        return fake_fit

    def fake_train_or_reuse(name, out_dir, st, lb, holdout, device, seed0, n_members, overwrite, log=print, recipe_changes=None, with_check=True):
        calls.append((name, list(holdout or [])))
        return True

    runs, lopo = L.train_runs, L.lopo                      # the split run and the proxy machinery (both are `training` in an older layout)
    proxy_predictions = lambda trained, tag, st, lb, people, dev: proxy_people.append((tag, list(people))) or {}      # noqa: E731
    patch = [(runs, "split_folder", lambda: scratch), (runs, "train_or_reuse", fake_train_or_reuse), (train, "train_network", fake_train_network),
             (lopo, "proxy_predictions", proxy_predictions), (runs, "fit_fold_readouts", lambda *a, **k: readouts.append((a, k))),
             (runs, "readouts_fingerprint", lambda *a, **k: {}), (lopo, "_atomic_savez", lambda *a, **k: None),
             (lopo, "training_fingerprint", lambda *a, **k: {}), (runs, "file_sha256", lambda path: "none"), (lopo, "file_sha256", lambda path: "none"),
             (runs, "write_fingerprint", lambda *a, **k: None), (lopo, "write_fingerprint", lambda *a, **k: None)]
    if hasattr(runs, "ensure_features"):
        patch.append((runs, "ensure_features", lambda log=print: None))                       # the real features exist; nothing to process in this stubbed flow
    original = [(module, k, getattr(module, k)) for module, k, _ in patch]
    original_open_store = train.ds.open_store
    for module, k, v in patch:
        setattr(module, k, v)
    stub_store = type("S", (), dict(sessions=lambda self: [r.name for r in recordings], cache_blocks=False))()
    train.ds.open_store = lambda: stub_store
    try:
        runs.train_split(device="cpu", n_seeds=2)
    finally:
        for module, k, v in reversed(original):
            setattr(module, k, v)
        train.ds.open_store = original_open_store
    train_people = sorted(set(labels.subject) - set(test_people))
    networks = [(n, h) for n, h in calls if len(h) == len(test_people)]
    proxies = [(n, h) for n, h in calls if len(h) == len(test_people) + 1]
    record("g.iii.networks_trained", len(networks))
    record("g.iii.every_network_holds_out_exactly_the_test_people", all(set(h) == set(test_people) for _, h in networks) and len(networks) == 9)
    record("g.iii.n_proxy_trainings", len(proxies))
    record("g.iii.every_proxy_excludes_all_test_people", all(set(test_people) <= set(h) for _, h in proxies))
    record("g.iii.proxy_extra_person_is_a_train_person", all(set(h) - set(test_people) <= set(train_people) for _, h in proxies))
    record("g.iii.proxies_cover_each_train_person_once_per_tag", sorted(h[-1] for n, h in proxies if n == "sbp-prototype-map") == train_people)
    record("g.iii.proxies_predict_train_people_only", all(set(p) <= set(train_people) for _, p in proxy_people))
    record("g.iii.readouts_fitted_with_test_people_held_out", len(readouts) == 1 and all(set(k["held_out"]) == set(test_people) for _, k in readouts))
    record("g.iii.readouts_fitted_on_train_people", len(readouts) == 1 and all(set(k["train_people"]) == set(train_people) for _, k in readouts))


# ====================================================================================================== h: held-out path vs the previous implementation
def test_heldout(L):
    """held-out path on the mini Bao feature file with the deployed weights: products / components identical to the previous implementation; networks alone == networks of the deployed code."""
    import torch
    mini = FIXTURES / "mini_features"
    settings = L.settings
    settings.FEATURES_DIR = mini                                                        # read-only use of the 30-s excerpts of the fixtures
    with tempfile.TemporaryDirectory(dir=os.environ.get("REGRESSION_TMP")) as tmp:
        rows = L.evaluation.predict_held_out(L.weights, "bao", (10, 20, 30), "cpu", cache_dir=Path(tmp) / "cache", overwrite=True)
    rows = [r for r in rows if r["recording"] == "20261105_Bao_lan1"]
    record("h.in_sample_note", "deployed weights saw Bao: IN-SAMPLE numbers, used only to compare two implementations")
    record("h.n_rows", len(rows))
    reference = json.loads((FIXTURES / "heldout_mini_before.json").read_text())["rows"]
    new = {(r["target"], r["duration_s"], r["start_s"]): r for r in rows}
    worst_q = worst_component = 0.0
    compared = 0
    for old in reference:
        row = new[(old["target"], old["duration_s"], old["start_s"])]
        worst_q = max(worst_q, abs(old["q"] - row["q"]))
        for key, values in old["components"].items():
            name = (L.recipes.DURATIONS[old["duration_s"]]["sbp_beat_member"] if key == "sbp_beat" else "RBNdm_dbp" if key == "dbp_beat"
                    else key[5:] if key.startswith("head_") else key)
            worst_component = max(worst_component, float(np.abs(np.array(values) - row["components"][name]).max()))
            compared += 1
    record("h.vs_previous.rows_compared", len(reference))
    record("h.vs_previous.components_compared", compared)
    record("h.vs_previous.max_abs_diff_final_q", worst_q)
    record("h.vs_previous.max_abs_diff_components", worst_component)
    record("h.q_first_rows", [round(r["q"], 6) for r in rows[:6]])
    record("h.measurement_counts", {d: len({r["start_s"] for r in rows if r["duration_s"] == d}) for d in (10, 20, 30)})
    # networks alone (ensemble.run_network, constants from the checkpoints) == the networks run by the deployed code (ensemble.run_networks, constants from stats.json)
    store = L.ds.FeatureStore(mini)
    features = L.ds.store_features(store, "20261105_Bao_lan1")
    ens, deployed = L.ens.load_networks(L.weights, [r.internal_name for r in L.recipes.RECIPES.values()]), L.ens.load_ensemble(L.weights)
    raw10 = L.ens.run_networks(features, 10, deployed, "cpu", sbp_map_readings=(0, -1, 1), with_heads=True)
    raw20 = L.ens.run_networks(features, 20, deployed, "cpu")
    diffs = {}
    for name in ("XSxikdO_sbp", "PSxikdO_sbp"):
        diffs[name] = maxdiff(L.ens.run_network(name, features, ens, "cpu")["out"], raw10[name])
    diffs["PSxi_sbp"] = maxdiff(L.ens.run_network("PSxi_sbp", features, ens, "cpu")["out"], raw20["PSxi_sbp"])
    z = {}
    for name in L.ens.DBP_MAP_MEMBERS:
        out = L.ens.run_network(name, features, ens, "cpu")
        diffs["head_" + name] = maxdiff(out["head"], raw10["head_" + name])
        z[name] = out["z"]
    diffs["g1"] = maxdiff(L.ens.g1_from_embeddings(deployed, z), raw10["g1"])
    diffs["RBNdm_dbp"] = maxdiff(L.ens.run_network("RBNdm_dbp", features, ens, "cpu")["out"], raw10["dbp_beat"])
    diffs["RBSt_Laug_sbp"] = maxdiff(L.ens.run_network("RBSt_Laug_sbp", features, ens, "cpu")["out"], raw10["sbp_beat"])
    diffs["RBS20t_sbp"] = maxdiff(L.ens.run_network("RBS20t_sbp", features, ens, "cpu")["out"], raw20["sbp_beat"])
    record("h.run_network_vs_run_networks.max_abs_diff", diffs)


# ====================================================================================================== synthetic dataset, config switching
TMP = HERE / "scratch"                              # scratch output of the tests (not part of the handover)
TINY_RECIPE = dict(steps=6, batch_size=8, warmup_steps=1, swa_every=1, batch_norm_refresh_batches=2)
STATE = {}


def synthetic(L):
    """The synthetic dataset (built once per run)."""
    if "syn" not in STATE:
        import shutil
        import synthetic as syn_module
        STATE["syn"] = syn_module.build(TMP / "syn")
        for old in list(TMP.glob("s_*")) + [TMP / "split_default", TMP / "hidden_models"]:             # outputs of an earlier run belong to the old dataset
            shutil.rmtree(old, ignore_errors=True)
    return STATE["syn"]


def use_config(L, **blocks):
    """Write a config (the tree's config.yaml + the synthetic dataset + CPU devices + `blocks` {section: {key: value}}) and load it (`MMWAVE_CONFIG`)."""
    syn = synthetic(L)
    cfg = tree_config(L.tree)
    cfg["data"]["roots"] = [str(r) for r in syn["roots"]]
    cfg["paths"]["features"] = str(syn["features"])
    cfg["split"].update(output=str(TMP / "split_default"), test_people=["te", "tf", "tg"])
    cfg["train"].update(device="cpu", seeds=2, overwrite=False)
    cfg["evaluate"].update(device="cpu")
    cfg.setdefault("process", {})["auto"] = False                            # the synthetic recordings have no raw data: never process them
    if not blocks.pop("default_batch", False):
        for entry in cfg["models"].values():                              # the tiny test recipes use batch 8 (models.<name>.batch_size would override them)
            entry["batch_size"] = TINY_RECIPE["batch_size"]
    cfg["predict"].update(device="cpu")
    for section, values in blocks.items():
        if isinstance(values, dict) and isinstance(cfg.get(section), dict):
            cfg[section].update(values)
        else:
            cfg[section] = values
    path = TMP / "cfg.yaml"
    TMP.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    os.environ["MMWAVE_CONFIG"] = str(path)
    importlib.reload(L.settings)
    return cfg


def restore_config(L):
    """Back to the tree's own config (with CPU devices)."""
    os.environ["MMWAVE_CONFIG"] = str(TMP / "cfg_tree.yaml")
    importlib.reload(L.settings)


@contextlib.contextmanager
def tiny(L):
    """Training recipes with the `demo` sizes (6 steps) for every network of `core.training` (checks that train / evaluate the real code path)."""
    original = L.train.RECIPES
    L.train.RECIPES = {name: dataclasses.replace(recipe, **TINY_RECIPE) for name, recipe in original.items()}
    try:
        yield
    finally:
        L.train.RECIPES = original


@contextlib.contextmanager
def counting(owner, name, log, label):
    """Record `label(*args, **kwargs)` of every call of `owner.<name>` (the call itself is made normally)."""
    original = getattr(owner, name)

    def wrapper(*args, **kwargs):
        log.append(label(*args, **kwargs))
        return original(*args, **kwargs)
    setattr(owner, name, wrapper)
    try:
        yield
    finally:
        setattr(owner, name, original)


def captured(function, *args, **kwargs):
    """(result, text printed on the screen)"""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result = function(*args, **kwargs)
    return result, buffer.getvalue()


def weights_md5(path):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=False)["state"]
    h = hashlib.md5()
    for key in sorted(state):
        h.update(key.encode())
        h.update(np.ascontiguousarray(state[key].detach().cpu().float().numpy()).tobytes())
    return h.hexdigest()


def run_entry(L, module, **checks):
    """`<module>.main()` of an entry script (train / evaluate / predict) with the screen output captured."""
    entry = importlib.import_module(module)
    return captured(entry.main)


def report_json(folder, stem):
    return json.loads((Path(folder) / f"{stem}.json").read_text())


def series(table, kind="networks"):
    return {(r["duration_s"], r["target"], r["network"]): r for r in table[kind]}


# ====================================================================================================== i: training ONE architecture
def test_individual(L):
    """train.py with train.models = one architecture: only that network (+ its 30-s teacher) is trained, then evaluated per member and as seed ensemble."""
    import torch
    torch.set_num_threads(THREADS)
    with tiny(L):
        # ---- i.1 one SBP architecture
        split = TMP / "s_sbp"
        use_config(L, train=dict(models="sbp-prototype-map"), split=dict(output=str(split)))
        nets, maps = [], []
        with counting(L.train, "train_network", nets, lambda name, store, labels, holdout=None, *a, **k: (name, sorted(holdout or []))), \
                counting(L.train, "train_map_members", maps, lambda recipe, windows, *a, **k: (recipe.name, recipe.distillation_weight, len(windows.maps))):
            _, text = run_entry(L, "train")
        files = sorted(p.name for p in (split / "models").iterdir())
        record("i.sbp.train_network_calls", nets)
        record("i.sbp.map_trainings", maps)
        record("i.sbp.files", files)
        record("i.sbp.no_proxy_no_readouts", not (split / "pairs").exists() and not (split / "models" / "stats.json").exists())
        table = report_json(split, "test_report_sbp-prototype-map")
        row = table["networks"][0]
        record("i.sbp.report_rows", [len(table["networks"]), len(table["readouts"]), len(table["products"]), table["durations"]])
        record("i.sbp.row", [row["network"], row["protocol"], row["n_measurements"], len(row["members"]), row["status"]])
        record("i.sbp.member_lines_printed", all(t in text for t in ("Member 0", "Member 1", "Seed Ensemble", "MEASUREMENT 10 s")) and "MEASUREMENT 20 s" not in text)
        record("i.sbp.recordings_listed", all(t in text for t in ("20261201_Te_lan1 (5min)", "20261202_Tf_lan1__P1 (9points)", "20261202_Tf_lan1__P2 (9points)"))
               and "NOT used: 20261201_Tg_lan1" in text)
        ckpt = torch.load(split / "models" / "PSxi_sbp.pt", map_location="cpu", weights_only=False)
        record("i.sbp.checkpoint_members_seeds_people", [ckpt["G"], ckpt["seeds"], sorted(ckpt["people"])])
        fp = json.loads((split / "models" / "PSxi_sbp.pt.fp.json").read_text())
        record("i.sbp.fingerprint", [fp["num_members"], fp["seed0"], fp["group_seed"], fp["input_s"], fp["teacher_s"], fp["held_out"]])
        record("i.sbp.native_duration_only", sorted({r["duration_s"] for r in table["networks"]}) == [10])
        md5_seed0 = weights_md5(split / "models" / "PSxi_sbp.pt")
        # ---- i.2 reuse / overwrite (train.overwrite)
        nets.clear()
        with counting(L.train, "train_network", nets, lambda name, *a, **k: name):
            _, text = run_entry(L, "train")
        record("i.reuse.no_retraining", nets == [] and "reused" in text)
        use_config(L, train=dict(models="sbp-prototype-map", overwrite=True), split=dict(output=str(split)))
        nets.clear()
        with counting(L.train, "train_network", nets, lambda name, *a, **k: name):
            run_entry(L, "train")
        record("i.overwrite.retrained", nets == ["sbp-prototype-map"])
        record("i.overwrite.same_seed_same_weights", weights_md5(split / "models" / "PSxi_sbp.pt") == md5_seed0)
        # ---- i.3 seed0 and members come from the config
        split3 = TMP / "s_seed3"
        use_config(L, train=dict(models="sbp-prototype-map", seed0=3, seeds=3), split=dict(output=str(split3)))
        run_entry(L, "train")
        ckpt3 = torch.load(split3 / "models" / "PSxi_sbp.pt", map_location="cpu", weights_only=False)
        fp3 = json.loads((split3 / "models" / "PSxi_sbp.pt.fp.json").read_text())
        record("i.seed0.checkpoint", [ckpt3["G"], ckpt3["seeds"], fp3["group_seed"], fp3["seed0"]])
        record("i.seed0.weights_differ_from_seed0_0", weights_md5(split3 / "models" / "PSxi_sbp.pt") != md5_seed0)
        record("i.seed0.three_member_lines", "Member 2" in (split3 / "test_report_sbp-prototype-map.md").read_text())
        # ---- i.4 distillation architecture: its 30-s teacher is trained, nothing else
        split4 = TMP / "s_distill"
        use_config(L, train=dict(models="sbp-prototype-map-distill"), split=dict(output=str(split4)))
        maps.clear()
        nets.clear()
        with counting(L.train, "train_network", nets, lambda name, *a, **k: name), \
                counting(L.train, "train_map_members", maps, lambda recipe, windows, *a, **k: (recipe.name, recipe.distillation_weight, len(windows.maps))):
            run_entry(L, "train")
        record("i.distill.train_network_calls", nets)
        record("i.distill.map_trainings_teacher_then_student", [(m[0], m[1]) for m in maps])
        record("i.distill.teacher_has_fewer_windows_30s", maps[0][2] < maps[1][2])
        record("i.distill.files", sorted(p.name for p in (split4 / "models").iterdir()))
        # ---- i.5 one DBP architecture: head only, no other DBP network, no G1
        split5 = TMP / "s_dbp"
        use_config(L, train=dict(models="dbp-multistream-cnn"), split=dict(output=str(split5)))
        nets.clear()
        with counting(L.train, "train_network", nets, lambda name, *a, **k: name):
            _, text = run_entry(L, "train")
        table = report_json(split5, "test_report_dbp-multistream-cnn")
        row = table["networks"][0]
        record("i.dbp.train_network_calls", nets)
        record("i.dbp.files", sorted(p.name for p in (split5 / "models").iterdir()))
        record("i.dbp.row", [row["network"], row["protocol"], row["n_measurements"], len(row["members"]), "head only" in row["note"]])
        record("i.dbp.no_g1", not (split5 / "models" / "G1_ridge.npz").exists() and "G1 ridge" not in text.split("MEASUREMENT")[1])
        # ---- i.6 the 20-s beat network is evaluated at its native 20 s
        split6 = TMP / "s_beat20"
        use_config(L, train=dict(models="sbp-beat-transformer-20s"), split=dict(output=str(split6)))
        run_entry(L, "train")
        table = report_json(split6, "test_report_sbp-beat-transformer-20s")
        record("i.beat20.durations_rows", [table["durations"], [(r["duration_s"], r["n_measurements"], len(r["members"])) for r in table["networks"]]])
        # ---- i.7 a list of two names
        split7 = TMP / "s_two"
        use_config(L, train=dict(models=["sbp-map-cnn-distill", "dbp-learned-bin-selector-cnn"]), split=dict(output=str(split7)))
        nets.clear()
        with counting(L.train, "train_network", nets, lambda name, *a, **k: name):
            run_entry(L, "train")
        record("i.list.trained", nets)
        record("i.list.report_durations", report_json(split7, "test_report_sbp-map-cnn-distill+dbp-learned-bin-selector-cnn")["durations"])
        # ---- i.7b batch size from the YAML reaches the training (and a change makes the checkpoint stale)
        split8 = TMP / "s_batch"
        cfg = use_config(L, train=dict(models="sbp-prototype-map"), split=dict(output=str(split8)))
        cfg["models"]["sbp-prototype-map"]["batch_size"] = 4
        use_config(L, train=dict(models="sbp-prototype-map"), split=dict(output=str(split8)), models=cfg["models"])
        run_entry(L, "train")
        fp8 = json.loads((split8 / "models" / "PSxi_sbp.pt.fp.json").read_text())
        record("i.batch_size.yaml_value_trained", fp8["recipe"]["batch_size"] == 4)
        cfg["models"]["sbp-prototype-map"]["batch_size"] = 6
        use_config(L, train=dict(models="sbp-prototype-map"), split=dict(output=str(split8)), models=cfg["models"])
        try:
            run_entry(L, "train")
            record("i.batch_size.change_makes_checkpoint_stale", False)
        except SystemExit as error:
            record("i.batch_size.change_makes_checkpoint_stale", "batch_size" in str(error))
        # ---- i.8 a stale checkpoint is refused (other members) unless train.overwrite
        use_config(L, train=dict(models="sbp-prototype-map", seeds=3), split=dict(output=str(split)))
        try:
            run_entry(L, "train")
            record("i.stale.refused_without_overwrite", False)
        except SystemExit as error:
            record("i.stale.refused_without_overwrite", "does not match" in str(error) and "num_members" in str(error))
    restore_config(L)


# ====================================================================================================== j: train ALL nine + three reports
def ensure_all_nine(L):
    """train.py with train.models = all on the synthetic dataset (once per run); -> (folder, screen text, train_network calls)."""
    if "all_nine" in STATE:
        return STATE["all_nine"]
    split = TMP / "s_all"
    with tiny(L):
        use_config(L, train=dict(models="all"), split=dict(output=str(split)))
        calls = []
        with counting(L.train, "train_network", calls, lambda name, store, labels, holdout=None, *a, **k: (name, sorted(holdout or []))):
            _, text = run_entry(L, "train")
    STATE["all_nine"] = (split, text, calls)
    return STATE["all_nine"]


def test_all_nine(L):
    """train.py with train.models = all: nine networks, proxies without the test people, A3 / G1 from the train people, three reports at 10 / 20 / 30 s."""
    split, text, calls = ensure_all_nine(L)
    test, train_people = ["te", "tf", "tg"], ["pa", "pb", "pc", "pd"]
    record("j.train_network_calls", len(calls))
    record("j.every_training_excludes_the_test_people", all(set(test) <= set(h) for _, h in calls))
    record("j.networks_without_extra_person", sum(1 for _, h in calls if h == test))
    record("j.proxy_trainings_each_train_person_once_per_tag", sorted(next(iter(set(h) - set(test))) for n, h in calls if len(h) == 4 and n == "sbp-prototype-map") == train_people)
    models = sorted(p.name for p in (split / "models").iterdir() if p.suffix in (".pt", ".json", ".npz") and not p.name.endswith("fp.json"))
    record("j.model_files", models)
    stats = json.loads((split / "models" / "stats.json").read_text())
    record("j.readouts_train_people_only", [stats["training_people"], sorted(stats["a3"]), stats["a3"]["20"]["members"]])
    record("j.a3_weights_sum_to_one", all(abs(sum(stats["a3"][d]["weights"]) - 1) < 1e-9 for d in stats["a3"]))
    table = report_json(split, "test_report")
    record("j.durations", table["durations"])
    for d in (10, 20, 30):
        nets = [r for r in table["networks"] if r["duration_s"] == d]
        record(f"j.{d}.counts_networks_readouts_products", [len(nets), len([r for r in table["readouts"] if r["duration_s"] == d]),
                                                           len([r for r in table["products"] if r["duration_s"] == d])])
        record(f"j.{d}.n_measurements", sorted({r["n_measurements"] for r in nets if r["status"] == "ok"} | {r["n_measurements"] for r in table["products"] if r["duration_s"] == d}))
        record(f"j.{d}.members_of_every_network", sorted({len(r["members"]) for r in nets if r["status"] == "ok"}))
        record(f"j.{d}.na", [(r["network"], r["note"]) for r in nets if r["status"] == "N/A"])
    record("j.three_reports_printed", all(f"MEASUREMENT {d} s: networks" in text for d in (10, 20, 30)) and text.index("MEASUREMENT 10 s") < text.index("MEASUREMENT 20 s")
           < text.index("MEASUREMENT 30 s"))
    record("j.members_and_ensemble_printed", all(t in text for t in ("Member 0", "Member 1", "Seed Ensemble", "A3 / G1 read-outs and final ensemble", "final ensemble SBP",
                                                                      "final ensemble DBP", "G1 ridge part", "A3 map part")))
    record("j.files_csv_json_md_predictions", all((split / name).exists() for name in ("test_report.csv", "test_report.json", "test_report.md", "predictions.csv")))
    record("j.csv_has_member_rows", sum(1 for line in (split / "test_report.csv").read_text().splitlines() if line.split(",")[7] not in ("member", "seed ensemble")) > 0)
    record("j.table_protocols", {d: sorted((r["network"], r["protocol"]) for r in table["networks"] if r["duration_s"] == d and r["target"] == "sbp") for d in (10, 20, 30)})


# ====================================================================================================== k: standalone evaluation
def evaluate_call(L, **overrides):
    cfg = dict(models="all", duration="all", device="cpu", people="all", per_member=True, per_person=True, overwrite=False)
    cfg.update(overrides)
    return captured(L.evaluation.split_evaluation, cfg["models"], cfg["duration"], cfg["device"], cfg["people"], cfg["per_member"], cfg["per_person"], cfg["overwrite"])


def test_standalone(L):
    """evaluate.py: one architecture at every length, N/A rule, head only, from-csv, identical measurement sets."""
    split, _, _ = ensure_all_nine(L)
    use_config(L, split=dict(output=str(split)))
    full, _ = evaluate_call(L)
    # a 10-s SBP beat network: deployed at 10 s, standalone mean of the windows at 20 / 30 s
    table, text = evaluate_call(L, models="sbp-beat-transformer-10s")
    rows = {r["duration_s"]: r for r in table["networks"]}
    record("k.beat10.protocols", {d: (r["protocol"], r["n_measurements"], r["status"]) for d, r in rows.items()})
    cache = np.load(split / "predictions" / "RBSt_Laug_sbp" / "20261201_Te_lan1.npz")["out"]                       # (5, 3 windows, G)
    values = {}
    import csv
    for line in csv.DictReader(open(split / "predictions_sbp-beat-transformer-10s.csv")):
        if line["component"] == "RBSt_Laug_sbp" and line["recording"] == "20261201_Te_lan1" and line["member"] != "ensemble":
            values.setdefault((int(line["duration_s"]), float(line["start_s"])), {})[int(line["member"])] = float(line["prediction"])
    manual = {d: cache[:, :d // 10].mean((0, 1)) for d in (10, 20, 30)}
    record("k.beat10.mean_of_windows_equals_manual", all(abs(values[(d, 0.0)][g] - manual[d][g]) < 1e-5 for d in (10, 20, 30) for g in range(cache.shape[2])))
    # the 20-s beat network: N/A at 10 s (not padded), deployed at 20 / 30 s
    table, text = evaluate_call(L, models="sbp-beat-transformer-20s")
    rows = {r["duration_s"]: r for r in table["networks"]}
    record("k.beat20.protocols", {d: (r["protocol"], r["status"], r["n_measurements"]) for d, r in rows.items()})
    record("k.beat20.na_reason", rows[10]["note"])
    record("k.beat20.na_printed", "N/A" in text and "needs a 20-s token window" in text)
    # a DBP map network alone: its head, no other network and no G1 is needed (the other checkpoints are moved away)
    hidden = TMP / "hidden_models"
    hidden.mkdir(exist_ok=True)
    for path in (split / "models").iterdir():
        if path.name != "NXa2n_dbp.pt" and path.name != "NXa2n_dbp.pt.fp.json" and not path.name.startswith("NXa2n"):
            path.rename(hidden / path.name)
    runs = []
    try:
        with counting(L.ens, "run_network", runs, lambda name, *a, **k: name):
            table, text = evaluate_call(L, models="dbp-learned-bin-selector-cnn", overwrite=True)
    finally:
        for path in hidden.iterdir():
            path.rename(split / "models" / path.name)
    rows = {r["duration_s"]: r for r in table["networks"]}
    record("k.dbp_head.networks_run", sorted(set(runs)))
    record("k.dbp_head.protocols", {d: (r["protocol"], r["n_measurements"], len(r["members"])) for d, r in rows.items()})
    record("k.dbp_head.no_readouts", table["readouts"] == [] and table["products"] == [])
    record("k.dbp_head.labelled_head_only", "head only" in text)
    # one length only; same measurement set for every network of a block
    table, _ = evaluate_call(L, duration=20)
    record("k.duration20.only", table["durations"] == [20] and {r["duration_s"] for r in table["networks"]} == {20})
    record("k.same_measurements_in_a_block", all(len({r["n_measurements"] for r in table["networks"] + table["readouts"] + table["products"] if r["status"] == "ok"}) == 1 for _ in [0]))
    # a single architecture reproduces the number of the full report
    single, _ = evaluate_call(L, models="sbp-map-cnn-distill")
    a, b = series(full), series(single)
    record("k.single_equals_full", all(abs(a[key]["mae"] - b[key]["mae"]) < 1e-12 for key in b if key in a) and len(b) == 3)
    # from-csv
    full, _ = evaluate_call(L)                                                         # predictions.csv holds the LAST evaluation: make it the full one
    use_config(L, split=dict(output=str(split)), evaluate=dict(mode="from-csv"))
    rebuilt, text = captured(L.evaluation.report_from_csv, "all", "all", "all", True, True)
    record("k.from_csv.same_numbers", all(abs(series(rebuilt)[k]["mae"] - v["mae"]) < 1e-6 for k, v in series(full).items() if v["status"] == "ok")
           and all(abs(series(rebuilt, "products")[k]["mae"] - v["mae"]) < 1e-6 for k, v in series(full, "products").items()))
    record("k.from_csv.no_network_run", "no network was run" in text)
    restore_config(L)


# ====================================================================================================== l: predict
def test_predict_all(L):
    """predict.py duration all == the single durations; header says deployed / trained."""
    split, _, _ = ensure_all_nine(L)
    use_config(L, split=dict(output=str(split)), predict=dict(session_dir=str(L.bao), start_s=0, duration="all", weights_source="deployed"))
    single = {d: L.prediction.predict(L.bao, 0, d, "cpu", "deployed", THREADS) for d in (10, 20, 30)}
    both, text = captured(L.prediction.predict, L.bao, 0, "all", "cpu", "deployed", THREADS)
    record("l.all.keys", sorted(both))
    record("l.all.equals_single_durations", {d: [both[d]["sbp"] == single[d]["sbp"], both[d]["dbp"] == single[d]["dbp"]] for d in (10, 20, 30)})
    record("l.all.values", {d: [round(both[d]["sbp"], 6), round(both[d]["dbp"], 6)] for d in (10, 20, 30)})
    record("l.all.header_deployed", "DEPLOYED" in text and "TRAINED" not in text and all(f"measurement {d} s" in text for d in (10, 20, 30)))
    entry_result, text = run_entry(L, "predict")
    record("l.entry.prints_three", all(f"--- measurement {d} s" in text for d in (10, 20, 30)))
    trained, text = captured(L.prediction.predict, L.bao, 0, 10, "cpu", "trained", THREADS)
    record("l.trained.header", "TRAINED" in text and "DEPLOYED" not in text and "train people only" in text)
    record("l.trained.differs_from_deployed", trained["sbp"] != single[10]["sbp"])
    short, text = captured(L.prediction.predict, L.bao, 285, "all", "cpu", "deployed", THREADS)
    record("l.short.only_10s_fits", sorted(short) == [10] and "not available" in text)
    try:
        L.prediction.predict(L.bao, 285, 30, "cpu", "deployed", THREADS)
        record("l.short.30s_refused", False)
    except SystemExit as error:
        record("l.short.30s_refused", "does not fit" in str(error))
    restore_config(L)


# ====================================================================================================== m: coverage of the evaluation
def test_coverage(L):
    """both data roots, 9points positions, the real recording length (no 300-s assumption), a real 30-s slice of a 9points recording."""
    ev = L.evaluation
    counts = {}
    for seconds in (240, 300, 235, 30, 9):
        starts10 = np.arange(0, seconds - 9, 10.0)
        starts20 = np.arange(0, seconds - 19, 10.0)
        counts[seconds] = [len(ev.measurement_windows(starts10, starts20, d)) for d in (10, 20, 30)]
    record("m.measurements_per_length", counts)
    record("m.no_window_crosses_the_end", all(max(m["w10"]) < len(np.arange(0, s - 9, 10.0)) for s in (240, 300, 235) for d in (10, 20, 30)
                                              for m in ev.measurement_windows(np.arange(0, s - 9, 10.0), np.arange(0, s - 19, 10.0), d)))
    split, _, _ = ensure_all_nine(L)
    use_config(L, split=dict(output=str(split)))
    table, text = evaluate_call(L)
    import csv
    rows = list(csv.DictReader(open(split / "predictions.csv")))
    recs = sorted({(r["recording"], r["root"], r["position"]) for r in rows})
    record("m.synthetic.recordings", recs)
    record("m.synthetic.columns", list(rows[0]))
    record("m.synthetic.end_within_recording", max(float(r["end_s"]) for r in rows) <= 30.0 and all(float(r["end_s"]) - float(r["start_s"]) == int(r["duration_s"]) for r in rows))
    record("m.synthetic.tg_not_used", "NOT used: 20261201_Tg_lan1" in text)
    record("m.synthetic.persons_balanced", sorted({r["person"] for r in table["persons"]}))
    tf_rows = [r for r in table["persons"] if r["person"] == "tf" and r["duration_s"] == 10 and r["network"] == "final ensemble"]
    record("m.synthetic.tf_has_three_recordings", [(r["n_recordings"], r["n_measurements"]) for r in tf_rows])
    restore_config(L)
    # real 30-s slice of a 9points recording + the real 30-s Bao excerpt (5min), both roots, deployed weights (IN-SAMPLE, only the coverage is checked)
    import torch
    settings = L.settings
    real = TMP / "real_features"
    recs = [r for r in settings.recordings() if r.folder.parent.name == "9points" and "Ha_lan1" in r.name]
    L.pre.process_recordings(recs[:1], real, "cpu", THREADS, False, 30, 400, lambda s: None)
    for name in ("20261105_Bao_lan1.npz",):
        if not (real / name).exists():
            (real / name).write_bytes((FIXTURES / "mini_features" / name).read_bytes())
    settings.FEATURES_DIR = real
    labels = L.ds.read_labels()
    store = L.ds.FeatureStore(real)
    out = {}
    for person in ("ha", "bao"):
        with tempfile.TemporaryDirectory(dir=os.environ.get("REGRESSION_TMP")) as tmp:
            out[person] = L.evaluation.predict_held_out(L.weights, person, (10, 20, 30), "cpu", labels, store, True, Path(tmp) / "c")
    keys = ("recording", "root", "position", "subject")
    record("m.real.ha_9points_slice", sorted({tuple(r[k] for k in keys) for r in out["ha"]}))
    record("m.real.bao_5min", sorted({tuple(r[k] for k in keys) for r in out["bao"]}))
    record("m.real.measurements", {p: {d: len({r["start_s"] for r in out[p] if r["duration_s"] == d}) for d in (10, 20, 30)} for p in out})
    record("m.real.start_end_duration_stored", all(r["end_s"] - r["start_s"] == r["duration_s"] and r["end_s"] <= 30 for p in out for r in out[p]))
    record("m.real.label_is_the_recordings_own", sorted({(r["recording"], r["target"], r["y"]) for r in out["ha"]})[:2])
    settings.FEATURES_DIR = L.tree / "data" / "features"
    record("m.real.note", "IN-SAMPLE: deployed weights were trained on Ha and Bao; only coverage / bookkeeping is tested")


# ====================================================================================================== n: cache integrity
def test_cache(L):
    """stored network outputs and checkpoints are reused only when their fingerprint matches."""
    import shutil
    import torch
    base, _, _ = ensure_all_nine(L)
    work = TMP / "s_cache"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(base, work)
    use_config(L, split=dict(output=str(work)))
    runs = []
    with counting(L.ens, "run_network", runs, lambda name, features, *a, **k: name):
        first, _ = evaluate_call(L)
        record("n.rerun.uses_stored_outputs", runs == [])
        again, text = evaluate_call(L)
        record("n.rerun.same_numbers", series(again, "products") == series(first, "products") or all(
            abs(v["mae"] - series(first, "products")[k]["mae"]) < 1e-12 for k, v in series(again, "products").items()))
        runs.clear()
        evaluate_call(L, overwrite=True)
        record("n.overwrite.recomputes_every_network_and_recording", len(runs) == 9 * 4)
        # a feature file that changed -> only that recording is recomputed
        runs.clear()
        feature = Path(L.settings.FEATURES_DIR) / "20261201_Te_lan1.npz"
        os.utime(feature, (feature.stat().st_atime + 5, feature.stat().st_mtime + 5))
        _, text = evaluate_call(L)
        record("n.features_changed.recomputes_only_that_recording", len(runs) == 9 and "did not match" in text)
        # another checkpoint (retrained with another seed0 and train.overwrite) -> that network is recomputed; the read-outs of the folder are stale for `all`
        runs.clear()
        use_config(L, split=dict(output=str(work)), train=dict(models="sbp-prototype-map", seed0=5, overwrite=True))
        with tiny(L):
            run_entry(L, "train")                                                    # retrains PSxi_sbp (train.py then evaluates it: recomputed, not reused)
        record("n.checkpoint_changed.only_that_network_recomputed", sorted(set(runs)) == ["PSxi_sbp"] and len(runs) == 4)
        runs.clear()
        use_config(L, split=dict(output=str(work)))
        try:
            evaluate_call(L)
            record("n.checkpoint_changed.old_readouts_refused_for_all", False)
        except SystemExit as error:
            record("n.checkpoint_changed.old_readouts_refused_for_all", "read-outs" in str(error) and "not fitted from these checkpoints" in str(error))
    # another list of test people: nothing of the old split can be evaluated or silently reused
    use_config(L, split=dict(output=str(work), test_people=["te", "tf", "tg", "pa"]))
    try:
        evaluate_call(L)
        record("n.people_changed.evaluation_refused", False)
    except SystemExit as error:
        record("n.people_changed.evaluation_refused", "cannot be evaluated on the current split" in str(error))
    with tiny(L):
        try:
            run_entry(L, "train")
            record("n.people_changed.training_refused_without_overwrite", False)
        except SystemExit as error:
            record("n.people_changed.training_refused_without_overwrite", "does not match" in str(error) and "train.overwrite" in str(error))
    # a checkpoint without fingerprint cannot prove that the test people were excluded
    use_config(L, split=dict(output=str(work)))
    fp = work / "models" / "PSxi_sbp.pt.fp.json"
    saved = fp.read_text()
    fp.unlink()
    try:
        evaluate_call(L, models="sbp-prototype-map")
        record("n.no_fingerprint.refused", False)
    except SystemExit as error:
        record("n.no_fingerprint.refused", "no fingerprint" in str(error))
    fp.write_text(saved)
    # a checkpoint modified after training
    pt = work / "models" / "PSxi_sbp.pt"
    original = pt.read_bytes()
    pt.write_bytes(original + b"x")
    try:
        evaluate_call(L, models="sbp-prototype-map")
        record("n.modified_checkpoint.refused", False)
    except SystemExit as error:
        record("n.modified_checkpoint.refused", "changed after it was trained" in str(error))
    pt.write_bytes(original)
    # the stored output fingerprint also records the device and the number of windows
    stored = json.loads((work / "predictions" / "RBSt_Laug_sbp" / "20261201_Te_lan1.npz.fp.json").read_text())
    record("n.output_fingerprint_keys", sorted(stored))
    restore_config(L)


# ====================================================================================================== o: config validation
def test_config(L):
    """config.yaml validation: every unsupported value is refused with a message that names the key."""
    cases = {
        "unknown_model_in_train": (dict(train=dict(models="sbp-nonsense")), "train.models"),
        "unknown_model_in_evaluate": (dict(evaluate=dict(models=["dbp-multistream-cnn", "x"])), "evaluate.models"),
        "gpu0": (dict(train=dict(device="cuda:0")), "GPU 0 is reserved"),
        "bad_duration": (dict(evaluate=dict(duration=40)), "evaluate.duration"),
        "bad_predict_duration": (dict(predict=dict(duration=15)), "predict.duration"),
        "bad_weights_source": (dict(predict=dict(weights_source="legacy")), "predict.weights_source"),
        "bad_mode": (dict(evaluate=dict(mode="loop")), "evaluate.mode"),
        "zero_seeds": (dict(train=dict(seeds=0)), "train.seeds"),
        "negative_seed0": (dict(train=dict(seed0=-1)), "train.seed0"),
        "overlap": (dict(split=dict(train_people=["te"], test_people=["te"])), "overlap"),
        "input_s_changed": (dict(models=lambda m: m["sbp-beat-transformer-20s"].update(input_s=10)), "input_s: 10"),
        "teacher_removed": (dict(models=lambda m: m["sbp-map-cnn-distill"].pop("teacher_s")), "teacher_s"),
        "teacher_on_plain_model": (dict(models=lambda m: m["sbp-prototype-map"].update(teacher_s=30)), "no teacher"),
        "model_missing": (dict(models=lambda m: m.pop("dbp-multistream-cnn")), "exactly the nine"),
        "a3_member_changed": (dict(ensemble=lambda e: e[20].update(sbp_maps=["sbp-map-cnn-distill", "sbp-prototype-map-distill"])), "ensemble.20.sbp_maps"),
        "beat_member_changed": (dict(ensemble=lambda e: e[30].update(sbp_beat="sbp-beat-transformer-10s")), "ensemble.30.sbp_beat"),
        "dbp_maps_changed": (dict(ensemble=lambda e: e["dbp"].update(maps=["dbp-multistream-cnn", "dbp-learned-bin-selector-cnn"])), "ensemble.dbp.maps"),
        "windows_changed": (dict(ensemble=lambda e: e[30].update(map_windows=2)), "ensemble.30.map_windows"),
        "batch_size_zero": (dict(models=lambda m: m["sbp-prototype-map"].update(batch_size=0)), "batch_size"),
        "unknown_key": (dict(train=dict(extra=1)), "not a known key"),
        "missing_roots": (dict(data=None), "data.roots"),
    }
    outcome = {}
    for tag, (change, expected) in cases.items():
        cfg = tree_config(L.tree)
        for section, value in change.items():
            if callable(value):
                value(cfg[section])
            elif value is None:
                cfg.pop(section)
            else:
                cfg[section].update(value)
        path = TMP / "cfg_bad.yaml"
        TMP.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        os.environ["MMWAVE_CONFIG"] = str(path)
        try:
            importlib.reload(L.settings)
            outcome[tag] = "ACCEPTED"
        except SystemExit as error:
            outcome[tag] = "refused with the key" if expected in str(error) else f"refused, wrong message: {str(error)[:120]}"
    restore_config(L)
    record("o.invalid_configs", outcome)
    record("o.all_refused_with_the_key", all(v == "refused with the key" for v in outcome.values()))
    record("o.shipped_config_is_valid", L.settings.EVALUATE_MODE == "split" and L.settings.SPLIT_ENABLED and L.settings.TRAIN["seed0"] == 0)


# ====================================================================================================== p: leave-one-person-out workflow (demo scale)
def test_lopo(L):
    """evaluate.mode lopo / per-model at demo scale (6 synthetic people, 2 held out); split mode never retrains; LOPO only in mode lopo."""
    import shutil
    synthetic(L)
    lopo = TMP / "lopo"
    shutil.rmtree(lopo, ignore_errors=True)
    people_owner = L.recipes if hasattr(L.recipes, "ALL_PEOPLE") else L.train                   # the list moved from training.py to recipes.py
    original_people = people_owner.ALL_PEOPLE
    people_owner.ALL_PEOPLE = ["pa", "pb", "pc", "pd", "te", "tf"]                       # the people of the synthetic dataset that have feature files
    calls = []
    try:
        with tiny(L):
            use_config(L, paths=dict(lopo=str(lopo)), evaluate=dict(mode="lopo", people=["pa", "te"], duration="all"))
            with counting(L.train, "train_network", calls, lambda name, store, labels, holdout=None, *a, **k: (name, holdout)):
                _, text = run_entry(L, "evaluate")
            record("p.lopo.networks_trained_in_folds", sum(1 for n, h in calls if h in ("pa", "te")))
            record("p.lopo.folds_done", sorted(p.name for p in (lopo / "folds").iterdir() if (p / "DONE").exists()))
            record("p.lopo.product_csvs", sorted(p.name for p in lopo.glob("lopo_*_L*.csv")))
            metrics = json.loads((lopo / "lopo_metrics.json").read_text())
            record("p.lopo.metrics_rows", [(m["target"], m["duration_s"], m["n_measurements"], m["n_people"]) for m in metrics])
            record("p.lopo.pa_all_three_recordings_scored", {m["duration_s"]: m["n_measurements"] for m in metrics if m["target"] == "sbp"})
            use_config(L, paths=dict(lopo=str(lopo)), evaluate=dict(mode="per-model", duration="all"))
            calls.clear()
            table, text = run_entry(L, "evaluate")
            record("p.per_model.no_training", calls == [])
            record("p.per_model.printed_three_blocks", all(f"MEASUREMENT {d} s: networks" in text for d in (10, 20, 30)) and "final ensemble vs lopo_metrics.json" in text)
            deviations = [float(line.split("deviation")[1]) for line in text.splitlines() if "deviation" in line and "report" in line]
            record("p.per_model.final_ensemble_equals_lopo_metrics", len(deviations) == 6 and max(deviations) < 1e-6)
            # split mode must never retrain
            split, _, _ = ensure_all_nine(L)
            use_config(L, split=dict(output=str(split)), evaluate=dict(mode="split"))
            calls.clear()
            run_entry(L, "evaluate")
            record("p.split_mode.never_retrains", calls == [])
    finally:
        people_owner.ALL_PEOPLE = original_people
    restore_config(L)


# ====================================================================================================== q: compatibility with files of the previous code
COMPAT = FIXTURES / "compat"
FIXED_MTIME_NS = 1_700_000_000_000_000_000            # feature files get this mtime so that their fingerprint digest does not depend on the clock
COMPAT_NETWORK = "sbp-prototype-map"
RECORD_COMPAT = False


def _normal(items):
    return json.loads(json.dumps(items, sort_keys=True, default=str))


def test_compat(L):
    """files of the code BEFORE the refactor are still accepted: fingerprints, a stored checkpoint, mirrored model constants."""
    import shutil
    import torch
    syn = synthetic(L)
    use_config(L, default_batch=True)                                      # deployed batch sizes: the golden fingerprints were recorded with them
    for feature in Path(syn["features"]).glob("*.npz"):
        os.utime(feature, ns=(FIXED_MTIME_NS, FIXED_MTIME_NS))
    store, labels = L.ds.open_store(), L.ds.read_labels()
    held = ["te", "tf", "tg"]
    fingerprints = {name: _normal(L.train.training_fingerprint(name, store, labels, held, 0, 2))
                    for name in ("sbp-prototype-map", "sbp-map-cnn-distill", "dbp-multistream-cnn", "sbp-beat-transformer-10s", "dbp-beat-transformer-wasserstein")}
    fingerprints["proxy"] = _normal(L.train.training_fingerprint(COMPAT_NETWORK, store, labels, held + ["pa"], 0, 2, None,
                                                                 extra=dict(proxy="PSxi_sbp", predicted=["pa"])))
    fingerprints["tiny_recipe"] = _normal(L.train.training_fingerprint(COMPAT_NETWORK, store, labels, held, 0, 2, TINY_RECIPE))
    work = TMP / "s_compat"
    shutil.rmtree(work, ignore_errors=True)
    if RECORD_COMPAT:                                                      # run once on the OLD tree: golden files
        COMPAT.mkdir(parents=True, exist_ok=True)
        (COMPAT / "fingerprints.json").write_text(json.dumps(fingerprints, indent=1, sort_keys=True))
        L.train.train_or_reuse(COMPAT_NETWORK, work, store, labels, held, torch.device("cpu"), 0, 2, False, lambda s: None, recipe_changes=TINY_RECIPE)
        for name in ("PSxi_sbp.pt", "PSxi_sbp.pt.fp.json", "PSxi_sbp_fit.csv"):
            shutil.copy(work / name, COMPAT / name)
        ckpt = torch.load(work / "PSxi_sbp.pt", map_location="cpu", weights_only=False)
        (COMPAT / "checkpoint_keys.json").write_text(json.dumps(dict(keys=sorted(ckpt), state_keys=sorted(ckpt["state"]), md5=weights_md5(work / "PSxi_sbp.pt")), indent=1))
        print(f"golden files written to {COMPAT}")
        restore_config(L)
        return
    golden = json.loads((COMPAT / "fingerprints.json").read_text())
    for name, wanted in golden.items():
        record(f"q.fingerprint.{name}.identical", fingerprints[name] == wanted)
    work.mkdir(parents=True)
    for name in ("PSxi_sbp.pt", "PSxi_sbp.pt.fp.json"):
        shutil.copy(COMPAT / name, work / name)
    path = work / "PSxi_sbp.pt"
    problems = L.utils.fingerprint_problems(path, dict(fingerprints["tiny_recipe"], sha256=L.utils.file_sha256(path)))
    record("q.old_checkpoint.fingerprint_problems", problems)
    try:
        L.train.refuse_if_stale(path, fingerprints["tiny_recipe"])
        record("q.old_checkpoint.not_refused", True)
    except SystemExit:
        record("q.old_checkpoint.not_refused", False)
    calls = []
    with counting(L.train, "train_network", calls, lambda name, *a, **k: name), tiny(L):
        trained = L.train.train_or_reuse(COMPAT_NETWORK, work, store, labels, held, torch.device("cpu"), 0, 2, False, lambda s: None, recipe_changes=TINY_RECIPE)
    record("q.old_checkpoint.reused_without_training", trained is False and calls == [])
    keys = json.loads((COMPAT / "checkpoint_keys.json").read_text())
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    network, _ = L.ens.CLASS_OF_INTERNAL["PSxi_sbp"].from_checkpoint(str(path)) if hasattr(L.ens, "CLASS_OF_INTERNAL") else L.ens.NETWORK_CLASSES["PSxi_sbp"].from_checkpoint(str(path))
    record("q.old_checkpoint.loads_into_current_network", sorted(network.state_dict()) == keys["state_keys"] == sorted(ckpt["state"]))
    with tiny(L):
        fresh = L.train.train_network(COMPAT_NETWORK, store, labels, held, torch.device("cpu"), 0, 2, log=lambda s: None, recipe_changes=TINY_RECIPE)
    record("q.fresh_checkpoint.same_keys_as_old", sorted(fresh.checkpoint) == keys["keys"] and sorted(fresh.checkpoint["state"]) == keys["state_keys"])
    h = hashlib.md5()
    for key in sorted(fresh.checkpoint["state"]):
        h.update(key.encode())
        h.update(np.ascontiguousarray(fresh.checkpoint["state"][key].detach().cpu().float().numpy()).tobytes())
    record("q.fresh_checkpoint.weights_md5_equals_old", h.hexdigest() == keys["md5"])
    restore_config(L)
    if L.new:                                                              # numbers mirrored in core/models equal the recipes
        sbp, dbp = L.train.RECIPES["sbp-map-cnn-distill"], L.train.RECIPES["dbp-learned-bin-selector-cnn"]
        m_sbp, m_dbp = L.models.sbp_cnn.SBP_TRAINING_RECIPE, L.models.dbp_cnn.DBP_TRAINING_RECIPE
        record("q.mirrored_constants.sbp_map", [m_sbp[k] for k in ("steps", "lr", "weight_decay", "batch", "warmup_steps", "head_dropout", "lds_sigma", "target_weights",
                                                                  "frequency_mask_max_width", "transmitter_dropout", "mixup_probability", "mixup_range", "distillation_weight")]
               == [sbp.steps, sbp.learning_rate, sbp.weight_decay, sbp.batch_size, sbp.warmup_steps, sbp.head_dropout, sbp.lds_sigma, sbp.target_weights,
                   sbp.frequency_mask, sbp.transmitter_dropout, sbp.mixup_probability, sbp.mixup_range, sbp.distillation_weight])
        record("q.mirrored_constants.dbp_map", [m_dbp[k] for k in ("steps", "lr", "weight_decay", "batch", "warmup_steps", "head_dropout", "lds_sigma", "ccc_weight",
                                                                  "channel_mask_probability", "mean_teacher_weight", "mean_teacher_ema", "selector_lr_multiplier", "selector_quality_weight")]
               == [dbp.steps, dbp.learning_rate, dbp.weight_decay, dbp.batch_size, dbp.warmup_steps, dbp.head_dropout, dbp.lds_sigma, dbp.ccc_weight,
                   dbp.channel_mask, dbp.mean_teacher_weight, dbp.mean_teacher_ema, dbp.selector_lr_multiplier, dbp.selector_quality_weight])


# ====================================================================================================== r: usability of config.yaml and automatic preparation
def test_usability(L):
    """minimal YAML + defaults, typo hints, device auto / missing GPU, automatic feature processing, early checks before a long training."""
    import shutil
    syn = synthetic(L)
    minimal = dict(data=dict(roots=[str(r) for r in syn["roots"]]), paths=dict(features=str(syn["features"])), split=dict(test_people=["te", "tf", "tg"]))
    path = TMP / "cfg_min.yaml"
    path.write_text(yaml.safe_dump(minimal))
    os.environ["MMWAVE_CONFIG"] = str(path)
    importlib.reload(L.settings)
    st = L.settings
    record("r.minimal.defaults", [st.TRAIN["models"], st.TRAIN["seeds"], st.EVALUATE["mode"], st.EVALUATE["duration"], st.PREDICT["weights_source"], st.PROCESS["auto"],
                                  st.SPLIT_ENABLED, st.TRAIN["batch_size"], sorted(st.MODELS) == sorted(L.recipes.RECIPES), sorted(st.ENSEMBLE, key=str)])
    record("r.minimal.paths", [st.SPLIT_DIR.name, st.TRAINED_DIR.name, st.DEPLOYED_DIR.name])
    record("r.minimal.auto_device_is_concrete", st.TRAIN["device"] in ("cpu",) or st.TRAIN["device"].startswith("cuda:") and st.TRAIN["device"] != "cuda:0")

    def refused(mod):
        cfg = yaml.safe_load(path.read_text())
        mod(cfg)
        bad = TMP / "cfg_bad2.yaml"
        bad.write_text(yaml.safe_dump(cfg))
        os.environ["MMWAVE_CONFIG"] = str(bad)
        try:
            importlib.reload(st)
            return "ACCEPTED"
        except SystemExit as error:
            return str(error)
    out = {}
    out["typo_all"] = "Did you mean 'all'" in refused(lambda c: c.update(evaluate=dict(models="allf")))
    out["typo_key"] = "Did you mean 'seeds'" in refused(lambda c: c.update(train=dict(seeed=3)))
    out["typo_block"] = "Did you mean 'train'" in refused(lambda c: c.update(trian={}))
    out["typo_mode"] = "Did you mean 'split'" in refused(lambda c: c.update(evaluate=dict(mode="splitt")))
    out["missing_folder"] = "does not exist" in refused(lambda c: c["data"].update(roots=["/nonexistent/none"]))
    try:
        st.check_gpu_exists("train.device", "cuda:99")
        out["missing_gpu"] = False
    except SystemExit as error:
        out["missing_gpu"] = "this machine has" in str(error)
    out["no_test_people"] = "split.test_people" in refused(lambda c: c.update(split=dict(enabled=True)))
    record("r.errors", out)
    record("r.errors.all_clear", all(out.values()))
    os.environ["MMWAVE_CONFIG"] = str(path)
    importlib.reload(st)
    # automatic processing of missing features (the raw data of the synthetic recording does not exist: process is stubbed)
    runs = L.train_runs
    calls = []
    original = (runs.preprocessing.process_recordings, runs.loop_features.process_recordings)
    runs.preprocessing.process_recordings = lambda recs, *a, **k: calls.append([r.name for r in recs])
    runs.loop_features.process_recordings = lambda *a, **k: None
    try:
        st.PROCESS["auto"] = True
        runs.ensure_features(lambda s: None)
        record("r.auto_process.processes_only_the_missing_recording", calls == [["20261201_Tg_lan1"]])
        calls.clear()
        st.PROCESS["auto"] = False
        _, text = captured(runs.ensure_features, runs.echo)
        record("r.auto_process.off_reports_only", calls == [] and "process.auto is false" in text)
    finally:
        runs.preprocessing.process_recordings, runs.loop_features.process_recordings = original
    # early check: a test person without any feature file (Tg only has a recording without features) stops the run before training
    store, labels = L.ds.open_store(), L.ds.read_labels()
    try:
        runs.check_split(store, labels, ["pa", "pb", "pc", "pd"], ["tg"], list(L.recipes.TRAINING_ORDER))
        record("r.check_split.test_person_without_features_stops", False)
    except SystemExit as error:
        record("r.check_split.test_person_without_features_stops", "feature file" in str(error))
    try:
        runs.check_split(store, labels, ["pa"], ["te"], list(L.recipes.TRAINING_ORDER))
        record("r.check_split.one_train_person_stops_for_all_nine", False)
    except SystemExit as error:
        record("r.check_split.one_train_person_stops_for_all_nine", "read-outs" in str(error))
    runs.check_split(store, labels, ["pa"], ["te"], ["sbp-prototype-map"])
    record("r.check_split.one_train_person_ok_for_one_network", True)
    # predict without a session folder
    record("r.predict.session_dir_default_is_none", st.PREDICT["session_dir"] is None)
    restore_config(L)


# ====================================================================================================== main
def compare(after_label="after", before_label="before"):
    before, after = (json.loads((OWN_TREE / f"outputs/regression/{label}.json").read_text()) for label in (before_label, after_label))
    skip = ("seconds",)
    keys = [k for k in before["results"] if not k.endswith(skip)]
    rows, bad = [], 0
    for key in keys:
        b, a = before["results"][key], after["results"].get(key, "MISSING")
        same = b == a
        bad += not same
        rows.append((key, b, a, "same" if same else "DIFFERENT"))
    width = max(len(r[0]) for r in rows)
    print(f"{'check':{width}}  {'before':>30}  {'after':>30}  result")
    for key, b, a, flag in rows:
        sb, sa = str(b), str(a)
        print(f"{key:{width}}  {sb[:30]:>30}  {sa[:30]:>30}  {flag}")
    print(f"\n{len(rows) - bad} of {len(rows)} values identical, {bad} different (timings excluded)")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tree", help="mmwave_bp tree to test (old or new layout)")
    ap.add_argument("--label", help="name of the result file outputs/regression/<label>.json (before / after / after_v2 / debug ...)")
    ap.add_argument("--only", default="abcdefghijklmnopqr", help="letters of the checks to run")
    ap.add_argument("--phat", action="store_true", help="also predict Phat 0-10 s")
    ap.add_argument("--features", help="feature folder for check h (default: data/features of the tree under test)")
    ap.add_argument("--compare", action="store_true", help="table of outputs/regression/<--before>.json vs <--after>.json")
    ap.add_argument("--before", default="before", help="label of the first result file of --compare")
    ap.add_argument("--after", default="after", help="label of the second result file of --compare")
    ap.add_argument("--record-compat", action="store_true", help="check q: write the golden files into tests/fixtures/compat (run on the OLD tree)")
    args = ap.parse_args()
    if args.compare:
        sys.exit(1 if compare(args.after, args.before) else 0)
    global FEATURES_OF_OLD_TREE, RECORD_COMPAT
    FEATURES_OF_OLD_TREE = args.features
    RECORD_COMPAT = args.record_compat
    L = Layout(args.tree)
    L.recordings_of_roots = lambda: (importlib.import_module("core.settings") if L.new else importlib.import_module("settings")).recordings()
    import torch
    torch.set_num_threads(THREADS)
    out = OWN_TREE / "outputs" / "regression"
    out.mkdir(parents=True, exist_ok=True)
    cases = [("bao_L10", L.bao, 10), ("bao_L20", L.bao, 20)] + ([("phat_L10", L.phat, 10)] if args.phat else [])
    steps = dict(a=lambda: test_predict(L, cases), b=lambda: test_preprocessing(L), c=lambda: test_models(L), d=lambda: test_scores(L),
                 e=lambda: test_readouts(L), f=lambda: test_training(L), g=lambda: test_split(L), h=lambda: test_heldout(L),
                 i=lambda: test_individual(L), j=lambda: test_all_nine(L), k=lambda: test_standalone(L), l=lambda: test_predict_all(L),
                 m=lambda: test_coverage(L), n=lambda: test_cache(L), o=lambda: test_config(L), p=lambda: test_lopo(L), r=lambda: test_usability(L),
                 q=lambda: test_compat(L))
    timings = {}
    for letter in args.only:
        if letter in "ijklmnopq" and not L.new:
            continue
        print(f"== check {letter}: {steps[letter].__doc__ or ''}", flush=True)
        t0 = time.time()
        steps[letter]()
        timings[letter] = round(time.time() - t0)
        print(f"   ({timings[letter]} s)", flush=True)
    path = out / f"{args.label}.json"
    if path.exists() and args.only != "abcdefghijklmnopqr":
        previous = json.loads(path.read_text())["results"]
        previous.update(RESULTS)
        RESULTS.clear()
        RESULTS.update(previous)
    path.write_text(json.dumps(dict(tree=str(L.tree), layout="new" if L.new else "old", time=time.strftime("%Y-%m-%d %H:%M:%S"), timings_s=timings,
                                    results=RESULTS), indent=1, default=str))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
