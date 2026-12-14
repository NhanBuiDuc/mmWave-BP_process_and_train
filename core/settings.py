"""Paths and the values of `config.yaml` (the only file a user edits), plus the list of recordings of the data folders.

    data/features        features of every recording (written by process.py, read by train.py and evaluate.py)       `paths.features`
    outputs/models       TRAINED checkpoints of `train.py` when `split.enabled: false` (all recordings)              `paths.models`
    outputs/split        TRAINED checkpoints of `train.py` when `split.enabled: true`  (train people only) + reports  `split.output`
    outputs/lopo         leave-one-person-out run of `evaluate.py` (mode lopo)                                       `paths.lopo`
    weights              DEPLOYED checkpoints (the released v8.2 system), read-only, used by `predict.py` by default  `paths.weights`

`config.yaml` is validated here, once, when this module is imported: a wrong key, an unsupported value, or a `models:` / `ensemble:` block that
disagrees with the architectures implemented in `recipes.py` stops every command with a message that names the key.  The environment variable
`MMWAVE_CONFIG` (path of another YAML file) replaces `config.yaml`; the regression tests use it, a user does not need it.

A data folder holds session folders (`adc_data.bin`, `bp_readings.csv`, `steps.csv`, ...).  A session with ONE radar step (5min) is one
recording named like the folder.  A session with several radar steps (9points: P1 .. P9) gives one recording per radar step, named
`<folder>__<position>` (e.g. `20261125_Ha_lan1__P2`); its label is the mean of the two Omron readings around that radar step
(`dataset.read_labels`).

Position: the bottom of the user-facing part of the import chain; every module that needs a path or a config value reads it here.
EXTENSION POINT (add a data root): `data.roots` in `config.yaml` (any folder with session folders; `recordings()` finds them);  (add a config key):
`_check_*` functions below + the "values of config.yaml" block.
"""
from __future__ import annotations

import copy
import difflib
import os
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from core import recipes

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")      # GPU numbers = nvidia-smi numbers (settings is imported before torch)
ROOT = Path(__file__).resolve().parent.parent          # the folder that holds config.yaml
CONFIG_FILE = Path(os.environ.get("MMWAVE_CONFIG") or ROOT / "config.yaml")
if not CONFIG_FILE.exists():
    raise SystemExit(f"config file {CONFIG_FILE} does not exist")
CONFIG = yaml.safe_load(CONFIG_FILE.read_text()) or {}

# Keys a user may leave out of config.yaml: the value below is used.  Only `data.roots` and `split.test_people` (when the split is on) have no default.
DEFAULTS = dict(
    data=dict(trial_data=None),
    paths=dict(features="data/features", models="outputs/models", lopo="outputs/lopo", weights="weights"),
    process=dict(device="cpu", threads=8, overwrite=False, auto=True),
    train=dict(models="all", device="auto", batch_size=None, seeds=12, seed0=0, overwrite=False),
    split=dict(enabled=True, train_people="rest", output="outputs/split"),
    evaluate=dict(mode="split", models="all", duration="all", device="auto", people="all", per_member=True, per_person=True, overwrite=False),
    predict=dict(session_dir=None, start_s=0, duration="all", device="cpu", weights_source="deployed"),
    demo=False,
)


def _merge_defaults(config: dict) -> dict:
    """The config with the defaults filled in for every missing key (a block that is missing altogether gets all its defaults)."""
    merged = copy.deepcopy(config)
    for block, values in DEFAULTS.items():
        if not isinstance(values, dict):
            merged.setdefault(block, values)
        elif block not in merged or merged[block] is None:
            merged[block] = dict(values)
        elif isinstance(merged[block], dict):
            for key, value in values.items():
                merged[block].setdefault(key, value)
    return merged


def resolve(value) -> Path:
    """A path of the config: relative paths are relative to the project folder."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


# ====================================================================================================== validation of config.yaml
DURATIONS_ALL = ("all", *recipes.DURATIONS_S)          # `all` or one measurement length (recipes.DURATIONS)
EVALUATE_MODES = ("split", "lopo", "per-model", "from-csv")
WEIGHTS_SOURCES = ("deployed", "trained")
DEVICE_PATTERN = re.compile(r"^(cpu|cuda:[1-9][0-9]*)$")


def expected_ensemble() -> dict:
    """The `ensemble:` block that follows from `recipes.DURATIONS` (the members the code implements and the A3 weights in `weights/stats.json` belong to)."""
    name = lambda internal: recipes.recipe_by_internal_name(internal).name                  # noqa: E731
    out = {}
    for d in recipes.DURATIONS_S:
        c = recipes.DURATIONS[d]
        out[d] = dict(map_windows=c["windows_10s"], sbp_beat_window_s=c["beat_window_s"], sbp_beat_windows=c["beat_windows"],
                      sbp_maps=[name(m) for m in c["sbp_map_members"]], sbp_beat=name(c["sbp_beat_member"]))
    c = recipes.DURATIONS[10]
    out["dbp"] = dict(maps=[name(m) for m in c["dbp_map_members"]], beat=name(c["dbp_beat_member"]), beat_window_s=recipes.RECIPES[name(c["dbp_beat_member"])].window_seconds)
    return out


def _hint(value, choices) -> str:
    """` Did you mean 'x'?` when `value` is close to one of `choices` (typos such as `allf`), else an empty string."""
    close = difflib.get_close_matches(str(value), [str(c) for c in choices], n=1, cutoff=0.6)
    return f" Did you mean {close[0]!r}?" if close else ""


def _check_device(bad: list, path: str, value):
    if value == "auto":
        return
    if not isinstance(value, str) or not DEVICE_PATTERN.match(value):
        bad.append(f"`{path}` must be `auto` (the free GPU with the most memory, else cpu), `cpu` or `cuda:N` with N >= 1 (GPU 0 is reserved), not {value!r}")


def _check_model_list(bad: list, path: str, value):
    chosen = [value] if isinstance(value, str) else value
    if value != "all" and (not isinstance(chosen, list) or not chosen or any(n not in recipes.RECIPES for n in chosen)):
        wrong = [n for n in (chosen if isinstance(chosen, list) else []) if n not in recipes.RECIPES]
        hint = _hint(wrong[0], ["all", *recipes.RECIPES]) if wrong else ""
        bad.append(f"`{path}` must be `all`, one model name or a list of names; the names are {list(recipes.RECIPES)}; got {value!r}.{hint}")


def _check_flag(bad: list, path: str, value):
    if not isinstance(value, bool):
        bad.append(f"`{path}` must be true or false, not {value!r}")


def _section(config: dict, bad: list, key: str, required: tuple) -> dict:
    """The block `key` of the config; reports a missing block, missing keys and unknown keys (known = `required` + `OPTIONAL[key]`)."""
    value = config.get(key)
    if not isinstance(value, dict):
        bad.append(f"`{key}:` is missing or is not a block")
        return {}
    for item in required:
        if item not in value:
            bad.append(f"`{key}.{item}` is missing")
    for item in value:
        if item not in required and item not in OPTIONAL.get(key, ()):
            known = list(required) + list(OPTIONAL.get(key, ()))
            bad.append(f"`{key}.{item}` is not a known key (known: {known}).{_hint(item, known)}")
    return value


def _check_roots(config: dict, bad: list):
    """Every data folder must exist (a typo in a path is the commonest mistake)."""
    roots = (config.get("data") or {}).get("roots")
    if isinstance(roots, list):
        for root in roots:
            if not Path(str(root)).expanduser().is_dir():
                bad.append(f"`data.roots`: folder {root} does not exist (or is not readable on this machine)")


def _check_data_process_train(config: dict, bad: list):
    """Blocks `data`, `paths`, `process`, `train`."""
    data = _section(config, bad, "data", ("roots",))
    if not isinstance(data.get("roots"), list) or not data.get("roots"):
        bad.append("`data.roots` must be a non-empty list of folders")
    _section(config, bad, "paths", ("features", "models", "lopo", "weights"))
    process = _section(config, bad, "process", ("device", "threads", "overwrite", "auto"))
    _check_device(bad, "process.device", process.get("device"))
    if not isinstance(process.get("threads"), int) or process.get("threads", 0) < 1:
        bad.append("`process.threads` must be an integer >= 1")
    _check_flag(bad, "process.overwrite", process.get("overwrite"))
    _check_flag(bad, "process.auto", process.get("auto"))
    train = _section(config, bad, "train", ("models", "device", "seeds", "seed0", "overwrite"))
    if train.get("batch_size") is not None and (not isinstance(train["batch_size"], int) or isinstance(train["batch_size"], bool) or train["batch_size"] < 1):
        bad.append(f"`train.batch_size` must be empty (null) or an integer >= 1, not {train['batch_size']!r}")
    _check_model_list(bad, "train.models", train.get("models"))
    _check_device(bad, "train.device", train.get("device"))
    if not isinstance(train.get("seeds"), int) or train.get("seeds", 0) < 1:
        bad.append("`train.seeds` (members per architecture) must be an integer >= 1")
    if not isinstance(train.get("seed0"), int) or train.get("seed0", -1) < 0:
        bad.append("`train.seed0` (group seed) must be an integer >= 0")
    _check_flag(bad, "train.overwrite", train.get("overwrite"))


def _check_split(config: dict, bad: list):
    """Block `split`: the test people and the train people must be lists of names that do not overlap."""
    split = _section(config, bad, "split", ("enabled", "train_people", "output"))
    if split.get("enabled") and "test_people" not in split:
        bad.append("`split.test_people` is missing: list the people that are never used for training, e.g. [yingli, farchan, phat]")
    _check_flag(bad, "split.enabled", split.get("enabled"))
    test = split.get("test_people")
    if not isinstance(test, list) or not all(isinstance(p, str) for p in test) or (split.get("enabled") and not test):
        bad.append("`split.test_people` must be a list of person names that are never used for training, e.g. [yingli, farchan, phat] (not empty when the split is enabled)")
    train_people = split.get("train_people")
    if train_people != "rest" and (not isinstance(train_people, list) or not all(isinstance(p, str) for p in train_people)):
        bad.append("`split.train_people` must be `rest` (every person that is not a test person) or a list of person names")
    elif isinstance(train_people, list) and isinstance(test, list) and set(train_people) & set(test):
        bad.append(f"`split.train_people` and `split.test_people` overlap: {sorted(set(train_people) & set(test))}")


def _check_models(config: dict, bad: list):
    """Block `models`: exactly the implemented architectures, each with the input length (and teacher length) its recipe is built for."""
    names = list(recipes.RECIPES)
    block = config.get("models")
    if not isinstance(block, dict) or set(block) != set(names):
        bad.append(f"`models:` must list exactly the nine architectures {names}")
        return
    for name, entry in block.items():
        recipe = recipes.RECIPES[name]
        if not isinstance(entry, dict) or set(entry) - {"input_s", "teacher_s", "batch_size"} or "input_s" not in entry:
            bad.append(f"`models.{name}` must be a block with `input_s` (and `teacher_s` for a distillation model, optional `batch_size`)")
            continue
        if "batch_size" in entry and (not isinstance(entry["batch_size"], int) or isinstance(entry["batch_size"], bool) or entry["batch_size"] < 1):
            bad.append(f"`models.{name}.batch_size` must be an integer >= 1 (windows per member and step), not {entry['batch_size']!r}")
        if entry["input_s"] != recipe.window_seconds:
            bad.append(f"`models.{name}.input_s: {entry['input_s']}` is not supported: the architecture, its feature files and its checkpoints are built for "
                       f"{recipe.window_seconds}-s windows (recipes.py); another input length needs another network and a retraining")
        if recipe.distillation_weight and entry.get("teacher_s") != 30:
            bad.append(f"`models.{name}.teacher_s` must be 30: this architecture is distilled from a 30-s teacher network "
                       f"(trained inside the train people only, never deployed); got {entry.get('teacher_s')!r}")
        if not recipe.distillation_weight and "teacher_s" in entry:
            bad.append(f"`models.{name}.teacher_s` is not allowed: this architecture has no teacher (only the two distillation models have one)")


def _check_evaluate_predict(config: dict, bad: list):
    """Blocks `evaluate` and `predict`."""
    evaluate = _section(config, bad, "evaluate", ("mode", "models", "duration", "device", "people", "per_member", "per_person"))
    if evaluate.get("mode") not in EVALUATE_MODES:
        bad.append(f"`evaluate.mode` must be one of {EVALUATE_MODES}, not {evaluate.get('mode')!r}.{_hint(evaluate.get('mode'), EVALUATE_MODES)}")
    _check_model_list(bad, "evaluate.models", evaluate.get("models"))
    if evaluate.get("duration") not in DURATIONS_ALL:
        bad.append(f"`evaluate.duration` must be one of {DURATIONS_ALL}, not {evaluate.get('duration')!r}")
    _check_device(bad, "evaluate.device", evaluate.get("device"))
    people = evaluate.get("people")
    if people != "all" and (not isinstance(people, list) or not people):
        bad.append("`evaluate.people` must be `all` or a list of test people")
    _check_flag(bad, "evaluate.per_member", evaluate.get("per_member"))
    _check_flag(bad, "evaluate.per_person", evaluate.get("per_person"))
    if "overwrite" in evaluate:
        _check_flag(bad, "evaluate.overwrite", evaluate["overwrite"])
    predict = _section(config, bad, "predict", ("start_s", "duration", "device", "weights_source"))
    if not isinstance(predict.get("start_s"), (int, float)) or predict.get("start_s", -1) < 0:
        bad.append("`predict.start_s` must be a number >= 0")
    if predict.get("duration") not in DURATIONS_ALL:
        bad.append(f"`predict.duration` must be one of {DURATIONS_ALL}, not {predict.get('duration')!r}")
    _check_device(bad, "predict.device", predict.get("device"))
    if predict.get("weights_source") not in WEIGHTS_SOURCES:
        bad.append(f"`predict.weights_source` must be `deployed` or `trained`, not {predict.get('weights_source')!r}.{_hint(predict.get('weights_source'), WEIGHTS_SOURCES)}")


def _check_ensemble(config: dict, bad: list):
    """Block `ensemble`: must equal what `recipes.DURATIONS` implements (the read-out weights belong to exactly these members)."""
    wanted, given = expected_ensemble(), config.get("ensemble")
    if not isinstance(given, dict) or set(given) != set(wanted):
        bad.append("`ensemble:` must have the blocks 10, 20, 30 and dbp")
        return
    for key in wanted:
        if given[key] != wanted[key]:
            for field in wanted[key]:
                if given[key].get(field) != wanted[key][field]:
                    bad.append(f"`ensemble.{key}.{field}: {given[key].get(field)!r}` is not what the code implements ({wanted[key][field]!r}). The A3 / G1 weights "
                               "of the deployed system (weights/stats.json) and of every trained folder belong to these members; a different "
                               "member needs its own read-out fit (leave-one-person-out proxies) that this code does not do")
            for field in set(given[key]) - set(wanted[key]):
                bad.append(f"`ensemble.{key}.{field}` is not a known key")


def _problems(config: dict) -> list:
    """Every problem of a config dict as a readable line (empty list = valid).  EXTENSION POINT (add a config key): add it to the `required`
    tuple of its block in the matching `_check_*` function (or to `OPTIONAL`), then read it below in "values of config.yaml"."""
    bad = []
    _check_roots(config, bad)
    _check_data_process_train(config, bad)
    _check_split(config, bad)
    _check_models(config, bad)
    _check_evaluate_predict(config, bad)
    _check_ensemble(config, bad)
    return bad


OPTIONAL = {"data": ("trial_data",), "train": ("batch_size",), "evaluate": ("overwrite",), "split": ("test_people",), "predict": ("session_dir",)}
CONFIG = _merge_defaults(CONFIG)
CONFIG.setdefault("models", {n: dict(input_s=r.window_seconds, **({"teacher_s": 30} if r.distillation_weight else {})) for n, r in recipes.RECIPES.items()})
CONFIG.setdefault("ensemble", expected_ensemble())
CONFIG["split"].setdefault("test_people", [])
_unknown_blocks = [k for k in CONFIG if k not in DEFAULTS and k not in ("models", "ensemble")]
_problem_list = [f"`{k}:` is not a known block (known: {[*DEFAULTS, 'models', 'ensemble']}).{_hint(k, [*DEFAULTS, 'models', 'ensemble'])}" for k in _unknown_blocks]
_problem_list += _problems(CONFIG)
if _problem_list:
    raise SystemExit(f"{CONFIG_FILE} is not valid:\n  - " + "\n  - ".join(_problem_list))


# ====================================================================================================== values of config.yaml
DATA_ROOTS = [resolve(p) for p in CONFIG["data"]["roots"]]
TRIAL_DIR = None if CONFIG["data"].get("trial_data") is None else resolve(CONFIG["data"]["trial_data"])     # folder with trial_*.npz (None: features folder)
DEMO = bool(CONFIG.get("demo", False))                  # tiny sizes for a quick test of process.py and train.py (see recipes.DEMO_SIZES)
PROCESS = CONFIG["process"]                             # device, threads, overwrite
TRAIN = CONFIG["train"]                                 # models, device, seeds, seed0, overwrite
SPLIT_ENABLED = bool(CONFIG["split"]["enabled"])
TRAIN_PEOPLE = CONFIG["split"]["train_people"]          # "rest" or a list of names
TEST_PEOPLE = list(CONFIG["split"]["test_people"])
MODELS = CONFIG["models"]                               # readable name -> input_s (and teacher_s); validated against recipes.RECIPES
ENSEMBLE = CONFIG["ensemble"]                           # validated against recipes.DURATIONS
EVALUATE = CONFIG["evaluate"]
EVALUATE_MODE = EVALUATE["mode"]                        # split | lopo | per-model | from-csv
PREDICT = CONFIG["predict"]                             # session_dir, start_s, duration, device, weights_source (deployed | trained)



# ====================================================================================================== devices
MIN_FREE_GIB = 6.0          # `device: auto` only takes a GPU with at least this much free memory (the biggest training needs about 3 GiB + margin)


def _resolve_device(path: str, value: str) -> str:
    """`auto` -> the GPU (never GPU 0) with the most free memory if it has >= MIN_FREE_GIB free, else cpu (said on the screen); `cuda:N` -> checked to exist;
    `cpu` -> unchanged.  The result is written back into the config values below, so every consumer sees a concrete device."""
    if value == "cpu":
        return value
    import torch                                           # only needed (and slow to import) when a GPU is involved
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if value == "auto":
        free = {i: torch.cuda.mem_get_info(i)[0] / 2 ** 30 for i in range(1, count)}
        best = max(free, key=free.get) if free else None
        if best is None or free[best] < MIN_FREE_GIB:
            print(f"[config] {path}: auto -> cpu (no GPU with >= {MIN_FREE_GIB:g} GiB free among GPUs 1..{count - 1}; free GiB: "
                  f"{ {i: round(g, 1) for i, g in free.items()} })")
            return "cpu"
        print(f"[config] {path}: auto -> cuda:{best} ({free[best]:.1f} GiB free)")
        return f"cuda:{best}"
    return value


def check_gpu_exists(path: str, value: str):
    """Stop with a clear message when `value` is a `cuda:N` that this machine does not have.  Called by the command that really uses the device
    (training, evaluation, prediction), so a command that runs on the CPU is not stopped by the GPU of another block."""
    if value.startswith("cuda:"):
        import torch
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if int(value.split(":")[1]) >= count:
            raise SystemExit(f"{CONFIG_FILE}: `{path}: {value}` but this machine has {count} GPU(s) visible (cuda:0 .. cuda:{count - 1}); use `auto`, `cpu` or an existing GPU")


for _block in ("process", "train", "evaluate", "predict"):
    CONFIG[_block]["device"] = _resolve_device(f"{_block}.device", CONFIG[_block]["device"])


# ---- folders
FEATURES_DIR = resolve(CONFIG["paths"]["features"])
REFERENCE_DIR = ROOT / "data" / "reference_predictions"      # stored out-of-fold predictions of the released system
DEPLOYED_DIR = resolve(CONFIG["paths"]["weights"])           # DEPLOYED checkpoints (read-only)
TRAINED_DIR = resolve(CONFIG["paths"]["models"])             # TRAINED checkpoints, all recordings
SPLIT_DIR = resolve(CONFIG["split"]["output"])               # TRAINED checkpoints of the train / test split: models/, pairs/, predictions, reports
LOPO_DIR = resolve(CONFIG["paths"]["lopo"])
if DEMO:                                                     # `demo: true` never touches the real folders
    FEATURES_DIR, TRAINED_DIR, TRIAL_DIR = ROOT / "outputs" / "demo" / "features", ROOT / "outputs" / "demo" / "models", None


@dataclass(frozen=True)
class Recording:
    name: str               # feature file / label index name
    folder: Path            # session folder
    radar_index: int        # which radar row of steps.csv (0 = the first / only one)
    n_radar: int            # radar steps of the session


def radar_rows(folder: Path) -> pd.DataFrame:
    """Radar rows of `steps.csv` (empty if there is no steps.csv: older sessions with one radar step)."""
    path = folder / "steps.csv"
    if not path.exists():
        return pd.DataFrame()
    steps = pd.read_csv(path)
    return steps[steps.type == "radar"].reset_index(drop=True)


def recordings(roots=None) -> list:
    """All recordings of `roots` (default: `data.roots`), in the order of the roots, then sorted by session folder.
    EXTENSION POINT (new recording type): the rule that decides how a session folder becomes recordings is this function (one radar row -> one
    recording named like the folder; several rows -> `<folder>__<position>`); the label rule for each type is `dataset.read_labels`."""
    out = []
    for root in map(Path, roots if roots is not None else DATA_ROOTS):
        for folder in sorted(root.iterdir()):
            if not ((folder / "adc_data.bin").exists() and (folder / "bp_readings.csv").exists()):
                continue
            radar = radar_rows(folder)
            if len(radar) <= 1:
                out.append(Recording(folder.name, folder, 0, 1))
                continue
            for i, row in radar.iterrows():
                position = str(row["name"]).split("·")[-1].strip().replace(" ", "") or f"R{i + 1}"
                out.append(Recording(f"{folder.name}__{position}", folder, i, len(radar)))
    return out
