"""Fixed paths and run settings: reads `config.yaml` (next to this file) and lists the recordings of the data folders.

A data folder holds session folders (`adc_data.bin`, `bp_readings.csv`, `steps.csv`, ...).  A session with ONE radar step (5min) is one
recording named like the folder.  A session with several radar steps (9points: P1 .. P9) gives one recording per radar step, named
`<folder>__<position>` (e.g. `20261125_Ha_lan1__P2`); its label is the mean of the two Omron readings around that radar step
(`dataset.read_labels`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "config.yaml"
_cache = {}


def load(path=None) -> dict:
    """The parsed `config.yaml` (cached)."""
    path = Path(path or CONFIG_PATH)
    if path not in _cache:
        _cache[path] = yaml.safe_load(path.read_text())
    return _cache[path]


def resolve(value) -> Path:
    """A path of the config: relative paths are relative to the package folder."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else HERE / path


def path_of(key: str) -> Path:
    """`paths.<key>` of the config as an absolute path."""
    return resolve(load()["paths"][key])


def data_roots() -> list:
    """The data folders of the config (`data.roots`)."""
    return [resolve(p) for p in load()["data"]["roots"]]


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
    """All recordings of `roots` (default: `data.roots`), in the order of the roots, then sorted by session folder."""
    out = []
    for root in map(Path, roots if roots is not None else data_roots()):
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


def durations() -> tuple:
    """The measurement lengths of the config (`durations:` keys), e.g. (10, 20, 30)."""
    return tuple(load()["durations"])


def duration(d: int) -> dict:
    """Effective branch settings: numerical recipe plus visible model membership from `ensemble:`."""
    cfg = load()
    branch = dict(cfg["durations"][int(d)])
    visible = cfg.get("ensemble", {}).get(int(d))
    if visible:
        names = {
            "sbp-map-cnn-distill": "XSxikdO_sbp", "sbp-prototype-map-distill": "PSxikdO_sbp",
            "sbp-prototype-map": "PSxi_sbp", "sbp-beat-transformer-10s": "RBSt_Laug_sbp",
            "sbp-beat-transformer-20s": "RBS20t_sbp", "dbp-multistream-cnn": "BSXaDHn_dbp",
            "dbp-learned-bin-selector-cnn": "NXa2n_dbp", "dbp-subbin-augmented-cnn": "BSXaHA_dbp",
            "dbp-beat-transformer-wasserstein": "RBNdm_dbp",
        }
        branch["sbp_map_members"] = [names[n] for n in visible["sbp_maps"]]
        branch["sbp_beat_member"] = names[visible["sbp_beat"]]
        dbp = cfg["ensemble"]["dbp"]
        branch["dbp_map_members"] = [names[n] for n in dbp["maps"]]
        branch["dbp_beat_member"] = names[dbp["beat"]]
    return branch


def train_input(name: str) -> dict:
    """Visible model input window; recipe details live in config.py."""
    cfg = load()
    visible = cfg.get("models", {}).get(name, {})
    return {"window_s": int(visible.get("input_s", 10)), "teacher_s": visible.get("teacher_s")}


def split() -> dict:
    """The `split:` block of the config (enabled, test_people, train_people, output)."""
    return load()["split"]
