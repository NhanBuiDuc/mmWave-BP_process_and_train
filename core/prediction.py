"""Blood pressure of ONE radar measurement, from the raw ADC to SBP / DBP, in the order of the data flow:

    adc_data.bin --load_measurement-->        adc (n, 24576) int16, invalid (n,) bool        n = 200 frames per second x duration
    adc --compute_range_grids-->              3 range grids (512 / 1024 / 2048-point FFT)
    grids --build_readings-->                 9 sub-bin readings (n, 12, 18) complex64        12 virtual channels x range bins 3..20
    readings --extract_features-->            maps, streams and beat tokens of the 10-s / 20-s windows
    features --ensemble.run_networks-->       the nine networks (12 members each), aggregated within each network
    outputs --ensemble.combine_products-->    SBP and DBP in mmHg

`duration: all` runs the three lengths from the same start; the loaded networks and the range FFT are shared, everything after the readings is done
per length exactly as for a single length (the readings of a length are cut from the longest measurement before the invalid frames are interpolated).
The networks come from DEPLOYED `weights/` (the released v8.2 system) or from TRAINED checkpoints (`train.py`): see `weights_folder`.  Inference
reads no labels and no dataset: centre, A3 weights and input constants are stored in `stats.json` next to the checkpoints.
Device: `cpu` (default) or `cuda:N` (N >= 1) for the beat Transformers and the map computation; GPU outputs differ from CPU by up to ~0.1 mmHg per
member (bf16 autocast of the Transformers, see docs/KNOWN_ISSUES.md).

Called by `predict.py` only.
"""
from __future__ import annotations

from pathlib import Path

import torch

from core import ensemble, feature_extraction, preprocessing, settings
from core.recipes import DURATIONS_S
from core.utils import describe, echo, say


def weights_folder(which: str) -> tuple[Path, str]:
    """(folder, description) of the checkpoints used: `deployed` = paths.weights, `trained` = split.output/models (split on) or paths.models."""
    if which == "deployed":
        return settings.DEPLOYED_DIR, f"DEPLOYED {settings.DEPLOYED_DIR.name}/ (released v8.2, trained on all 15 people; NOT made by train.py)"
    if which == "trained":
        folder = settings.SPLIT_DIR / "models" if settings.SPLIT_ENABLED else settings.TRAINED_DIR
        if not ((folder / "stats.json").exists() and (folder / "stats.json").stat().st_size > 0):
            raise SystemExit(f"no trained checkpoints with read-outs in {folder}: run `python train.py` with train.models: all first (or set predict.weights_source: deployed)")
        how = f"train people only, test people {settings.TEST_PEOPLE} held out" if settings.SPLIT_ENABLED else "all recordings"
        return folder, f"TRAINED {folder.relative_to(settings.ROOT) if folder.is_relative_to(settings.ROOT) else folder}/ ({how}; made by train.py)"
    raise SystemExit(f"predict.weights_source must be `deployed` or `trained`, not `{which}`")


def predict(session_dir, start_s=0, duration="all", device="cpu", weights_source="deployed", threads=4):
    """SBP / DBP of the measurement(s) [start_s, start_s + duration) of the radar step in `session_dir`.  duration 10 / 20 / 30 -> dict(sbp, dbp, members,
    duration_s); duration `all` -> {10: dict, 20: dict, 30: dict} (the lengths that fit in the recording after `start_s`)."""
    if duration != "all" and duration not in DURATIONS_S:
        raise SystemExit("predict.duration must be all, 10, 20 or 30")
    if str(device).startswith("cuda") and str(device) in ("cuda", "cuda:0"):
        raise SystemExit("GPU 0 is reserved: set predict.device to cpu or cuda:N with N >= 1")
    settings.check_gpu_exists("predict.device", str(device))
    if session_dir is None:
        raise SystemExit("predict.session_dir is empty: set the recording folder (with adc_data.bin and frame_clock.csv) in config.yaml")
    session_dir = Path(session_dir)
    missing = [f for f in ("adc_data.bin", "frame_clock.csv") if not (session_dir / f).exists()]
    if missing:
        raise SystemExit(f"predict.session_dir {session_dir} is not a recording folder: missing {missing}")
    folder, description = weights_folder(weights_source)
    first, last = preprocessing.radar_step_frames(session_dir)
    available_s = (last - first) / preprocessing.C.FS - start_s
    fits = [d for d in DURATIONS_S if d <= available_s]
    durations = tuple(DURATIONS_S) if duration == "all" else (duration,)
    skipped = [d for d in durations if d not in fits]
    if duration != "all" and skipped:
        raise SystemExit(f"the measurement of {duration} s from {start_s} s does not fit: the radar step of {session_dir.name} has {available_s + start_s:.1f} s")
    durations = tuple(d for d in durations if d in fits)
    if not durations:
        raise SystemExit(f"no measurement fits after {start_s} s: the radar step of {session_dir.name} has {available_s + start_s:.1f} s")
    echo(f"[predict] weights: {description}")
    echo(f"[predict] measurement: {session_dir.name}, start {start_s} s, duration {'/'.join(str(d) for d in durations)} s, device {device}"
         + (f" (not available: {skipped})" if skipped else ""))
    torch.set_num_threads(threads)

    # ---- visible data flow: raw ADC -> readings -> features -> 9 networks -> products
    adc, invalid = preprocessing.load_measurement(session_dir, start_s, max(durations))                  # (n, 24576) int16, (n,) bool
    grids = preprocessing.compute_range_grids(adc, threads=threads)                                       # 3 range grids (per frame: cut per length below)
    members = ensemble.load_ensemble(folder)
    say(f"[ensemble] {len(members.networks)} networks loaded from {folder.name}/")
    results = {}
    for d in durations:
        n = int(d * preprocessing.C.FS)
        raw_readings, filled_readings = preprocessing.build_readings(tuple(g[:n] for g in grids), invalid[:n])   # 9 readings (n, 12, 18)
        features = feature_extraction.extract_features(raw_readings, filled_readings, invalid[:n], d, device=device, num_threads=threads)
        raw = ensemble.run_networks(features, d, members, device)
        describe("network outputs", raw)
        results[d] = ensemble.combine_products(raw, d, members)
        say(f"[products] {d} s: SBP {results[d]['sbp']:.2f}, DBP {results[d]['dbp']:.2f} mmHg from {len(results[d]['members'])} member values")
    for d, result in results.items():
        echo(f"--- measurement {d} s ({description.split(' ')[0]} weights) ---")
        echo(f"SBP {result['sbp']:.2f} mmHg")
        echo(f"DBP {result['dbp']:.2f} mmHg")
        echo("members: " + ", ".join(f"{k} {v:.3f}" for k, v in result["members"].items()))
    return results[durations[0]] if duration != "all" else results
