"""Blood pressure from one radar measurement:  raw ADC -> 9 sub-bin readings -> features -> 9 networks -> SBP / DBP.

    python predict.py --session-dir <folder> [--start-s 0] [--duration 10|20|30] [--device cpu|cuda] [--output text|csv]
    python predict.py --session Bao --data-root <folder with the session folders> ...

`--session-dir` is a recording folder holding `adc_data.bin` and `frame_clock.csv` (and nothing else is read); `--start-s` is relative to the
start of the 5-minute radar step.  The weights are read from `weights/` next to this file (or `--weights-dir`).  Nothing is written unless `--output csv`
(then one line goes to `--csv-path`, default `prediction.csv`).  Inference uses no labels and no dataset.

Device: CPU by default.  `--device cuda` runs the beat Transformers and the range / map front end on a GPU that is picked by the rules of this
project (never GPU 0, free memory >= 5 GiB); an explicit CUDA_VISIBLE_DEVICES is respected.  GPU outputs differ from CPU by up to ~0.1 mmHg
per member (bf16 autocast of the Transformers, see KNOWN_ISSUES).
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import settings  # noqa: E402   (config.yaml: paths and run settings)
from utils import add_flags, configure             # noqa: E402
WEIGHTS_DIR = HERE / "weights"
MIN_FREE_GIB = 5.0                              # need (about 2 GiB) + 3 GiB margin


def select_gpu(min_free_gib=MIN_FREE_GIB):
    """Pick a GPU index (never 0) with enough free memory, in PCI bus order; set CUDA_DEVICE_ORDER / CUDA_VISIBLE_DEVICES.
    Must run before the first CUDA call.  An explicit CUDA_VISIBLE_DEVICES is kept."""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return os.environ["CUDA_VISIBLE_DEVICES"]
    query = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True).stdout
    free = {}
    for line in query.strip().splitlines():
        index, total, used = (int(v) for v in line.split(","))
        free[index] = (total - used) / 1024.0
    usable = [i for i, gib in sorted(free.items(), key=lambda kv: -kv[1]) if i != 0 and gib >= min_free_gib]
    if not usable:
        raise SystemExit(f"no GPU other than GPU 0 with {min_free_gib} GiB free (free GiB: {free}); use --device cpu")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(usable[0])
    return str(usable[0])


def find_session_dir(data_root, name):
    """`--session Bao` -> <data_root>/<date>_Bao_lan1 (case-insensitive subject, first recording `lan1` if several)."""
    matches = sorted(d for d in os.listdir(data_root) if d.lower().split("_", 1)[-1].startswith(name.lower() + "_lan"))
    if not matches:
        raise SystemExit(f"no session folder for '{name}' in {data_root}")
    return Path(data_root) / matches[0]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Radar blood pressure (SBP / DBP) of one 10 / 20 / 30 s measurement.")
    cfg = settings.load()["predict"]                       # defaults: `predict:` of config.yaml
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--session-dir", help="recording folder with adc_data.bin and frame_clock.csv (default: predict.session_dir of config.yaml)")
    where.add_argument("--session", help="subject name, e.g. Bao (needs --data-root)")
    ap.add_argument("--data-root", help="folder holding the session folders (with --session)")
    ap.add_argument("--start-s", type=float, default=cfg["start_s"], help="start of the measurement, s after the start of the radar step")
    ap.add_argument("--duration", choices=("all", "10", "20", "30"), default=str(cfg["duration"]), help="measurement length in s")
    ap.add_argument("--weights-source", choices=("deployed", "trained"), default=cfg.get("weights_source", "deployed"))
    ap.add_argument("--device", choices=("cpu", "cuda"), default=cfg["device"])
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (torch, range FFT, beat tokens)")
    ap.add_argument("--output", choices=("text", "csv"), default="text")
    ap.add_argument("--csv-path", default="prediction.csv")
    ap.add_argument("--weights-dir", default=None, help="override the folder selected by --weights-source")
    ap.add_argument("--verbose", action="store_true", help="also print the member values")
    add_flags(ap)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    configure(args.no_progress, args.quiet)
    if args.session and not args.data_root:
        raise SystemExit("--session needs --data-root")
    if args.session_dir:
        session_dir = Path(args.session_dir)
    elif args.session:
        session_dir = find_session_dir(args.data_root, args.session)
    else:                                                  # nothing given: the measurement of config.yaml (`predict:`)
        session_dir = settings.resolve(settings.load()["predict"]["session_dir"])
    if args.weights_dir is None:
        args.weights_dir = str(WEIGHTS_DIR if args.weights_source == "deployed" else settings.resolve(settings.split()["output"]) / "models")
    device = "cpu"
    if args.device == "cuda":
        select_gpu()
        device = "cuda"
    import torch
    torch.set_num_threads(args.threads)
    import ensemble
    import feature_extraction
    import preprocessing
    from utils import describe, say

    # ---- visible data flow: raw ADC -> readings -> features -> 9 networks -> products
    members = ensemble.load_ensemble(args.weights_dir)
    say(f"[ensemble] {len(members.networks)} networks loaded from {Path(args.weights_dir).name}/")
    durations = (10, 20, 30) if args.duration == "all" else (int(args.duration),)
    results = []
    for duration in durations:
        adc, invalid = preprocessing.load_measurement(session_dir, args.start_s, duration)
        grids = preprocessing.compute_range_grids(adc, threads=args.threads)
        raw_readings, filled_readings = preprocessing.build_readings(grids, invalid)
        features = feature_extraction.extract_features(raw_readings, filled_readings, invalid, duration, device=device,
                                                       num_threads=args.threads)
        raw = ensemble.run_networks(features, duration, members, device)
        describe(f"network outputs ({duration}s)", raw)
        result = ensemble.combine_products(raw, duration, members)
        result.update(session=session_dir.name, start_s=args.start_s)
        results.append(result)
        print(f"MEASUREMENT {duration}s: SBP {result['sbp']:.2f} mmHg, DBP {result['dbp']:.2f} mmHg")
        if args.verbose:
            print("members: " + ", ".join(f"{k} {v:.3f}" for k, v in result["members"].items()))
    if args.output == "csv":
        with open(args.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["session", "start_s", "duration_s", "sbp", "dbp"])
            writer.writerows([r["session"], r["start_s"], r["duration_s"], f"{r['sbp']:.4f}", f"{r['dbp']:.4f}"] for r in results)
    return results[0] if len(results) == 1 else results


if __name__ == "__main__":
    main()
