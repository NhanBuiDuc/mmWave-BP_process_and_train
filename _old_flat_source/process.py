"""Data processing in ONE command, no arguments:    python process.py

Reads `config.yaml` (data folders, feature folder, `process:` settings) and runs
  1. `preprocessing.main()`   raw ADC -> one feature file per recording in `paths.features`  (`data/features/<recording>.npz`)
  2. `loop_features.main()`   loop tokens of the 10-s beat network                           (`data/features/loops_<recording>.npz`)
Recordings that already have a feature file are skipped, so the command can be repeated after an interruption.
For one sample step by step use `process_sample.py`; for the 23 individual steps see `preprocessing_steps.py`.
Optional flags: --no-progress (no tqdm bars), --quiet (no shape lines)."""
import argparse

import loop_features
import preprocessing
import settings
from utils import add_flags


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_flags(parser)
    args = parser.parse_args(argv)
    flags = (["--no-progress"] if args.no_progress else []) + (["--quiet"] if args.quiet else [])
    cfg = settings.load()["process"]
    shared = ["--threads", str(cfg["threads"])] + flags
    preprocessing.main(["--device", cfg["device"]] + (["--overwrite"] if cfg["overwrite"] else []) + shared)
    loop_features.main(shared)


if __name__ == "__main__":
    main()
