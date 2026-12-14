# mmwave_bp: radar blood pressure (v8.2)

SBP / DBP from 10, 20 or 30 s of raw 60 GHz radar data (TI IWR6843AOP + DCA1000, 200 frames/s, 3 TX x 4 RX = 12 virtual channels).
Radar only: the Omron cuff values are used as training labels and never at inference.  Python 3.12: `pip install -r requirements.txt`.

You edit `config.yaml` and run four commands without arguments.  **`COMMANDS.txt`** is the copy-paste cheat sheet (install, commands, config recipes,
runtimes, output folders, tests, GPU rules).  **`docs/DEVELOPER_GUIDE.md`** explains how to change the system (add a network, a loss, a duration, a data
root, a metric, a read-out; what to re-run).

## Layout
    config.yaml   the ONLY file you edit            core/         all algorithms (import graph: core/__init__.py)
    COMMANDS.txt  cheat sheet                       core/recipes.py   every tunable number of the algorithms, grouped and commented
    process.py    raw ADC -> features               data/         features (data/features) and stored reference predictions
    train.py      training (+ evaluation)           weights/      DEPLOYED checkpoints (read-only)
    evaluate.py   evaluation                        outputs/      TRAINED checkpoints, stored network outputs, reports (made by the scripts)
    predict.py    one measurement -> SBP / DBP      tests/        regression tests, fixtures, scratch (tests/scratch is not part of the handover)
                                                    docs/         developer guide, known issues, dev_notes

## The four commands
| command | input | output |
|---|---|---|
| `process.py` | session folders of `data.roots` | `data/features/<recording>.npz` per recording (5min: one; 9points: one per position P1..P9); finished files are skipped |
| `train.py` | features, Omron labels | `split.enabled: true`: `split.output/models/` (train people only) and then the report of the test people; `false`: `paths.models/` (all recordings, nothing evaluated) |
| `evaluate.py` | `evaluate.mode` | `split`: report of the test people from the trained checkpoints (never retrains); `lopo`: leave-one-person-out by retraining; `per-model`: networks of a finished LOPO run; `from-csv`: report rebuilt from `predictions*.csv` |
| `predict.py` | `predict.*` | SBP / DBP on the screen for the length(s) in `predict.duration`; the header says DEPLOYED or TRAINED weights |

## config.yaml
Only `data.roots` and `split.test_people` are required; every other key has a default (shown in the comments of the file) and may be deleted.  The file has 8 parts:
data, split (test people), train, evaluate, predict, process, paths, and an optional advanced part (`models`: input window and batch size per architecture,
`ensemble`: members of the final ensemble; both are checked against `core/recipes.py` and a different value is refused, because the A3 weights and the G1 ridge
belong to exactly these members).  `train.batch_size` sets one batch size for all networks (null = each network's own `models.<name>.batch_size`, deployed 32 maps /
16 beat).  `device`: `auto` (GPU with the most free memory, never GPU 0, at least 6 GiB, else cpu), `cpu` or `cuda:N`.  `MMWAVE_CONFIG=<file>` loads another YAML.
Mistakes stop the command with a message: a typo gets "Did you mean ...", a missing data folder, a GPU that does not exist, an unknown key or block, a wrong value.
Absolute paths appear only in this file; the code resolves everything else relative to this folder.

## Automatic steps and early checks
- `train.py` processes recordings that have no feature file (`process.auto: true`), then checks the split BEFORE the long training: no test person with features, or too few train
  people for the read-outs, stops it; some test people without features give a warning.
- `evaluate.py` (mode split) never retrains; it refuses checkpoints that are missing, have no fingerprint, changed after training, or were trained for another split.
- Checkpoints and proxy files from the older flat code (no fingerprint) are adopted if newer than the features and matching the people / centre; otherwise retrained.

## Data flow
raw ADC `(n, 24576)` int16 -> `core/preprocessing.py` (range FFT, 9 sub-bin readings `(n, 12, 18)`) -> `core/feature_extraction.py` (10-s windows: spectral
maps, chest bin, DBP streams, beat tokens) -> `core/dataset.py` / `core/ensemble.py` (network inputs) -> `core/models/` (nine networks x 12 members) ->
`SBP = c + 1.1 (0.85 A3 + 0.15 beat - c)`, `DBP = c + 1.3 (0.4375 G1 + 0.5625 beat - c)` (c = training centre).  A3 = weights of two SBP map networks, G1 = ridge on
the embeddings of three DBP map networks.  Measurement lengths: 10 s = 1 window, 20 s = 2 windows, 30 s = 3 windows (`recipes.DURATIONS`).

## Trained vs deployed
- DEPLOYED: `weights/`, the released v8.2 system (all 15 people), never written by any script (`predict.weights_source: deployed`).  Testing people with it
  would be in-sample, so `evaluate.py` never does that.  See `weights/README.md`.
- TRAINED: made by `train.py` (`split.output/models` or `paths.models`) with their own `stats.json` and `G1_ridge.npz` (`predict.weights_source: trained`).
- Every trained checkpoint has `<name>.pt.fp.json` (code version, full recipe, people, members, seed, feature files, labels, sha256).  A matching one is reused,
  a stale one is REFUSED (use `train.overwrite: true` or another output folder); stored network outputs are recomputed when their checkpoint changed.

## Split rule and no leakage
A person is a subject: all recordings (5min and 9points) of a person go to the same side.  Test people are held out of everything that is fitted: the networks
(labels, label mean / SD, centre, LDS weights, standardisation, the 30-s teacher, the mean-teacher pool), the proxy networks of the read-out fit and the
read-outs.  `tests/regression.py` (checks g, i, j) verifies this.  MAE = mean over people of the person's mean |error|; the baseline predicts the training median.

## Tests
    nice -n 10 python tests/regression.py --tree "$PWD" --label mycheck     # CPU, demo scale; result outputs/regression/mycheck.json
    python tests/regression.py --compare --before before_handover --after after_handover
Checks a-h: numerics against the stored fixtures; i-p: training one / nine networks, evaluation modes, predict, data coverage, caches / fingerprints, config
validation, LOPO; q: old checkpoints and fingerprints are still accepted; r: config defaults, typo hints, automatic processing, early checks.  Letters per kind of change: `docs/DEVELOPER_GUIDE.md` section 4.

## Known limits
`docs/KNOWN_ISSUES.md` (ADC I/Q order, zero frames, GPU non-determinism: beat Transformers on GPU differ from CPU by up to ~0.1 mmHg).  Research notes, the
23-step preprocessing description and the previous long README (config key reference, evaluation protocol per network and length, stored-output rules):
`docs/dev_notes/`.

## Notes for this folder
- The previous flat source (train.py with argparse, config.py, report_models.py, COMMANDS.txt, ...) is kept unchanged in `_old_flat_source/`; the code lives in `core/`.
- `data/` and `weights/` were not changed; `outputs/` only gained `outputs/regression/` (test results).
