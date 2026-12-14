# mmwave_bp_simple: radar blood pressure (v8.2)

SBP / DBP from 10, 20 or 30 s of raw 60 GHz radar data (TI IWR6843AOP + DCA1000, 200 frames/s, 3 TX x 4 RX = 12 virtual channels).
Radar only: BP values (Omron) are used only as training labels.  Python 3.12: `pip install -r requirements.txt`.
You edit `config.yaml` and run four commands without arguments: `python process.py`, `python train.py`, `python evaluate.py`, `python predict.py`.

## Layout
    config.yaml   the ONLY file you edit          core/       all algorithms; small internal numbers in core/recipes.py
    process.py    raw ADC -> features             data/       features (data/features) and stored reference predictions
    train.py      training (+ evaluation)         weights/    DEPLOYED checkpoints (read-only)
    evaluate.py   evaluation                      outputs/    TRAINED checkpoints, stored network outputs, reports (made by the scripts)
    predict.py    one measurement -> SBP / DBP    tests/      regression tests            docs/   known issues, developer notes

## The four commands
| command | input | output |
|---|---|---|
| `process.py` | session folders of `data.roots` | `data/features/<recording>.npz` per recording (5min: one; 9points: one per position P1..P9); finished files are skipped, an incomplete `adc_data.bin` is skipped with a warning |
| `train.py` | features, Omron labels | `split.enabled: true`: `split.output/models/` (train people only) and, at the end, the evaluation of what was trained; `false`: `paths.models/` (all recordings, nothing evaluated) |
| `evaluate.py` | `evaluate.mode` | `split`: report of the test people from the trained checkpoints (never retrains); `lopo`: leave-one-person-out by retraining (only this mode retrains); `per-model`: networks of a finished LOPO run; `from-csv`: report rebuilt from `predictions*.csv` |
| `predict.py` | `predict.*` | SBP / DBP on the screen for the length(s) in `predict.duration` (`all` = 10, 20 and 30 s from the same start); the header says DEPLOYED or TRAINED weights |

## config.yaml (all keys are validated when a command starts)
- `data`: `roots` (folders with session folders), `trial_data` (unlabelled `trial_*.npz` for the mean teacher; null = `paths.features`).
- `paths`: `features`, `models`, `lopo`, `weights` (DEPLOYED).  `process`: `device`, `threads`, `overwrite`.
- `train`: `models` (`all` | one name | list), `device` (`cpu` | `cuda:N`, N >= 1), `seeds` (members per architecture), `seed0` (group seed:
  `torch.manual_seed(seed0 * 7919 + seeds)`), `overwrite`.
- `split`: `enabled`, `train_people` (`rest` | list), `test_people`, `output`.  A person is a subject: all his recordings (5min and 9points) go to one side.
- `models`: input window of each of the nine architectures (`input_s`; `teacher_s: 30` for the two distillation models).  Checked against
  `core/recipes.py`: another value is refused (the network, its features and its checkpoint are built for that window).
- `evaluate`: `mode`, `models` (`all` | name | list), `duration` (`all` | 10 | 20 | 30 = MEASUREMENT length), `device`, `people`, `per_member`, `per_person`, `overwrite`.
- `predict`: `session_dir`, `start_s`, `duration` (`all` | 10 | 20 | 30), `device`, `weights_source` (`deployed` | `trained`).
- `ensemble`: the members of the final ensemble at 10 / 20 / 30 s and of the DBP part.  It documents the DEPLOYED ensemble and is checked against
  `core/recipes.py`; a different member is refused because the A3 weights (`weights/stats.json`, or fitted by `train.py` for a trained folder) and the G1 ridge
  belong to exactly these members and refitting them for other members needs leave-one-person-out proxy networks that this code does not train.
- `demo: true`: tiny sizes (30 s of Bao and Phat, 2 members, 6 steps) into `outputs/demo`.  Internal numbers (readings, streams, shrink, learning rates, augmentation): `core/recipes.py`.
- `MMWAVE_CONFIG=<file>` (environment) loads another YAML instead of `config.yaml` (used by the tests).

## Training (`train.py`)
- `train.models: <one name or a list>`: ONLY those networks are trained (a distillation network also trains its 30-s teacher, inside the train people, as part
  of its own training); no proxy networks, no A3 / G1.  Then they are evaluated on every eligible test recording at their native input length: each member
  (Member 0 .. N-1) and the Seed Ensemble -> `split.output/test_report_<names>.csv/.json/.md`, `predictions_<names>.csv`.
- `train.models: all`: the nine networks, then the read-outs fitted inside the train people (proxy networks trained without the test people AND without one
  train person), then three reports MEASUREMENT 10 s / 20 s / 30 s: every architecture, A3, G1, final SBP and DBP ensemble.
- Grouped training is unchanged: the `seeds` members of an architecture are one module with a member axis (own weights and minibatch per member), one `.pt`
  per architecture with all members; only the evaluation separates the members.
- Every checkpoint has `<name>.pt.fp.json` (code version, full recipe, input / teacher length, train and held-out people, members, group seed, feature files
  and labels, sha256).  A checkpoint whose fingerprint matches is reused; one that does not match is REFUSED (never silently reused, never overwritten
  without `train.overwrite: true`).  The same holds for the proxy files; the read-outs are refitted when their inputs changed.

## Evaluation (`evaluate.py`, mode `split`)
Test recordings = every recording of the test people from BOTH roots that has a feature file (5min, and every 9points position).  The windows that really
exist are used (a 9points step is 240 s, a 5min step 300 s; no length is assumed); a measurement of L s starts at a multiple of L, uses L/10 consecutive
10-s windows and never crosses the end of the recording.  Subject, recording, root, position, start, end and duration are stored with every prediction
(`predictions*.csv`).  Every network of a block is scored on the same measurements.  Metrics: n, MAE (mean over people of the person's mean |error|), RMSE
(sqrt of the mean squared error over all pooled measurements), ME and SD (pooled); the seed ensemble is the mean of the member predictions, scored once.

Standalone evaluation is separate from the final ensemble: all nine architectures are evaluated at every length they support.
| architecture | 10 s | 20 s | 30 s |
|---|---|---|---|
| sbp-map-cnn-distill | deployed (A3) | deployed (A3) | deployed (A3) |
| sbp-prototype-map-distill | deployed (A3) | standalone-mean-of-windows | standalone-mean-of-windows |
| sbp-prototype-map | standalone-mean-of-windows | deployed (A3) | deployed (A3) |
| sbp-beat-transformer-10s | deployed | standalone-mean-of-windows | standalone-mean-of-windows |
| sbp-beat-transformer-20s | N/A (needs a 20-s token window) | deployed | deployed (2 token windows) |
| dbp-beat-transformer-wasserstein | deployed | deployed | deployed |
| dbp-multistream / learned-bin-selector / subbin-augmented CNN | standalone-head-only | standalone-head-only | standalone-head-only |
`deployed` = the aggregation of the deployed final ensemble (`ensemble.run_networks`, `member_values`).  NEW (only for evaluating a network on its own):
`standalone-mean-of-windows` = the network runs on every 10-s window (SBP beat 10-s network: its 5-reading chest-candidate TTA) of the measurement with
the readings of its own protocol and the window values are averaged; `standalone-head-only` = the network's OWN regression head (plain forward, no channel
TTA; median over the 9 readings, mean over windows).  The final ensemble does not use these heads: it uses the embeddings of the three DBP CNNs through the G1
ridge, which is unchanged (and is not needed for a head-only evaluation).  A network is N/A only when the measurement is shorter than its input.
The final ensemble logic is unchanged (`ensemble.py`); the stored network outputs reproduce it bit for bit (`tests/regression.py`, check h).

## Trained vs deployed
- DEPLOYED: `weights/`, the released v8.2 system (all 15 people), never written by any script.  `predict.weights_source: deployed`.  Evaluating test people with it would
  be in-sample; `evaluate.py` never does that.
- TRAINED: made by `train.py` (`split.output/models` or `paths.models`) with their own `stats.json` and `G1_ridge.npz`.  `predict.weights_source: trained`.

## Stored network outputs and checkpoints
`split.output/predictions/<InternalName>/<recording>.npz` holds the raw output of every window of a network for a recording, with a `.fp.json` fingerprint
(checkpoint sha256 and its training fingerprint, recording, feature file size / mtime, device, number of windows, readings, code version).  Aggregation to 10 / 20 / 30 s
and all metrics are recomputed from them, so a different `evaluate.duration` / `models` reuses them.  A stored output that does not match is recomputed
(`evaluate.overwrite: true` recomputes all).  `evaluate.py` also refuses checkpoints that were not trained for the current split (people, input length), have no
fingerprint, or changed after training.

## Data flow
raw ADC `(n, 24576)` int16 -> `core/preprocessing.py`: range FFT at 3 lengths -> 9 sub-bin readings `(n, 12, 18)` -> `core/feature_extraction.py`: 10-s windows ->
40-cell spectral maps, chest bin, DBP streams, beat tokens -> `core/dataset.py` (training) / `core/ensemble.py` (inference): network inputs -> `core/models/`:
nine networks x N members -> `SBP = c + 1.1 (0.85 A3 + 0.15 beat - c)`, `DBP = c + 1.3 (0.4375 G1 + 0.5625 beat - c)` (c = training centre).
Measurement lengths (`core/recipes.py`, `DURATIONS`): 10 s = 1 window; 20 s = 2 windows, SBP beat network on one 20-s token window; 30 s = 3 windows, two 20-s token windows.

## Split rule and no leakage
Test people are held out of everything that is fitted: the networks (labels, label mean / SD, centre, LDS weights, input standardisation, the 30-s teacher, the
mean-teacher pool), the proxy networks of the read-out fit, and the read-outs (G1 ridge, A3 weights; asserted in `training.fit_fold_readouts`).  Nothing is
optimised with test results.  Any in-sample number would be labelled `in-sample`.  `tests/regression.py` (checks g, i, j) verifies this.

## Tests
    python tests/regression.py --tree <this folder> --label after_v2      # CPU; saves outputs/regression/after_v2.json
    python tests/regression.py --compare --after after_v2                  # before.json (previous layout) vs after_v2.json
Checks a-h: unchanged numerics; i-o: training one architecture, all nine, standalone evaluation, predict, coverage, cache integrity, config validation
(demo scale: tiny recipes, 30-s mini feature files, a synthetic dataset in `outputs/tmp_tests/`).  Fixtures: `tests/fixtures/`.

## Known limits
See `docs/KNOWN_ISSUES.md`.  GPU training is not bit-reproducible (the CPU is); beat Transformers on GPU differ from CPU by up to ~0.1 mmHg.
