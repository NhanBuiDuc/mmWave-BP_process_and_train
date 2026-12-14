# Developer guide

For an engineer who has to change the system.  Rule of the code: plain functions, explicit tables in `core/recipes.py`, no plug-in layers.
Every place a recipe below tells you to edit carries a comment `# EXTENSION POINT:` (`grep -rn "EXTENSION POINT" core`).
Commands: `COMMANDS.txt`.  Import graph: comment block of `core/__init__.py`.  Known limits: `docs/KNOWN_ISSUES.md`.

## 1. Data flow

| stage | module | in -> out (n = frames at 200/s) |
|---|---|---|
| readings | `core/preprocessing.py` | `adc_data.bin` -> adc (n, 24576) int16 -> 3 range grids -> 9 readings (n, 12, 18) complex |
| features | `core/feature_extraction.py` | readings -> per 10-s / 20-s window: maps (40 cells), DBP streams, beat tokens, chest bin |
| feature files | `process.py` | `data/features/<recording>.npz` (+ `loops_<recording>.npz`) |
| model inputs | `core/dataset.py` (training), `core/ensemble.py` (inference) | features + Omron labels -> input cubes / beat blocks |
| networks | `core/models/` | nine networks x 12 members (one module with a member axis) |
| read-outs | `core/ensemble.py` (functions), `core/readouts.py` (fit) | A3 weights (SBP maps), G1 ridge (DBP maps) |
| ensemble | `core/ensemble.py` | `SBP = c + 1.1 (0.85 A3 + 0.15 beat - c)`, `DBP = c + 1.3 (0.4375 G1 + 0.5625 beat - c)` |
| metrics / reports | `core/scoring.py`, `core/report.py`, `core/evaluation.py` | measurements -> MAE, RMSE, ME, SD tables |

## 2. Where things are stored

| path | content | written by |
|---|---|---|
| `weights/` | DEPLOYED v8.2 (all 15 people): `<internal>.pt`, `_fit.csv`, `_z.npz`, `G1_ridge.npz`, `stats.json` | nobody (read-only) |
| `data/features/` | features of every recording | `process.py` |
| `outputs/split/models/` | TRAINED checkpoints (train people only) + `.pt.fp.json` fingerprints + own `stats.json`, `G1_ridge.npz` | `train.py` (`split.enabled: true`) |
| `outputs/split/pairs/<proxy>/<person>.npz` | proxy-network predictions (+ `.fp.json`) for the read-out fit | `train.py`, all nine networks |
| `outputs/split/predictions/<internal>/<recording>.npz` | stored raw network outputs of the test recordings (+ `.fp.json`) | `evaluate.py` / `train.py` |
| `outputs/split/test_report*.md/.csv/.json`, `predictions*.csv` | reports | `evaluate.py` / `train.py` |
| `outputs/models/` | TRAINED on all recordings (no test set) | `train.py` (`split.enabled: false`) |
| `outputs/lopo/` | `folds/<person>/`, `pairs/`, `lopo_*.csv`, `lopo_metrics.json` | `evaluate.py` mode `lopo` |

Fingerprint = JSON next to a file (`utils.write_fingerprint`): code `VERSION`, the full `Recipe`, train / held-out people, members, group seed, size + mtime
of the feature files, labels, sha256 of the file.  A checkpoint whose fingerprint matches is reused; one that does not match is REFUSED unless
`train.overwrite: true` (or another output folder).  The deployed `weights/` have no fingerprint and are never trained over.

## 3. Recipes (what to edit, what to re-run)

Names: readable (`sbp-prototype-map`, used in config / logs / reports) <-> internal (`PSxi_sbp`, the checkpoint file stem), table `recipes.INTERNAL_NAME` /
`READABLE_NAME`.  Never rename an internal name: stored checkpoints and research tables use it.

**Change a loss or a hyper-parameter** of a network: the `Recipe` in `core/recipes.py` (`_SBP_MAP`, `_DBP_MAP`, `_BEAT` or the `_recipe(...)` call).  A new
loss term: `training.map_loss` (map networks) / `training.beat_loss` (beat networks), the loss function itself in `core/models/`.  Re-run: `train.py` with
`train.overwrite: true` (every `Recipe` field is in the fingerprint, so the old checkpoint is refused otherwise); features are NOT re-made; evaluation then
recomputes the stored outputs of that network by itself (checkpoint sha256 changed).  The read-outs (A3 / G1) are refitted when all nine are trained.
Do not add or rename a `Recipe` field casually: the field set is part of every fingerprint (all checkpoints become stale).

**Add a network**: (1) class in a file of `core/models/` and one line in `models/__init__.py` (`NETWORK_CLASSES`); (2) a `TRAIN_INPUT` entry and a
`_recipe("readable-name", internal_name="...", ...)` entry in `recipes.py` (the order of `RECIPES` is the training order); (3) a block under `models:` in
`config.yaml` (`input_s`); (4) input builder: map networks `feature_extraction.*_input` + `dataset.build_*_windows`, beat networks
`beat_blocks.chest_anchored_block`; (5) the report row is generated from `RECIPES` (`report.network_specs`); a new family also needs a branch in
`evaluation.network_value`; (6) to put it in the final ensemble: member name in `recipes.DURATIONS[d]`, the same in the `ensemble:` block of `config.yaml`
(validated), its weight in `ensemble.combine_sbp / combine_dbp`, and a new read-out fit (section "add a read-out").  Re-run: `train.py` (that network only:
`train.models: <name>`), `evaluate.py`; features only if the input needs a stream that the feature files lack (`process.overwrite: true`).

**Add a measurement duration**: `recipes.DURATIONS[d]` (windows, readings, members, shrink / share), `feature_extraction.BEAT_SLOTS[d]` (token slots), the
`ensemble:` block of `config.yaml` (validated against `DURATIONS`).  A duration that is not a multiple of 10 s needs a new window rule in
`evaluation.measurement_windows` and `prediction.predict`.  The A3 weights of a new length must be fitted (`readouts.fit_readouts` needs stored
out-of-fold SBP tables of that length: the stored ones exist for 10 / 20 / 30 s only).  Re-run: `train.py` (read-outs), `evaluate.py`; features not.

**Add a data root or recording type**: a new root is one more line in `data.roots` of `config.yaml` (no code).  `settings.recordings()` scans every root for
session folders with `adc_data.bin` + `bp_readings.csv`: a session with one radar row in `steps.csv` (or no `steps.csv`) is ONE recording named like
the folder (`5min`); a session with several radar steps gives one recording per step, `<folder>__<P1..P9>` (`9points`).  Labels: `dataset.read_labels`
(first / last Omron row for one radar step, the two cuff readings around the step otherwise); person: `dataset._subject_of` (`session.json`, else folder
name `<date>_<Person>_lan<k>`), spelling fixes in `SUBJECT_ALIASES`.  A new layout of the session folder needs a branch in those two functions and in
`preprocessing.radar_step_frames`.  Re-run: `process.py` (new recordings only; finished files are skipped), then `train.py` (people and recordings are in
the fingerprint: everything retrains).  New people: also `recipes.ALL_PEOPLE` (order of the leave-one-person-out pairs; only `evaluate.mode: lopo` uses it).

**Change the test people**: `split.test_people` / `split.train_people` in `config.yaml` (the rule: `train_runs.split_people`).  Re-run: `train.py` (held-out
people are in the fingerprint: stale checkpoints are refused, use `train.overwrite: true` or another `split.output`); no features.

**Add a metric**: compute it in `scoring.score_predictions`, add the column name to `NETWORK_COLUMNS` / `READOUT_COLUMNS` / `MEMBER_COLUMNS` in `report.py` and
the value in `report._row`.  Re-run: nothing (`evaluate.py` mode `from-csv` rebuilds a report from `predictions*.csv`; stored network outputs are reused).

**Add a read-out** (a fitted combination on top of the networks): fitting function in `ensemble.py` (beside `fit_g1_ridge`, `choose_a3_weights`), grids in
`recipes.py` section 7, call it in `readouts.fit_readouts` and `readouts.fit_fold_readouts`, store it in `readouts.build_stats` (`stats.json`), read it in
`ensemble.load_readouts`, use it in `ensemble.combine_*`, add a table row in `report.READOUTS`.  Re-run: `train.py` with all nine networks (read-outs are
refitted when their inputs changed); the deployed `weights/` do not contain it.

**Change preprocessing / features**: `preprocessing.py` / `feature_extraction.py` (their constants are the first block of each file; the 23-step
library `preprocessing_steps.py` must keep giving the same numbers, check b).  Re-run: `process.py` with `process.overwrite: true`; the feature files are in
every training fingerprint, so all checkpoints become stale and need `train.overwrite: true`.  The deployed weights were trained with the old
features: `predict.py` with `weights_source: deployed` would then no longer match them.

## 4. Tests to run after a change (CPU, demo scale, `nice -n 10`; GPU 0 is never used)

    nice -n 10 python tests/regression.py --tree . --label mycheck --only <letters>
    python -m py_compile $(find . -name "*.py")

| you changed | run |
|---|---|
| preprocessing / features | a, b, c, h |
| a network class or a recipe | c, f, i, j |
| ensemble / read-outs | a, d, e, h, j |
| split, fingerprints, caches | g, n, j |
| reports, metrics, evaluation | d, h, k, p |
| `config.yaml` keys / validation | o, i |
| anything | all (`--only abcdefghijklmnopq`, about 1-2 h on a busy CPU), then `--compare` against `before_handover.json` |

`q` checks that the code still reads old checkpoints / fingerprints (golden files in `tests/fixtures/compat/`) and that the numbers mirrored in
`core/models/` equal the recipes.  Test scratch output is `tests/scratch/` (not part of the handover).
