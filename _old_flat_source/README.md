# mmwave_bp: radar blood pressure (v8.2 refactor)

Estimates systolic / diastolic blood pressure (SBP / DBP) from 10, 20 or 30 s of raw 60 GHz radar ADC data (TI IWR6843AOP, 200 frames/s,
3 TX x 4 RX = 12 virtual channels). Radar only: no ECG, demographics or distance metadata; BP values are used only as training labels.
Pure Python / NumPy / SciPy / PyTorch. Known deviations and unimplemented parts: `KNOWN_ISSUES.md`.

## Install
    pip install -r requirements.txt        # python 3.12, numpy 2.4.4, scipy 1.17.1, pandas 3.0.2, torch 2.11.0

## Files
| file | responsibility |
|---|---|
| `preprocessing.py` | ADC -> range FFT grids (512 / 1024 / 2048 points) -> 9 sub-bin readings (raw and gap-filled); writes training feature files |
| `feature_extraction.py` | window maps (40 frequency cells), chest bin, DBP streams, beat tokens, chest candidates; network input builders |
| `loop_features.py` | single-chirp-loop beat tokens (training augmentation `laug` of the 10-s beat network) |
| `models/` | the nine networks (`layers.py` grouped layers, `sbp_cnn.py`, `sbp_prototype.py`, `sbp_transformer.py`, `dbp_cnn.py`, `dbp_transformer.py`, `beat_blocks.py`) with their losses and `from_checkpoint` |
| `ensemble.py` | combination of the members (A3 weights, G1 ridge, shrink, products) -> final SBP / DBP |
| `predict.py` | one measurement -> SBP / DBP |
| `utils.py` | demo helpers: `progress` (tqdm wrapper), `describe` / `stage` (shape and dtype lines), `--no-progress` / `--quiet` switches |
| `config.py` | the `Recipe` of every network, training order, `DEMO` sizes |
| `dataset.py`, `train.py` | labels, window tables, normalisation, LDS weights; training loop (AdamW, SWA, BatchNorm refresh), check predictions, checkpoints |
| `evaluate.py` | MAE / ME / SD / baseline scores from prediction CSVs (`--from-csv`); `--lopo` (leave-one-person-out by retraining) |
| `weights/` | deployed checkpoints `<name>.pt`, in-sample `_fit.csv`, DBP embeddings `_z.npz`, `G1_ridge.npz`, `stats.json` |
| `verification/` | tests against the research code (may import it; the package may not) |

## Data format
A session folder `<date>_<name>_lan<n>/` holds `adc_data.bin` (int16, 24576 values per frame), `frame_clock.csv` (`missing_bytes` marks lost
frames), `steps.csv` (radar step = the 5-minute recording) and `bp_readings.csv` (two Omron readings; their mean is the label of the person).
Units: 200 frames/s, range bin = 4.683 cm, readings `go` in (0, -1, 1, 3, -3, 4, -4, 5, -5) = sub-bin offsets.

## Preprocessing pipeline (`preprocessing.py` -> `feature_extraction.py`)
1. load: `load_measurement` / `load_radar_step` (frames, invalid-frame flags);
2. range grids: DC removal per chirp, FFT at three lengths, mean over the 4 loops;
3. readings: HPF compensation, bins 3..20 -> (n_frames, 12, 18) per reading; raw copy (beat tokens) and gap-filled copy (maps);
4. windows -> multitaper spectra -> 40 frequency cells (`m40`, `sbp_c40`), chest bin, position channels, DBP streams (`bsm, xr, xra, hf, xr_rx, xra_rx`);
5. beat pipeline: Taubin circle fit, unwrapped displacement, band-pass, SCG envelope, beat segmentation -> tokens (K beats, 33 channels, 2 bands, 64 samples);
6. chest candidates (bins around the chest used by the beat networks).
`feature_extraction.py` documents which research cache each stage replaces.

## The nine networks
Every network is 12 independent members (seeds) in one grouped module: input -> output `(G = 12, B, n_outputs)` z-scored (SBP, DBP).
| name (`--model`) | weights | input per window | output used |
|---|---|---|---|
| `sbp-map-cnn-distill` | XSxikdO_sbp | maps (12 ch, R bins, 40 cells) | SBP |
| `sbp-prototype-map-distill` | PSxikdO_sbp | same + prototypes | SBP |
| `sbp-prototype-map` | PSxi_sbp | same + prototypes | SBP |
| `sbp-beat-transformer-10s` | RBSt_Laug_sbp | tokens (K=24, 33, 2, 64) | SBP |
| `sbp-beat-transformer-20s` | RBS20t_sbp | tokens (K, 33, 2, 64), 20-s windows | SBP |
| `dbp-multistream-cnn` | BSXaDHn_dbp | maps + 4 extra streams | DBP embedding (320-d) |
| `dbp-learned-bin-selector-cnn` | NXa2n_dbp | whole search region, learned 5-bin selector | DBP embedding |
| `dbp-subbin-augmented-cnn` | BSXaHA_dbp | maps + streams, 9 readings | DBP embedding |
| `dbp-beat-transformer-wasserstein` | RBNdm_dbp | tokens (K, 33, 2, 64) | DBP |
The DBP map networks feed the frozen G1 ridge; SBP = A3 combination of map and beat members (`ensemble.py`).

## Commands
Inference (CPU default; `--device cuda` picks a GPU other than GPU 0):

    python predict.py --session-dir <session folder> --start-s 0 --duration 20

Training feature files and training (GPU: never GPU 0, one job at a time):

    python preprocessing.py --data <sessions> --out data/features [--trial-data <unlabelled recordings>]
    python loop_features.py --data <sessions> --features data/features
    python train.py --model dbp-multistream-cnn --device cuda:3 --data <sessions>      # or --all
    python evaluate.py --from-csv <predictions.csv> ...

Quick demo of the whole flow (same functions and code paths as the full run; `config.DEMO` only shrinks sizes):

    python preprocessing.py --data <sessions> --out outputs/demo/features --demo     # first 30 s of Bao and Phat, 15 range batches
    python loop_features.py --data <sessions> --features outputs/demo/features --demo
    python train.py --all --demo --device cuda:3 --data <sessions>                    # 22 windows, 6 steps, 2 members; writes outputs/demo/models
    python verification/verify_demo.py --data <sessions> --device cuda:3              # runs all of the above, PASS / FAIL + timings

A 5-s demo is not possible without changing the algorithm: the shortest window of the pipeline is 10 s, the 20-s / 30-s windows need that
much data, and the 30-s teacher of the distillation needs 30 s. The demo therefore uses 30 s.

## Progress bars and shape logs
Every long loop shows a `tqdm` bar (range-FFT chunks, readings, window maps, beat-token windows, chest candidates, sessions, training steps with the
loss and learning rate in the postfix, BatchNorm refresh, the nine networks of `--all`, the steps of `process_sample.py`). Every main stage prints
one line at entry (input shapes, dtypes) and one at exit (outputs, elapsed time), for example
`[range grids] in: adc (2000, 24576) int16` ... `[range grids] out: grid512 (2000, 12, 42) complex64, ... (12.3 s)`; the training prints the
input cube, the first batch, members, parameters per member, steps, batch size, learning rate, first / last loss and the saved checkpoint size.

| flag (`preprocessing.py`, `loop_features.py`, `train.py`, `process_sample.py`, `evaluate.py`, `predict.py`) | effect |
|---|---|
| `--no-progress` | no tqdm bars (module switch `utils.PROGRESS`) |
| `--quiet` | no shape / dtype / timing lines (module switch `utils.VERBOSE`); warnings, results and the `process_sample.py` step reports stay |

The logging changes no computation, order or random draw. In the training loops the loss is read (`loss.item()`, one GPU sync) only every
`train.LOSS_EVERY` = 25 steps for the bar and the log.

## Process one sample step by step
`process_sample.py` runs the processing of ONE measurement stage by stage so that every intermediate result can be inspected. The session folder needs only
`adc_data.bin`, `frame_clock.csv` and (normally) `steps.csv`; no label file is read. Each step reads the previous step's `.npz` from `--work-dir`, writes its own
`.npz` and prints shapes, dtypes, timing and a few sanity numbers, so any step can be run alone later in a new process (start / duration are stored in the files).

    python process_sample.py --list                                             # steps, what each reads / writes
    python process_sample.py --session-dir <folder> --start-s 0 --duration 10 --work-dir out/s1 --step 1
    python process_sample.py --work-dir out/s1 --step 2                         # ... then 3, 4a, 4b, 4c, 4d (or 4 = 4a..4d), 5
    python process_sample.py --session-dir <folder> --work-dir out/s1 --from 3 --to 5
    python process_sample.py --session-dir <folder> --work-dir out/s1 --all     # add --device cuda for the maps of step 4a

| step | name | function(s) | file written |
|---|---|---|---|
| 1 | load | `load_measurement` | `load.npz` (adc int16, invalid mask) |
| 2 | range-grids | `compute_range_grids` | `grids.npz` (grid512 / 1024 / 2048) |
| 3 | readings | `build_readings` | `readings.npz` (raw / filled, 9 reading ids) |
| 4a | maps | `compute_window_maps` | `maps.npz` (m40, hf, bsm, xr, xra, xr_rx, xra_rx, chest, sbp_c40) |
| 4b | chest-crop | `detect_chest`, `select_crop_bins` | `chest_crop.npz` (diagnostic) |
| 4c | beat-tokens | `compute_token_windows`, `chest_candidates` | `tokens.npz` (10-s and, for 20 / 30 s, 20-s tokens) |
| 4d | assemble | (gathers 4a + 4c as `extract_features` does) | `features.npz` |
| 5 | model-inputs | `sbp_map_input`, `dbp_multistream_input`, `dbp_selector_input`, `beat_input_with_candidates` | `model_inputs.npz` |

`--duration` is 10, 20 or 30 s (default 10); if the recording is shorter than start + duration the script stops with a clear error. 10 s (one window) is the
shortest honest measurement: the windows of the algorithm are 10 s long, so there is no shorter option. Step 5 needs only `weights/stats.json`, no checkpoint
and no dataset. `verification/verify_process_sample.py` checks the steps against `verification/fixtures/bao_L10`.

## Preprocessing as 23 steps
`preprocessing_steps.py` writes the preprocessing as the 23 steps of the research pipeline (`configs/fivemin.yaml -> preprocess_steps`): `step_01_range_grids` ...
`step_23_chest_slots`, each a thin call of the verified functions of `preprocessing.py` / `feature_extraction.py` / `loop_features.py` (docstring: maths, inputs, outputs,
function called, research cache). `run_preprocessing(session_dir, start_s, duration_s, steps, skip, state, ...)` calls them in order and returns the dict `results`
keyed by the step names. Mode (a) measurement: give `start_s`, `duration_s` (10 / 20 / 30); mode (b) whole 5-minute step (training): `duration_s=None` (`max_seconds` for a slice).
`steps=[1, 3]` / `skip=[2]` run a few steps; `state=<dict or folder of save_results>` supplies earlier results; a missing input raises `StepInputError` naming the step to run first.
Window maps are one shared computation (`all_maps` of steps 05 / 15, picked by 08, 09, 13, 14, 16, 17); step 10 is not run by default because step 11 repeats its work.

| # | name | inputs | outputs |
|---|---|---|---|
| 01 | range-grids | adc | grid512, grid1024, grid2048 |
| 02 | loop-grids | adc | grid_loops (n, 4, 12, 42) |
| 03 | fine-grids-quarter | adc or the grids of 01 | grid1024 |
| 04 | fine-grids-eighth | adc or the grids of 01 | grid2048 |
| 05 | selection-maps | grid512, invalid | m40, chest, sbp_c40, all_maps (readings 0, -1, 1) |
| 06 | bsm-stream | grid512, invalid, m40 | bsm |
| 07 | spa-stream | - | **skipped**: "spa" is read only by a research driver, no deployed network uses it |
| 08 | coherence-streams | invalid, all_maps (or grid512) | xr |
| 09 | coherence-streams-b | invalid, all_maps (or grid512) | xra |
| 10 | beat-raw-windows | grid512, invalid | ph, env, bpl of 10-s / 20-s windows (diagnostic; not run by default) |
| 11 | beat-tokens | grid512, invalid | tok10, tok20 (readings 0, -1, 1) |
| 12 | beat-times | - | **skipped**: tmx / tmt are read by no deployed network |
| 13 | channel-grouped-streams | invalid, all_maps (or grid512) | xr_rx, xra_rx |
| 14 | high-frequency-stream | invalid, all_maps (or grid512) | hf |
| 15 | fine-readings-dbp | grid1024, grid2048, invalid | m40, chest, bsm, xr, xra, hf, all_maps (fine readings) |
| 16 | fine-readings-sbp | invalid, all_maps of 15 (or the grids) | sbp_c40 (fine readings; 10-s measurement only) |
| 17 | fine-readings-grouped | invalid, all_maps of 15 (or the grids) | xr_rx, xra_rx |
| 18 | beat-tokens-fine | grid1024, grid2048, invalid | tok10, tok20 (fine readings) |
| 19 | token-copy | - | **skipped**: a file link in the research code, no data |
| 20 | channel-beat-tokens | tokens of 11 | block10, block20 (anchored 33-channel block) |
| 21 | loop-beat-tokens | grid_loops, invalid, tok10[0] | loop10_W (training augmentation) |
| 22 | fine-beat-tokens-cb | tokens of 18 | block10, block20 of the fine readings |
| 23 | chest-slots | tokens of 11 (+ 18) | cand10 / cand20, slots10 / slots20 (chest test-time augmentation rows) |

    python preprocessing_steps.py --list
    python preprocessing_steps.py --session-dir <session> --start-s 0 --duration 10 --out out/steps              # all steps, saved (one .npz per step)
    python preprocessing_steps.py --session-dir <session> --duration 10 --steps 1 2 3 --out out/a               # a few steps
    python preprocessing_steps.py --session-dir <session> --duration 10 --steps 5 8 11 --state out/a --out out/b   # others, from the saved ones (new process)
    python preprocessing_steps.py --session-dir <session> --max-seconds 30 --out out/train30                    # whole-step (training) layout, first 30 s
    python verification/verify_preprocessing_steps.py                                                           # PASS / FAIL vs fixtures and training feature files

## Verification (run 2026-12-08 on this machine; numbers are the scripts' own output)
| script | result |
|---|---|
| `verify_preprocessing.py` | ALL PASS 45/45 (grids, readings, loaders: max abs diff 0) |
| `verify_feature_extraction.py --no-inputs` | PASS 2/2 groups (features max abs diff 0, `m40` <= 5e-7 tolerance; network input cubes skipped) |
| `verify_map_models.py` | PASS (embeddings and forward vs legacy: max abs diff 0) |
| `verify_beat_models.py` | PASS 40/40 (forward, losses: max abs diff 0) |
| `verify_predict.py` | PASS 36/36 (final SBP / DBP vs legacy and reference values: max abs diff 0) |
| `verify_evaluate.py` | PASS 23/23 |
| `verify_loop_features.py` | PASS for all 15 sessions: loop tokens and loop-mean block bit-identical to the legacy caches |
| `verify_train_config.py` | PASS (hp of all nine recipes equal the stored `hp`) |
| `verify_train_data.py` | maps and beat tokens: PASS (maps <= 8.7e-5; beat network PASS 14/14 after the label-statistics fix, all exact) |
| `verify_train_run.py` | retraining vs stored fits, ensemble-mean diff (mean / max mmHg): DBP beat 0.082 / 0.85, SBP beat 20 s 0.014 / 0.10, DBP multistream CNN 0.144 / 3.96; made before a label-statistics fix and not repeated; SBP beat 10 s not completed (GPU memory); `KNOWN_ISSUES.md` |
| `verify_demo.py` | PASS, total 881 s (656 s preprocessing under a machine load of about 50; nine trainings 13-48 s each on an RTX 3090) |

## Limitations
- Leave-one-person-out retraining and read-out fitting (`train.train_fold`, `train.predict_held_out`, `train.py --readouts`, `evaluate.py --lopo`) are implemented, see
  "Leave-one-person-out and read-out fitting" below (3 SBP map readings at 10 s, rx grouping for every fold).
- Retraining is statistical, not bit-reproducible (GPU rounding); see `KNOWN_ISSUES.md` for the measured differences.
- Kept research quirks (ADC sample order, unflagged zero frames, ...): `KNOWN_ISSUES.md`.

## Leave-one-person-out and read-out fitting
Both parts that were missing are implemented (`train.py`, `evaluate.py`, `ensemble.py`); they follow the legacy method (`final_v8.py`: `ridge_g1`, `choose_a3`,
`onefold`; `newn4/autow.py`, `newn15/ridge15.py`, `newloss/lopo_rbn.py` with `RB_PAIR`) without a cheaper substitute.

**Method (held-out person o).** (1) The nine networks are trained on the other 14 people, 12 seeds each (`train.train_fold`; the SBP map CNN without
distillation, "XSxi", is trained in addition: it is the A3 stand-in of the legacy rule). (2) The read-outs of the fold are fitted only on the 14 training
people, from predictions of models that saw neither o nor the person they predict: for every unordered pair {a, b} a *leave-two-out* proxy network is trained
on the other 13 people and predicts both a and b (`train.train_pair`; proxies in `config.LOPO_PROXIES`: the DBP beat Transformer, the SBP prototype map
network "PSxi" and "XSxi"; 105 pairs each). The ridge target of person i in fold o uses the beat proxy of the pair {o, i}; the A3 criterion of fold o is
the mean over the 14 people i of the product error of the proxies of the pairs {o, i}. (3) `ensemble.fit_g1_ridge` (alpha, lambda by an inner
leave-one-person-out over the 14 people on the product error) and `ensemble.choose_a3_weights` (simplex grid, step 0.0125, ties to equal weights)
fit the fold's G1 ridge and A3 weights (`train.fit_fold_readouts`, written as `G1_ridge.npz`, `stats.json`, `choices.json` into the fold folder);
(4) `train.predict_held_out` runs the deployed code path (`ensemble.run_networks`, per-seed products of `ensemble.py`) with the fold's networks and
read-outs on the stored features of o for all 30 / 15 / 10 measurements of 10 / 20 / 30 s; the seed mean is the prediction (halves = seeds 0-5 / 6-11).
Output: product CSVs in the format of `data/reference_predictions/v8.2_*.csv` and a metrics table (`evaluate.py --from-csv` scores them).

    # fit the deployed read-outs (G1 ridge, A3 weights) of networks trained on all 15 people; default inputs = the stored legacy out-of-fold files
    python train.py --readouts --models outputs/models [--lopo-dir outputs/lopo/lopo_oof]      # writes G1_ridge.npz, stats.json, choices.json there
    python predict.py --session Bao --data-root <5min> --duration 20 --device cuda --weights-dir outputs/models
    # whole leave-one-person-out evaluation (sequential, one GPU) or the parallel resumable scheduler
    python evaluate.py --lopo --data-root <5min> --output-dir outputs/lopo --device cuda:3
    bash outputs/lopo/run_lopo.sh                    # 15 folds + 3 x 105 pairs, <= 3 jobs, <= 2 per GPU, never GPU 0; resume = run it again
    bash outputs/lopo/status.sh                      # progress
    python evaluate.py --lopo --no-train --data-root <5min> --output-dir outputs/lopo --device cuda:3     # read-outs + predictions + metrics from the finished jobs
    python evaluate.py --from-csv outputs/lopo/lopo_*_L*.csv

**Deviations from the legacy LOPO (kept honest).** (a) The training feature files hold the SBP map of the readings 0, -1, +1 only, so the 10-s SBP map
members (and their leave-two-out A3 weights) use 3 readings instead of the deployed 5 (the 10-s beat member keeps its 5 readings); the 20 / 30-s branches
are unchanged. Effect on a deployed 10-s prediction of Bao: 0.04 mmHg. (b) The DBP multistream CNN uses the per-RX grouping for every fold (legacy: a nested
choice rx / ch per fold; the package implements only the deployed rx). (c) Retraining is statistical (GPU rounding), see `KNOWN_ISSUES.md`.

**Verified** (`verification/verify_lopo.py`, `verification/verify_evaluate.py`, CPU): `train.fit_readouts` on the stored out-of-fold files reproduces
`weights/` (G1 alpha 0.25, lambda 10 for all seeds, mu / sd / w / b max diff 7e-16; A3 weights 10 / 20 / 30 s = (0, 1), (0.1375, 0.8625), (0.175, 0.825); the
`stats.json` it writes equals the deployed one); `train.fit_fold_a3` equals the legacy `newn4/autow.choose` exactly (max |dw| 0) on identical leave-two-out
tables; `fit_g1_ridge` with the stored leave-two-out beat predictions (`inner_RBNdmp_dbp.csv`) and the deployed embeddings of the other 14 people gives the stored
per-fold alpha and lambda (Bao 0, SamChen 0.75, Phuc 0.5, YingLi 0.25; lambda 10: indication, the fold's own embeddings were never stored);
`train.predict_held_out` with `weights/` on the stored Bao features reproduces the deployed Bao values (L20 107.872 / 73.389, L10 DBP 74.082 exactly; L10 SBP
108.051 vs 108.014 because of deviation (a)); the 12 reported MAE (SBP 4.617 / 4.356 / 4.316, DBP 5.145 / 4.909 / 4.846) from the stored product CSVs.

**Pilot (2026-12-09, held-out Bao, RTX 3090, machine load 40-150, jobs at nice 10).** Fold Bao: nine networks + XSxi proxy 96 min wall (training itself 13 min: XSxikdO 25 s,
PSxikdO 29 s, PSxi 16 s, RBSt_Laug 351 s, RBS20t 158 s, BSXaDHn 40 s, NXa2n 62 s, BSXaHA 40 s, RBNdm 62 s, XSxi 14 s; the rest is data building and the in-sample check rows,
which the fold jobs now skip for the SBP / beat networks). Leave-two-out pairs: PSxi 47 s, XSxi 34 s, RBNdm 295 s per pair (about 150-200 s with the beat-block cache).
GPU memory peak per job 3.6 GiB (fold) / 1.1 GiB (beat pair) / 0.6 GiB (map pair). Nested read-outs of fold Bao (103 s CPU): G1 alpha 0 / lambda 10 (stored legacy: 0 / 10),
A3 weights 10 s (0, 1), 20 s (0, 1), 30 s (0.4, 0.6) (stored legacy: (0, 1), (0, 1), (0.45, 0.55)). Bao measurements, retrained vs stored legacy LOPO (person MAE):
SBP 1.050 / 0.982 / 0.989 (1.046 / 1.005 / 1.030), DBP 2.839 / 2.470 / 2.240 (2.772 / 2.458 / 2.243) for 10 / 20 / 30 s; mean |difference| of the individual
predictions 0.04-0.15 mmHg. Full run estimate: about 8 h of GPU training (15 folds 3.3 h, 315 pairs 4.8 h), 20 h of job time under the present load, 3 jobs in parallel.

**End-to-end check with the NEW networks and NEW read-outs** (`outputs/models` trained on all 15 people, `train.py --readouts` with the stored legacy out-of-fold files
-> alpha 0.25, lambda 10, A3 weights as deployed; `predict.py --weights-dir outputs/models`, CPU): Bao L10 SBP 108.01 / DBP 74.16 (deployed 108.014 / 74.082), L20 107.83 / 73.40
(deployed 107.872 / 73.389). Differences <= 0.08 mmHg (GPU noise of the retrained map networks; the beat members are bit-identical).

## Per-duration configuration, per-model error report, train / test split
* `config.yaml` has a `durations:` block with separate sub-blocks `10:`, `20:`, `30:` (windows per measurement, readings, A3 / beat / DBP members,
  product shrink and shares) and a `train_input:` block (training window length and extra streams of every network). `ensemble.py`, `evaluate.py`,
  `train.py` and `config.py` read them through `settings.duration(d)` / `settings.train_input(name)`; the values equal the deployed constants.
  The A3 weights stay in `weights/stats.json` (they are fitted, not configured).
* `python evaluate.py --per-model` (or `evaluate.mode: per-model`) prints the error of each of the nine networks (MAE, ME, SD, -S MAE, the MAE of its 12
  members: mean / best / worst), the read-out parts (A3, G1 ridge, beat) and the final product, and writes `outputs/lopo/per_model_metrics.csv/.json`.
  Options: `--model`, `--duration`, `--per-member`, `--per-person`, `--json`, `--csv`. Code: `report_models.py`. The `_fit.csv` files of the folds
  are IN-SAMPLE predictions of the training people, so the held-out numbers are recomputed by running the stored fold networks (no retraining).
  The own head of a DBP map network is shown marked "head only": the product uses only its embedding through the G1 ridge.
* Train / test split: `split:` block of `config.yaml`; `python train.py` trains on the train people only, fits G1 / A3 inside them and reports the test
  people (`outputs/split/test_report.*`); `python evaluate.py --split` recomputes the report. `--no-split` restores training on all recordings.
