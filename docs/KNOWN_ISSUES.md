

> Note (simple tree): this list was written for the previous layout. Module names map as `train.py` -> `core/training.py` (one network), `core/lopo.py`
> (proxy networks, outer folds), `core/readouts.py` (A3 / G1 fits), `core/train_runs.py` (train_all / train_split); `evaluate.py` -> `core/scoring.py` +
> `core/evaluation.py`; `report_models.py` -> `core/report.py`; `config.py` -> `core/recipes.py`; map-network input builders `feature_extraction.*_input` ->
> `core/map_inputs.py`; command line flags (`--demo`, `--readouts`, `--lopo`) are replaced by `config.yaml` (`demo`, `split`, `evaluate.mode`);
> `verification/` is `tests/regression.py`. The content (known limits and deviations) is unchanged.

## preprocessing.py (agent PRE)

1. ADC sample order. `preprocessing._range_grids_chunk` decodes the int16 stream as I0 Q0 I1 Q1 ... (`x[0::2] + 1j * x[1::2]`).
   The recorded data fit the DCA1000 two-lane order instead (see `handover/03-TrainingAndRadarSignalProcessing/01_Radar_Signal_Processing.md`
   section 2.2). Kept unchanged on purpose: all weights were trained with this decoding. Changing it requires retraining.
2. Zero-filled frames. 115 frames in the recordings are all zeros but are not listed in `frame_clock.csv` (missing_bytes == 0), so
   `invalid` does not flag them and they are not interpolated.
3. Invalid-frame rule. Only frames with `missing_bytes > 0` in `frame_clock.csv` are invalid; a truncated `adc_data.bin` is not detected
   per frame (`load_measurement` asserts only that the requested range exists).
4. `fill_invalid` interpolates linearly with `np.interp`, which holds the edge value constant when the first / last frames are invalid
   (no extrapolation). `build_readings` fills over the whole measurement, the beat tokens later fill again inside their own window.
5. Edge rule of the sub-bin readings (k - 1/2, k - 1/4, k - 1/8 ... at k = 0 reuse the first grid column) is kept; it never reaches the
   output because readings start at absolute bin 3.
6. Long 5-minute steps: `load_radar_step` returns a memory map; `compute_range_grids` on it needs about 1 GB of output per 60000 frames.

## Beat-token Transformers (agent BEAT: models/beat_blocks.py, sbp_transformer.py, dbp_transformer.py)
- Unused parameter: every stored beat network has `etx` (12, 3, 64) (per-TX embedding). With the grouped conv stem (one token for all 33 channels) the
  forward pass never reads it, so it receives no gradient and keeps its random initial value. Kept (as `unused_tx_embedding`) so the checkpoints
  load strictly and the parameter count stays 195,042 per member.
- "Spatial" attention is only across the 2 band tokens (displacement, SCG envelope) of one beat, because the stem convolution already mixes the 33
  channels (3 TX x 11 bins). The 3 x 11 channel structure is therefore only seen by the conv stem; the TX / bin identity enters only through the
  channel order and one constant distance embedding (mean bin of the block, 14 -> same for every window).
- The SBP members (tw = (1, 0)) have an untrained DBP output column; the DBP member (RBNdm) is trained on both targets, its SBP column is trained but
  never used. Only the column of the checkpoint (`output_column`) must be read.
- `chest_candidate_predictions` rounds with `np.round` (halves to even) before clipping, as legacy; candidate bins of readings with fractional offsets
  (+-0.125 ... +-0.5) can therefore land on different integer bins than a half-up rounding would.
- `predict_members` trims beat slots that are padding in every window of a chunk with `np.nonzero(mask.any(0))[0].max()`; a chunk in which no window has
  a real beat raises (legacy behaviour; cannot happen with the deployed token builder, which guarantees >= 1 beat).
- Inference chunk size differs per member (test_batch 8 for RBSt_Laug_sbp, default 16 for the others); the result does not depend on it except for float rounding.
- bf16 autocast is used only on CUDA (checkpoint flag `amp`); the GPU outputs differ from CPU float32 by up to ~0.1 mmHg per member (known).
- The stored weights are the SWA average over the last third of 1000 steps; `loc` of a checkpoint also carries training tensors (labels `Y`, tokens
  `swa`, ...) that the new code ignores (only mu, sd, bmu, bsd, ym, ys, hp.test_batch, hp.amp are read).

## feature_extraction.py (agent FEAT). All behaviours below are kept exactly as in the legacy deployed path
1. Two different chest definitions. Map members detect the chest on their own 40-cell map (DBP members, `xr`, `bsm` on `m40`; SBP members on
   `sbp_c40`; gate bins 6..16, range 3..20), the beat pipeline on the TX-mean breathing band power over S = bins 4..19 (`beat_chest`). The two
   can differ by a bin for the same window.
2. "Breathing band 0.1-0.6 Hz" on `m40`: the 4-s segments have 0.25 Hz resolution, so the 12 breathing cells hold only the 0, 0.25 and 0.5 Hz FFT
   bins (cell 0 is the 0-Hz bin left after mean removal and tapering). On `sbp_c40` (10-s segment, 0.1 Hz) they are better resolved.
3. `detect_chest` refines the sub-bin position with the clamped neighbours also at the edges of the bin array (a peak at the first / last bin uses
   itself as the missing neighbour); `beat_chest` and `chest_candidates` set the offset to 0 at the edge of S instead. Edge peaks are
   outside the gate 6..16 for the maps, so only the beat chest can hit it.
4. Crop clamp: `map_inputs.select_crop_bins` clamps the K-bin crop into 4..20 (the "far limit"). SBP crops (K = 9) are clamped for chest >= 12 (about 10 % of
   windows); a DBP crop (K = 5) is only clamped for chest 16. The streams are computed over all 18 bins and gathered afterwards.
5. `bsm` uses the reference bins chest+1 .. chest+9 clipped into the 18-bin window; for chest >= 12 the indices repeat the last bin (bin 20).
   Its own period estimate T0 is a weak heart-rate estimator (legacy note, H10 check: median error 11.5 /min) and is used only to fold the
   waveform; the beat tokens use the separate seg3 segmentation.
6. `band_powers` is computed in complex64 (float32 rounding) whereas the maps are float64; `compute_beat_tokens` stores `W` as float16 (the
   training caches are float16; `beat_block_input` converts to float32). Both are part of the trained input distribution.
7. Maps / streams use readings filled over the WHOLE measurement; beat tokens use the unfilled reading and fill inside each window. For a measurement
   with invalid frames the two paths therefore interpolate over different spans.
8. `chest_candidates` of the whole measurement come from reading 0 only; the other readings reuse its fractional bins shifted by the reading offset
   (`candidate_chest_index`, `np.round` = half to even). Candidates are not computed for the map members (legacy tested them: no gain).
9. `training_window_starts` follows the research cache builders (reading 0 at a 2-s step, other readings at a 10-s step, also for 20-s token
   windows). The research caches were produced with scipy / numpy per window (`maps._map`, `feat_maps.window_feats`, `n7_maps.window_q`), the deployed
   path with the batched torch float64 code reproduced here; they agree to m40 <= 5e-7 and sbp_c40 <= 3e-5 (handover 03 / 02 section 5), not bit for bit.
10. Not implemented (not reached by the deployed v8.2 path): `spa`, `env`, `tmx` / `tmt` (beat-time maps), common-motion (PCA) maps, channel
   groupings `sum` / `tx` / `ch`, bin-selection rules other than `chest:o:K`, `map_candidates`, segmentation rules other than "P", the loop-resolved
   beat tokens (`cbL10`, the "L12" training augmentation of `SbpBeatTransformer10s`) and the seat-shift token rows (go +-2). Training the augmented
   beat member needs the loop-resolved range grid (research step `loop-grids`), which `preprocessing.py` does not produce.
11. `taubin_circle_centres` is fitted on every 4th frame of the window only (500 / 1000 samples per 10 / 20 s window); an SVD per (channel, bin) column.

## Map networks (models/layers.py, sbp_cnn.py, sbp_prototype.py, dbp_cnn.py; agent MAPS)
- M1. The legacy `MapModel.head` refuses DBP blocks that were trained with `ctta` (test-time channel TTA); the DBP map networks are used only through their frozen
  EMBEDDING (`embed`) feeding the G1 ridge, so their head output is never a deployed prediction. `DbpStreamNetwork.forward` returns the plain head (no channel TTA).
- M2. `DbpLearnedBinSelectorCnn` multiplies the selected maps by `1 + m - m.detach()` (a straight-through factor) also at inference; it is 1 up to float rounding
  (~1e-7). Kept as is (it is part of the verified path). Channel 13 of the whole-region pack (per-channel selector features, 36 numbers per row) is built by the
  front end but never read at inference (only the channel-selection options `csel` / `cselavg`, which the deployed member does not use, read it).
- M3. The DBP embeddings `weights/*_z.npz` hold the in-sample embeddings of the 15 training people (inputs of the G1 ridge fit), not standardisation constants; the ridge
  standardisation is in `G1_ridge.npz`.
- M4. `hp["_nch"]` is missing from the `build_args` of some members (zoo default 12); all six deployed networks use 12 map channels.
- M5. Label-density (LDS) weights, `huber`, `ccc` follow the legacy code exactly, including that the SBP trainers apply `tw = [1, 0]` (DBP output has zero loss weight in
  SBP members) while the DBP trainers have no target weights. The prototype loss is NOT weighted by LDS (legacy), only by `tw`.
- M6. The prototype members' checkpoint stores the prototypes `Cf` / `Ysess` in `loc`; they are computed by the trainer AFTER SWA + BN refresh (final network), not the EMA
  prototypes used in the training loss.

## train.py / dataset.py / config.py (agent TRN)
1. Loop augmentation of `sbp-beat-transformer-10s` (laug 0.5): the single-loop tokens are produced by `loop_features.py` (run it once after `preprocessing.py`; checked
   bit-identical to the legacy `cbL10 W_L12` / `cb10_W_T3` arrays, verification/verify_loop_features.py). Without `loops_<session>.npz` files `train.py` warns and trains without it.
2. The mean-teacher pool of the DBP map networks uses the unlabelled trial recordings (`trial_*.npz`). `preprocessing.py` only writes them if run with the trial
   recordings; without them the pool holds the training windows only (warning).
3. Random initial weights of the beat networks: the legacy layers were created in a different order than in `models/beat_blocks.py`; `train.reproduce_legacy_initialisation`
   re-draws them in the legacy order so a stored checkpoint can be retrained for the same seed. Map networks use the order of `models/`.
4. Legacy quirk kept: the DBP "check rows" use the ctta average (full input + 12 single-channel-masked inputs); `chans "0-11"` builds an all-False `kcm` in legacy (no-op).
5. `train.train_fold`, `train.predict_held_out` and `train.py --readouts` raise NotImplementedError (message `train.LOPO_MESSAGE`: nested out-of-fold predictions, per-fold G1 / A3 fits, product assembly are missing). `train.train_networks_without` trains the networks of one fold.

## TRN2 (2026-12-08): loop augmentation, trial pool, retraining checks, demo
- Loop tokens (`loop_features.py`): verified with `verification/verify_loop_features.py` on all 15 sessions: loop tokens (146, 24, 4, 33, 2, 64) and the loop-mean block are
  bit-identical (max abs diff 0) to the legacy `cbL10 W_L12` / `cb10_W_T3` caches. Bug found and fixed in `train.py` (never executed before because the loop files did not exist):
  the gather of `loop_waveforms` used 5 trailing dimensions instead of 4, which crashed the first training that used `laug` (`--demo` found it). The random-number order of the
  augmentation in the legacy trainer was not compared draw by draw: a retraining with `laug` can agree with the stored weights only statistically.
- Retraining against the stored `_fit.csv` (all 15 people, RTX 3090, GPU 4 / 5, 1 job at a time; `verification/verify_train_run.py`). None is bit-exact:
  `dbp-beat-transformer-wasserstein` (after BEAT-FIX-DONE): 1350 check rows, per-member max abs diff 4.78 mmHg (mean 0.33), ensemble-mean diff max 0.85 / mean 0.082 mmHg,
  max abs weight diff 0.101. The expected bit-identity is NOT reproduced; cause not found (forward is bit-identical, init and data statistics exact; backward-pass / kernel
  differences are untested). `sbp-beat-transformer-20s`: 1305 rows, per-member max 0.73 (mean 0.047), ensemble-mean diff max 0.10 / mean 0.014 mmHg, max weight diff 0.058.
  `dbp-multistream-cnn` (with the 6 trial recordings as mean-teacher pool: no "no trial recordings" warning): 4050 rows, per-member max 16.8 (mean 0.44),
  ensemble-mean diff max 3.96 / mean 0.144 mmHg (legacy-vs-legacy was about 0.13), max weight diff 1.10.
  `sbp-beat-transformer-10s` (with loop augmentation): NOT completed. The job reached the training loop and died with CUDA out of memory because other users filled GPU 4;
  no 3090 had enough free memory afterwards (free >= need + 3 GiB rule), so it was not retried. Its data build alone takes tens of minutes at the current machine load (about 50).
- `train.py`: dynamic import removed (`NETWORK_CLASSES` dict of classes in `train.py`; `config.NETWORK_CLASS` string table deleted). Stubs `train_fold`, `predict_held_out`,
  `fit_readouts` (`--readouts`) raise `NotImplementedError(train.LOPO_MESSAGE)`; checked: `evaluate.py --lopo` and `train.py --readouts` end with that message.
- Hygiene scan of the package (outside `verification/`): `importlib` none; `subprocess` only `predict.py` (nvidia-smi query); absolute paths none; imports of legacy / fivemin /
  runs_5min none ("legacy" appears only in comments, docstrings and the names `legacy_hp`, `reproduce_legacy_initialisation`, `rename_legacy_state`, `legacy_state_dict`).
- `--demo` (`config.DEMO`; `preprocessing.py`, `loop_features.py`, `train.py`): same functions, only sizes change (`max_seconds`, `chunk`, `recipe_changes`, members). A 5-s demo is
  impossible without changing the algorithm (10-s windows, 20-s tokens, 30-s distillation teacher), so the demo uses the first 30 s of Bao and Phat. verify_demo.py: PASS, 881 s total
  (656 s preprocessing under load ~50, each of the nine trainings 13-48 s on a 3090). Demo outputs go to `outputs/demo/` only.
- DESIGN_CONTRACT.md and REQUESTS.md were moved to `docs/dev_notes/` (copies; originals removed from the package root).
- Cause of the beat-network non-reproducibility (found after the retraining checks above, fixed in `dataset.zscore_labels`): the legacy BEAT trainers take the label mean / SD of a float64 array,
  the legacy MAP trainers of a float32 array; the SDs differ by 3.5e-5 mmHg (float32 accumulation), enough to change a retraining. `BeatTrainingSet` now uses float64 statistics
  (`float64_statistics=True`). After the fix `verify_train_data.py --members dbp-beat-transformer-wasserstein` is PASS 14/14 (label mean / SD and z-scored labels vs the deployed
  checkpoint: max abs diff 0; before: 3.5e-5 and 9.8e-6, FAIL 28/30 in the two-network run). The retrainings listed above (dbp-beat 0.082 / 0.85, sbp-beat-20s 0.014 / 0.10) were
  made BEFORE this fix; they were NOT repeated because no RTX 3090 had enough free memory afterwards (about 5 GiB free). Re-run `verify_train_run.py` for the two beat networks.

## Evaluation / training rewrite (2026-12-12): new findings
1. Standalone evaluation of a network that is not in the final ensemble of a measurement length is a NEW protocol (`standalone-mean-of-windows`: the network runs
   on every 10-s window of the measurement, the window values are averaged; no re-training, no padding).  Only `deployed` rows reproduce deployed inference.  The 20-s SBP
   beat network at a 10-s measurement is N/A.
2. SBP map readings: the feature files hold the SBP maps of the readings 0, -1, +1 only, so the split / LOPO evaluation (and every standalone SBP map row) averages 3
   readings.  `predict.py` uses 5 readings (0, +-1/2, +-1/4 bin) in the 10-s branch.  The 10-s A3 numbers of `evaluate.py` therefore differ slightly from `predict.py` by
   design (20 / 30 s: both use 3).
3. DBP CNN "head only": the head of the three DBP map CNNs is trained jointly with its embedding (DLDL head for `dbp-multistream-cnn`), but the deployed ensemble only uses
   the embedding through the G1 ridge.  The standalone row uses the plain head (no test-time channel augmentation, which the in-sample check rows of `train.py` use),
   median over the 9 readings.  Its accuracy says nothing about the G1 part of the ensemble.
4. Read-out fits (A3 weights, G1 beat targets) of the leave-one-person-out run and of the split key their tables by (person, window start): they use ONE recording per
   person, the first one with a feature file (the 5-min step).  The 9points recordings of a train person train the networks, and the 9points recordings of a test
   person are evaluated, but they do not enter the read-out fits.
5. The cross-length distillation teacher builds its 30-s windows with the start limit 290 s (`dataset.thirty_second_maps`, `distillation_targets` clamp 270 s): right for
   5-min steps, harmless for 240-s 9points steps (windows that do not fit are skipped), but a recording longer than 300 s would lose its trailing teacher windows.
6. `scoring.measurement_predictions` (A3 fit from stored member CSVs) no longer assumes 300 s: a measurement must end inside the person's last window.  Identical for 300-s data.
7. A checkpoint / proxy file whose fingerprint does not match the configuration is refused, not retrained, unless `train.overwrite: true` (a long training is never replaced by
   an edit of the YAML).  Checkpoints made before fingerprints existed have none and are refused by `evaluate.py` (it cannot show that the test people were excluded).
8. `evaluate.py` stores the raw network outputs per recording and network (`split.output/predictions`), not per measurement length; they are valid for every `evaluate.duration`.
   An aggregated cache is not kept (it is recomputed from the stored outputs in seconds).

## Final review (2026-12-14): findings in this folder
1. The training centre `cen` (mean label of the training recordings) depends on which feature files existed when a network was trained.  Checkpoints made while `process.py`
   was still running disagreed with each other (`build_stats`: "centre differs").  `train.py` now compares every existing checkpoint with the people / centre of the CURRENT
   features (and the fingerprint covers the feature files), retrains stale ones, and `evaluate.py` refuses them.  Proxy files carry no such information in the old format:
   they are adopted only if newer than all features.
2. A read-out fit that was interrupted leaves an empty `stats.json`; it is now treated as "no read-outs" (final ensemble not evaluated, message printed) instead of a JSON error.
3. `train.batch_size` overrides every network's batch size, `models.<name>.batch_size` is used when it is null; the batch size is part of the recipe in the fingerprint, so
   changing it makes existing checkpoints stale.
