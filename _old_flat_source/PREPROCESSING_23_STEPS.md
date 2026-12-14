# Preprocessing in 23 steps: from raw ADC to network input tensors

Code: `preprocessing_steps.py` (the 23 steps as plain functions `step_01_range_grids` ... `step_23_chest_slots`, run in order by
`run_preprocessing`), which calls the verified functions of `preprocessing.py`, `feature_extraction.py` and `loop_features.py`.
Run it with `python preprocessing_steps.py --list` (steps), or
`python preprocessing_steps.py --session-dir <session> --start-s 0 --duration 20 --out out/steps` (all steps, results saved).
All shapes below were printed by a real run (session `20261105_Bao_lan1`, 20-s measurement, CPU) or read from a real training feature file.

## 0. Notation and the two modes

| symbol | meaning |
|---|---|
| n | frames, 200 per second (10 s = 2000, 20 s = 4000, 5 min = 60000) |
| 24576 | int16 values per frame = 256 samples x 4 RX x 3 TX x 4 loops x (I, Q) |
| 12 | virtual channels = 3 TX slots x 4 RX (order TX slot x 4 + RX) |
| 18 | range bins 3..20 of a reading (14 cm .. 94 cm, 4.683 cm per bin) |
| 40 | log-frequency cells of a map (0.1 .. 50 Hz; `hf`: 50 .. 100 Hz) |
| go | reading id = sub-bin offset: 0, -1, +1 (512 grid, +-1/2 bin) / +3, -3 (1024 grid, +-1/4) / +4, -4, +5, -5 (2048 grid, +-1/8, +-3/8) |
| nW | number of windows of one reading |
| K | beat slots of a token window: 24 (10-s window), 48 (20-s window) |

Mode (a), a measurement of 10 / 20 / 30 s (deployment): windows do not overlap, nW = duration / 10 for maps and 10-s tokens, 20-s tokens: 1 window at 20 s, 2 at 30 s.
Mode (b), the whole 5-minute radar step (training, `duration_s=None`): n = 60000; reading 0 uses a 2-s step (146 windows of 10 s, 141 windows of 20 s),
every other reading a 10-s step (30 windows of 10 s, 29 windows of 20 s).

Every map step returns `{"maps": {go: {name: array}}, "start_s": {go: (nW,)}}`; the shapes below are those of ONE reading (`maps[go][name]`).
The shapes in the "20-s measurement" column are measured; "5-min step" shapes replace nW = 2 by 146 (reading 0) or 30 (other readings).

## 1. Overview of the 23 steps

| # | name | in | out (20-s measurement, per reading) | dtype |
|---|---|---|---|---|
| 00 | load (not numbered in the research list) | session folder | adc (4000, 24576), invalid (4000,) | int16, bool |
| 01 | range-grids | adc | grid512 (4000, 12, 42), grid1024 (4000, 12, 42), grid2048 (4000, 12, 84) | complex64 |
| 02 | loop-grids | adc | grid_loops (4000, 4, 12, 42) | complex64 |
| 03 | fine-grids-quarter | grids of 01 | grid1024 (4000, 12, 42) | complex64 |
| 04 | fine-grids-eighth | grids of 01 | grid2048 (4000, 12, 84) | complex64 |
| 05 | selection-maps | grid512, invalid | m40 (2, 12, 18, 40), chest (2,), sbp_c40 (2, 12, 18, 40); readings 0, -1, +1 | float32, int64 |
| 06 | bsm-stream | grid512, invalid, m40 | bsm (2, 3, 18, 40) | float32 |
| 07 | spa-stream | - | skipped (no deployed network reads it) | - |
| 08 | coherence-streams | all_maps of 05 | xr (2, 3, 18, 40) | float32 |
| 09 | coherence-streams-b | all_maps of 05 | xra (2, 3, 18, 40) | float32 |
| 10 | beat-raw-windows | grid512, invalid | ph, env (nW, 3, 18, T/2), bpl (nW, 3, 18, 4); not run by default (step 11 repeats it) | float32 |
| 11 | beat-tokens | grid512, invalid | tok10: W (2, 24, 48, 2, 64); tok20: W (1, 48, 48, 2, 64) | float16 |
| 12 | beat-times | - | skipped (the beat times are `tk`, `rr`, `T` of step 11) | - |
| 13 | channel-grouped-streams | all_maps of 05 | xr_rx, xra_rx (2, 12, 18, 40) | float32 |
| 14 | high-frequency-stream | all_maps of 05 | hf (2, 12, 18, 40) | float32 |
| 15 | fine-readings-dbp | grid1024, grid2048, invalid | m40, hf (2, 12, 18, 40), chest (2,), bsm, xr, xra (2, 3, 18, 40); readings +3, -3, +4, -4, +5, -5 | float32 |
| 16 | fine-readings-sbp | all_maps of 15 | sbp_c40 (nW, 12, 18, 40) for +3, -3 at 10 s; empty at 20 / 30 s and in training | float32 |
| 17 | fine-readings-grouped | all_maps of 15 | xr_rx, xra_rx (2, 12, 18, 40) | float32 |
| 18 | beat-tokens-fine | grid1024, grid2048, invalid | tok10 (2, 24, 48, 2, 64); tok20 (1, 48, 48, 2, 64) | float16 |
| 19 | token-copy | - | skipped (a file link in the research code) | - |
| 20 | channel-beat-tokens | tokens of 11 | block10 W (2, 24, 33, 2, 64); block20 W (1, 48, 33, 2, 64) | float32 |
| 21 | loop-beat-tokens | grid_loops, invalid, tok10[0] | loop10_W (2, 24, 4, 33, 2, 64) (training augmentation only) | float16 |
| 22 | fine-beat-tokens-cb | tokens of 18 | block10 W (2, 24, 33, 2, 64); block20 W (1, 48, 33, 2, 64) | float32 |
| 23 | chest-slots | tokens of 11 and 18 | cand10 (2, 3); slots10 W (8, 24, 33, 2, 64); cand20 (1, 3); slots20 W (4, 48, 33, 2, 64) | int64 / float32 |

## 2. The steps in detail

### Stage A: range FFT grids (steps 00 - 04)

**00 load.** Reads `adc_data.bin` (int16, 49152 bytes per frame), `frame_clock.csv` (`missing_bytes > 0` marks a lost frame) and `steps.csv` (frame range of the
5-minute radar step). Measurement: `(4000, 24576) int16` plus `invalid (4000,) bool`. Training: a read-only memory map `(60000, 24576)`.
Function: `preprocessing.load_measurement` / `load_radar_step`.

**01 range-grids.** Per frame: view the int16 stream as complex samples `I + jQ` (order I0 Q0 I1 Q1 ..., kept as in the trained system, see `KNOWN_ISSUES.md`), reshape to
`(n, loop 4, tx 3, rx 4, sample 256)`, remove the DC (mean over the 256 samples) per chirp, zero-padded FFT of 512 / 1024 / 2048 points, keep the first bins, average
the 4 loops, divide by 128. Odd bins of the finer FFTs give the quarter / eighth-bin positions.
- `grid512  (n, 12, 42) complex64`: bin m of the 512 FFT = 256-grid position m / 2.
- `grid1024 (n, 12, 42) complex64`: bin 2q + 1 of the 1024 FFT = position (2q + 1) / 4.
- `grid2048 (n, 12, 84) complex64`: bin 2e + 1 of the 2048 FFT = position (2e + 1) / 8.
Function: `preprocessing.compute_range_grids` (chunks of 25 frames on a thread pool; the result does not depend on chunk or threads). This is the slowest step.

**02 loop-grids.** Same as step 01 for the 512 grid but the 4 chirp loops are kept: `grid_loops (n, 4, 12, 42) complex64`. Only step 21 uses it.
Function: `loop_features.compute_loop_range_grids`.

**03 / 04 fine grids.** Hand on `grid1024` (quarter-bin readings +3, -3) and `grid2048` (eighth-bin readings +4, -4, +5, -5) of step 01; given only `adc`
they would repeat the pass of step 01.

### Stage B: readings (inside steps 05, 11, 15, 18)

A reading `(n, 12, 18) complex64` is one grid read at bins 3..20 at the sub-bin offset of its id `go`, multiplied by the compensation of the radar IF high-pass
(`10^(-gain_dB / 20)`, gain interpolated at the bin position). Two copies: the raw reading (invalid frames kept; used by the beat tokens, which fill inside their own window)
and the filled reading (invalid frames linearly interpolated over the whole measurement; used by the maps). Functions: `preprocessing.read_reading`, `fill_invalid`, `build_readings`.
Nine readings per measurement, each `(n, 12, 18) complex64` (20 s: `(4000, 12, 18)`).

### Stage C: maps and streams of the readings 0, -1, +1 (steps 05 - 09, 13, 14)

The window maps come from ONE pass (`feature_extraction.WindowMapComputer`, windows of 2000 frames processed in batches of 9, complex128). Per window: s = window mean over time,
zd = z - s (fluctuation), phase modulation pm = Im[zd conj(s)] / |s|. Step 05 returns the whole result of the pass as `all_maps`; steps 08, 09, 13, 14 only pick keys from it.

**05 selection-maps.**
- `m40 (nW, 12, 18, 40) float32`: log10 of 40 log-spaced frequency cells (0.1 - 50 Hz) of the multitaper power of zd (4-s segments, DPSS K = 3, NW = 2), per channel and bin.
- `chest (nW,) int64`: absolute chest bin = argmax over bins 6..16 of the breathing-band (0.1 - 0.6 Hz) power of m40. Chosen per window by the algorithm, not a fixed bin.
- `sbp_c40 (nW, 12, 18, 40) float32`: the same 40 cells for the phase-modulation signal, Hadamard-combined over the 4 RX, one 10-s segment with 5 tapers.
  Only for the readings with an SBP map: 5 readings at 10 s (0, -1, +1, +3, -3), 3 readings at 20 / 30 s and in training (0, -1, +1).
- `start_s (nW,) float64`: window start in seconds.
Function: `feature_extraction.compute_window_maps`.

**06 bsm-stream** `(nW, 3, 18, 40)`: beat-synchronous morphology. Small-angle phase change d_b(t) over the 12 channels, band-passed 0.7 - 20 Hz; beat period T0 from the autocorrelation of
the 0.7 - 3 Hz band over the bins chest + 1 .. chest + 9; every bin folded at T0 into 40 phase cells; 3 channels = (folded waveform / RMS, log10 RMS, periodicity).

**07 spa-stream.** Skipped (read only by a research driver).

**08 coherence-streams** `xr (nW, 3, 18, 40)`: cardiac coherency of every bin with the chest bin: gamma_b = sum_c conj(X_chest) X_b / sqrt(sum |X_chest|^2 sum |X_b|^2) in 40 positive-frequency
cells, stored as (Re, Im, |gamma|^2).

**09 coherence-streams-b** `xra (nW, 3, 18, 40)`: the same with the coherency of the adjacent pair (b, b + 1); the last bin is set to 1.

**13 channel-grouped-streams** `xr_rx, xra_rx (nW, 12, 18, 40)`: xr / xra with the channel sums restricted to the 4 RX groups (channels g, g + 4, g + 8): 4 groups x (Re, Im, |.|^2) = 12 channels.

**14 high-frequency-stream** `hf (nW, 12, 18, 40)`: the multitaper power of zd in 40 log cells over 50 - 100 Hz.

### Stage D: beat tokens (steps 10 - 12)

**10 beat-raw-windows** (not run by default). Per window (filled): Taubin circle centre per (channel, bin) -> unwrapped phase x lambda / (4 pi) = displacement in mm -> mean over the 4 RX of each TX ->
`ph` (0.5 - 45 Hz, decimated to 100 Hz) and `env` (|Hilbert| of the 10 - 50 Hz band, 8 Hz low-pass), both `(nW, 3 TX, 18, T/2)` (T = window frames, so 1000 samples for 10 s); `bpl (nW, 3, 18, 4)` = log10 band powers.

**11 beat-tokens.** Per window: beat chest = argmax of the TX-mean breathing power over bins 4..19 (the search region S, 16 bins); beat times and period T from the "P" segmentation (SCG envelope);
every beat is cut around its time and resampled to 64 samples, in 2 bands (displacement, SCG envelope), over 48 channels (3 TX x 16 bins). Output per reading, stacked over nW windows:

| key | shape | dtype | meaning |
|---|---|---|---|
| W | (nW, K, 48, 2, 64) | float16 | beat waveforms: beat slot, channel, band, sample |
| m | (nW, K) | bool | real beat (False = padding) |
| tk, rr | (nW, K) | float32 | beat time / window length, RR interval |
| T, ci, cf | (nW,) | float64 | beat period (s), chest index in S, fractional chest |
| seg | (nW, 3) | float64 | segmentation summary |
| per | (nW, 3, 16, 2) | float32 | periodicity |
| bpl | (nW, 3, 16, 4) | float32 | band powers over S |
| cbins | (nW, 5) | int64 | candidate bins |
| start | (nW,) | float64 | start in seconds |

20 s measurement: `tok10 W (2, 24, 48, 2, 64)`, `tok20 W (1, 48, 48, 2, 64)`. Training reading 0: `tok10 W (146, 24, 48, 2, 64)`, `tok20 W (141, 48, 48, 2, 64)`.
Function: `feature_extraction.compute_token_windows` (-> `compute_beat_tokens`), windows on a thread pool.

**12 beat-times.** Skipped.

### Stage E: fine readings (steps 15 - 19)

**15 fine-readings-dbp.** The same pass as steps 05, 06, 08, 09, 14 on the six fine readings: `m40, hf (nW, 12, 18, 40)`, `chest (nW,)`, `bsm, xr, xra (nW, 3, 18, 40)`; the pass also returns `xr_rx, xra_rx, sbp_c40`.

**16 fine-readings-sbp** `sbp_c40 (nW, 12, 18, 40)` at +3, -3, only for a 10-s measurement (the 5 SBP map readings); an empty dict at 20 / 30 s and in training.

**17 fine-readings-grouped** `xr_rx, xra_rx (nW, 12, 18, 40)` of the fine readings.

**18 beat-tokens-fine.** Step 11 for the fine readings: `tok10` for the 6 fine readings `(2, 24, 48, 2, 64)`; `tok20` for +3, -3 `(1, 48, 48, 2, 64)` (training: all fine readings).

**19 token-copy.** Skipped (a file link in the research code).

### Stage F: inputs of the beat networks (steps 20 - 23)

**20 channel-beat-tokens.** The 33-channel block of the beat networks: 11 consecutive bins of S x 3 TX, channels TX-major (TX1 bins, TX3 bins, TX2 bins).
Block start = clip(chest index - 1, 0, 16 - 11). Output `block10 / block20`: `W (nW, K, 33, 2, 64) float32` (20 s measurement: `(2, 24, 33, 2, 64)` and `(1, 48, 33, 2, 64)`), `m, tk, rr (nW, K)`, `T (nW,) float64`, `block_start (nW,) int`.
Function: `feature_extraction.beat_block_input`.

**21 loop-beat-tokens** `loop10_W (nW, 24, 4, 33, 2, 64) float16` (20 s: `(2, 24, 4, 33, 2, 64)`). The same beats (times, period, chest block of the loop-mean tokens) cut from the displacement and envelope of ONE chirp loop,
for each of the 4 loops. Training augmentation `laug` of the 10-s SBP beat network only; the deployed prediction does not use it. Function: `loop_features.build_loop_tokens`.

**22 fine-beat-tokens-cb.** Step 20 for the fine-reading tokens of step 18: `block10 W (2, 24, 33, 2, 64)`, `block20 W (1, 48, 33, 2, 64)`.

**23 chest-slots.** Test-time augmentation over chest candidates. Candidates = up to 3 local maxima of the TX-mean breathing power of reading 0 (at least 2 bins apart) with a fractional bin:
`cand10 {index (nW, 3) int64 (-1 = none), frac (nW, 3), w_breathing (nW, 3), w_cardiac (nW, 3)}`. For every reading and every candidate the 33-channel block is anchored at the candidate (shifted by the reading's offset);
slot 0 is the reading's own chest, slots 1..3 the candidates, rows slot-major:
`slots10[go]: W (4 nW, 24, 33, 2, 64) float32, m / tk / rr (4 nW, 24), T (4 nW,)` (20 s: `(8, 24, 33, 2, 64)`); `slots20[go]: W (4 nW20, 48, 33, 2, 64)` (20 s: `(4, 48, 33, 2, 64)`).
Function: `feature_extraction.chest_candidates`, `beat_input_with_candidates`.

## 3. From the features to the tensors of the nine networks

The deployed feature dict (`feature_extraction.extract_features`) holds the results of the steps above: `dbp[go]` (m40, bsm, xr, xra, hf), `grp[go]` (xr_rx, xra_rx), `sbp[go]` (sbp_c40),
`tok10[go]`, `tok20[go]`. The input builders turn them into network inputs. Shapes for a 10-s measurement (nW = 1), measured from `process_sample.py` step 5:

**SBP map networks** (`sbp-map-cnn-distill`, `sbp-prototype-map-distill`, `sbp-prototype-map`): `sbp_map_input`
1. stack `sbp_c40` of the R readings, reading-major: `(R * nW, 12, 18, 40)`; R = 5 at 10 s, 3 at 20 / 30 s;
2. chest per row (`detect_chest`), then K = 9 bins from chest + 1 (`select_crop_bins`, clamped into bins 4..20): `(R nW, 12, 9, 40)`;
3. standardise with the stored mean / SD per (channel, cell);
4. append 2 position channels (distance to the chest): cube `(R nW, 14, 9, 40) float32`, plus selected bins `(R nW, 9)` and chest fraction `(R nW,)`.
Measured: `(5, 14, 9, 40)`.

**DBP map networks**: stack the 9 readings, `(9 nW, 12, 18, 40)` of `m40`, then:
- `dbp-multistream-cnn` (BSXaDHn): crop K = 5 bins, standardise, 2 position channels, extra streams bsm 3 + xr_rx 12 + xra_rx 12 + hf 12 = 39: cube `(9 nW, 53, 5, 40)` (12 + 2 + 39 = 53).
- `dbp-subbin-augmented-cnn` (BSXaHA): crop 5 bins, extra streams bsm 3 + xr 3 + xra 3 + hf 12 = 21: cube `(9 nW, 35, 5, 40)` (12 + 2 + 21 = 35).
- `dbp-learned-bin-selector-cnn` (NXa2n): the whole search region of 17 bins (4..20) is passed, the network selects 5 bins itself: 12 standardised m40 channels + 2 packed channels
  (band features, chest fraction and chest bin; 12 x 3 per-channel features) + 9 extra streams (bsm, xr, xra): cube `(9 nW, 23, 17, 40)`.
At inference every map cube `(N, C, R, 40)` is expanded over the 12 members to `(N, 12, C, R, 40)`; the network returns `(N, 12, 2)` z-scored (SBP, DBP), de-standardised with the stored label mean / SD.
The DBP map networks return a 320-d embedding that feeds the frozen G1 ridge.

**Beat networks** (`sbp-beat-transformer-10s` / `-20s`, `dbp-beat-transformer-wasserstein`): `beat_input_with_candidates` on the tokens of each reading = step 23:
`W (4 nW, K, 33, 2, 64) float32` with the masks `m, tk, rr (4 nW, K)` and `T (4 nW,)`; 9 readings for the DBP network (K = 24), 5 readings for the SBP networks (K = 24 from the 10-s tokens, 48 from the 20-s tokens).
Measured at 10 s: `(4, 24, 33, 2, 64)` per reading. Inside the network: waveforms are standardised per (channel, band, sample), padded beats are zeroed, scalars (RR / T, T) are standardised per real beat,
beat time = beat time / window length; the member axis is added: `w (B, G = 12, slots, 33, 2, 64)`, `slot_mask (B, G, slots)`, `beat_time`, `scalars`; output `(B, G, 2)` z-scored.

**Training batches.** A batch is `(B, G)` window indices (B windows for each of the G = 12 members, never shared): e.g. SBP map network `x (B, G, 14, 9, 40)`, `target (B, G, 2)`, `lds (B, G, 2)`;
beat network `waveforms (B, G, K, 33, 2, 64)`, `mask (B, G, K)`. `train.py` prints the first batch shapes (see `COMMANDS.txt` for the commands).

## 4. Check
`verification/verify_preprocessing_steps.py` compares the 23 steps with the deployed functions and the stored model inputs.
