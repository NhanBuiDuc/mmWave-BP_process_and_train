# DESIGN CONTRACT (internal, for the people / agents writing the refactor). Delete or fold into README when finished.

Goal: a self-contained, conventional Python / PyTorch project `mmwave_bp/` that reproduces the deployed v8.2 radar blood-pressure system.
The research code is the REFERENCE only. It lives (read-only, do not modify) at
`/home/buiducnhan/Project/mmWave/delivery/mmwave_bp_delivery/legacy/` (`fivemin/`, `runs_5min/`; paths already rewritten, run with `PYTHONPATH=<that legacy dir>`).
Docs that describe it (already code-checked; re-check against code): `/home/buiducnhan/Project/mmWave/handover/03-TrainingAndRadarSignalProcessing/{README_SIGNAL_TO_MODEL.md,01_Radar_Signal_Processing.md,02_Pipeline_Raw_ADC_to_Model_Input.md}`, `/home/buiducnhan/Project/mmWave/handover/04- Deep Learning Models/_source_md/{01_Model_Architectures.md,02_Training_and_Evaluation.md}`.

## Rules for the new package (`/home/buiducnhan/Project/mmWave/delivery/mmwave_bp/`)
- Nothing in the package imports from legacy / fivemin / runs_5min, uses subprocess for algorithms, symlinks, YAML-driven execution, dynamic imports, registries, or absolute paths. Standard Python, NumPy, SciPy, PyTorch only.
- Comments, docstrings and docs in English. Descriptive names (no research tags like XSxikdO). Short explicit functions and plain classes. Explain the maths and the tensor shapes (comment the shape of every non-trivial tensor).
- Do not change any mathematical operation, feature definition, ADC decoding, architecture, parameter naming that the saved weights need, or formula. This is a refactor. If you find a bug or oddity, KEEP the behaviour and list it in `KNOWN_ISSUES.md` (append, do not overwrite).
- Drop code that no deployed path uses (experimental options, unused branches), but only after checking by code reading that the deployed path never reaches it (state this in your report).
- Verification code lives ONLY in `verification/` (it may import legacy; the package may not). Every verification script prints PASS / FAIL with max abs differences. Do not claim anything verified that you did not run.
- GPU rules: never GPU 0; at most 2 of our jobs per GPU; free memory >= need + 3 GiB; `CUDA_DEVICE_ORDER=PCI_BUS_ID`; use CPU unless a GPU is needed; start background jobs with `bash -c 'nohup ... &'`; never kill processes you did not start; never use pkill -f. The shared disk (NAS) is SLOW at times: be patient, use generous timeouts, run long reads in the background, avoid scanning big folders (no `find`/`grep -r` over the project root; do not read `5min/` except the files you need). Write only inside `mmwave_bp/` (and the scratchpad for temp files). Never delete project files. Do not touch `implementation_recipe/`.
- Radar only: no ECG, demographics, distance metadata. BP labels only as supervised labels.

## Module interfaces (agree on these names; add what you need, but keep these)
Units: sampling 200 frames/s; 12 virtual channels = TX slot x 4 + RX (TX order 1,3,2); range bin = native bin of the 256-point FFT (4.683 cm).

`preprocessing.py` (agent PRE)
- `load_measurement(session_dir, start_s, duration_s) -> (adc, invalid)`: `adc` int16 (n_frames, 24576), `invalid` bool (n_frames,). Same bytes / same invalid-frame rule as legacy `final_v81.read_measurement` (keep the I/Q decoding exactly as legacy; see KNOWN_ISSUES).
- `compute_range_grids(adc) -> (grid512, grid1024, grid2048)` complex64, as legacy `final_v81.grids_exact` / `final_v8.adc_grids`.
- `build_readings(grids, invalid) -> (raw_readings, filled_readings)`: dicts keyed by reading id `go` in (0,-1,1,3,-3,4,-4,5,-5) -> complex64 (n_frames, 12, 18); `raw_readings` = unfilled (used by the beat tokens), `filled_readings` = invalid frames interpolated (used by the maps). As legacy `final_v8.readings` + `signal.fill_invalid`.
- plus whatever small helpers these need (IF high-pass gain table, the 9 offsets, window constants). Constants in one `Constants` block at the top.

`feature_extraction.py` (agent FEAT)
- `extract_features(raw_readings, filled_readings, invalid, duration_s) -> features`: a plain dict with the same content as the legacy `FastFrontEnd82.features(...)` output (per window and per reading: m40, bsm, xr, xra, hf, xr_rx, xra_rx, sbp_c40, 10-s and 20-s beat tokens, chest bins, chest candidates ...). Keep the legacy key names where they are meaningful, document each key (shape, dtype, units).
- Stage functions in logical order (windows -> multitaper spectra / 40 frequency cells -> chest bin -> crop / position channels -> DBP streams -> beat pipeline -> chest candidates), each documented. The 23 research caches map onto these stages; say which stage replaces which research cache.
- `build_model_inputs`-style functions that turn the features into the input cube of each network are part of this file (or `models/` if they are network-specific): `sbp_map_input`, `dbp_multistream_input`, `dbp_selector_input`, `beat_block_input` (names indicative), as legacy `MapModel.inputs`, `_pack`, `beat_block`.

`models/` (agents MAPS and BEAT)
- `models/layers.py` (owned by agent MAPS): grouped layers shared by all networks (member axis G=12: grouped linear, grouped layer norm, grouped conv, SE gate ...).
- 9 networks as `nn.Module` classes with readable names:
  - `SbpMapCnnDistill` (XSxikdO_sbp), `SbpPrototypeMapDistill` (PSxikdO_sbp), `SbpPrototypeMap` (PSxi_sbp),
  - `SbpBeatTransformer10s` (RBSt_Laug_sbp), `SbpBeatTransformer20s` (RBS20t_sbp),
  - `DbpMultiStreamCnn` (BSXaDHn_dbp), `DbpLearnedBinSelectorCnn` (NXa2n_dbp), `DbpSubBinAugmentedCnn` (BSXaHA_dbp), `DbpBeatTransformerWasserstein` (RBNdm_dbp).
  Files may group them: `sbp_cnn.py`, `sbp_prototype.py`, `sbp_transformer.py`, `dbp_cnn.py`, `dbp_transformer.py` (adjust sensibly).
- The saved weights are `weights/<InternalName>.pt` (dict with key `state` = state_dict of the grouped module, plus `build_args`, `build_kw`, `loc`, `cen`, ...). The new classes must LOAD these directly: keep parameter names / shapes, or provide an explicit, documented key mapping inside the model file. Each network class has: `forward(inputs) -> (G, B, n_outputs)` documented shapes; `from_checkpoint(path)` (loads weights AND returns normalisation stats `ym`, `ys`, `cen` stored in the checkpoint, no label files needed).
- Training-loss functions live next to each model (as `loss(...)` function or method) with the exact formula of legacy (Huber on z-scored labels, LDS weights, CCC, `tw`, DLDL, Wasserstein-1, distillation, prototype, mean-teacher, selector losses).

Later (wave 2, not now): `ensemble.py` (A3, G1 ridge, product formulas), `predict.py`, `dataset.py`, `train.py`, `evaluate.py`, `config.py`, `README.md`, `requirements.txt`, `weights/stats.json`.

## Verification fixtures (agent FIX) in `verification/fixtures/`
For session `20261105_Bao_lan1` start 0 s L=20 s (and L=10 s) and `20261105_Phat_lan1` start 0 s L=10 s, produced with the legacy deployed code (`fivemin.final_v82`, CPU): `adc` + `invalid`; the three range grids; raw / filled readings for the 9 readings; the full legacy feature dict (all keys); the input tensors of each of the 9 networks (as built by legacy); each network's raw outputs per (reading, window, seed); the combined member values; the final SBP / DBP. A `README.md` there lists every file, shape and the code that produced it. Fixtures are for tests only.
