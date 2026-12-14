# Processing one sample stage by stage (notes of the old `process_sample.py`)

The old stand-alone script `process_sample.py` is not part of the simple tree.  Its stages are the plain function calls that `predict.py`
makes (see `core/prediction.py`); to inspect any intermediate result, call them from a Python session:

| stage | call | result |
|---|---|---|
| 1 load | `preprocessing.load_measurement(session_dir, start_s, duration)` | `adc` (n, 24576) int16, `invalid` (n,) bool |
| 2 range grids | `preprocessing.compute_range_grids(adc)` | `grid512`, `grid1024`, `grid2048` complex64 |
| 3 readings | `preprocessing.build_readings(grids, invalid)` | `raw_readings`, `filled_readings`: {reading id: (n, 12, 18)} |
| 4 features | `feature_extraction.extract_features(raw, filled, invalid, duration)` | maps (40 frequency cells), streams, beat tokens of every window |
| 5 model inputs | `feature_extraction.sbp_map_input`, `dbp_multistream_input`, `dbp_selector_input`, `beat_block_input` | the input of each network |
| 6 networks | `ensemble.run_networks(features, duration, members)` | outputs per network |
| 7 products | `ensemble.combine_products(raw, duration, members)` | SBP / DBP |

The same stages as 23 numbered functions: `core/preprocessing_steps.py` (a library, see `PREPROCESSING_23_STEPS.md` in this folder):

    from core import preprocessing_steps as ps
    results = ps.run_preprocessing(session_dir, start_s=0, duration_s=10)       # dict keyed by the step names
    ps.save_results(results, "out/steps"); ps.load_results("out/steps")

The shortest honest measurement is ONE 10-s window: the windows of the algorithm are 10 s long.  The session folder needs only `adc_data.bin`,
`frame_clock.csv` and (normally) `steps.csv`; no label file is read.  The old script is kept in the old tree (`mmwave_bp/process_sample.py`).
