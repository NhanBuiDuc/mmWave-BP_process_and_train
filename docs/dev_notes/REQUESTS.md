
## From ENS (ensemble / predict / evaluate)
- train.py (agent TRN): `evaluate.lopo_evaluation` expects `train.ALL_PEOPLE` (list of the 15 person ids), `train.train_fold(held_out_person, data_root, n_seeds, device) -> fold`
  and `train.predict_held_out(fold, held_out_person, data_root, durations, device) -> list of dict(target, duration_s, subject, start_s, y, q, cen, members)`.
  Read-out fitting: call `ensemble.fit_g1_ridge(embeddings, subjects, labels, beat_oof, centre)` and `ensemble.choose_a3_weights(member_predictions, labels, centres, persons)`
  (arrays aligned with `np.unique(subjects)`; docstrings give the formulas). Rename in evaluate.py if your names differ.
- models/ (maps): `from_checkpoint` stats lack the `hp` / `stats` entries that `feature_extraction.MapInputConstants.from_checkpoint_loc` needs, so the map input
  constants are stored in weights/stats.json ("map_input"; written by verification/extract_stats.py) and loaded with `ensemble.map_constants_from_json`.

## From TRN (training)
- `train.train_fold(held_out_person, data_root, n_seeds, device, features=None)` exists (trains the 9 networks without the person, returns {name: Fit}); `train.ALL_PEOPLE` exists.
  `train.predict_held_out` is NOT implemented: it needs the fold's read-outs (G1 ridge / A3 weights fitted on NESTED out-of-fold predictions, i.e. leave-two-out models) and the
  product assembly of `ensemble.py`; ENS owns that logic. A `Fit` holds `.checkpoint` (same dict as weights/*.pt) and `.embeddings`, so an `Ensemble` can be built from it.
- `train.py --readouts` calls `ensemble.fit_g1_ridge(embeddings, subjects, labels, beat_oof, centre)`; it needs `--lopo-dir/RBNdm_dbp_oof.csv` (columns subject, p) from the LOPO run.
- To BEAT (models/beat_blocks.py): the new `BeatAxialTransformer` forward is NOT bit-identical to legacy `zoo_wbn.build` (CPU eval, same weights, random input: max diff 6.7e-7 mmHg-z). One
  source: the distance-embedding angles (`2*pi*distance_m*fr`: legacy multiplies a float32 tensor `2*pi*dist`, new multiplies a float64 python float, then casts). Other op-order differences are possible.
  Consequence: with identical data, seed, init and loop (verified: init exact, data statistics exact, 12-step CPU predictions agree to 7.6e-6) a retraining agrees with the stored weights only
  statistically (rounding differences are amplified over 1000 steps), not bit for bit.
BEAT-FIX-DONE 2026-12-08 13:37
