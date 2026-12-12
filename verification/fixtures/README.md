# Verification fixtures (tests only)

Produced by the LEGACY deployed v8.2 on CPU (float32 nets, torch threads 4), by `make_fixtures_legacy.py` (copy of the generator; it wraps legacy
methods to record intermediates, nothing in legacy was modified). Environment: `PYTHONPATH=.../mmwave_bp_delivery/legacy`, cwd `legacy/runs_5min`,
`CUDA_VISIBLE_DEVICES=""`. Load with `load.py` (`load_case(name)`, `load_training_stats()`), numpy only.

Cases (folder names): `bao_L20` = session `20261105_Bao_lan1`, start 0 s, L 20 s; `bao_L10` = same, L 10 s; `phat_L10` = `20261105_Phat_lan1`, start 0 s, L 10 s.
n = 4000 frames (L20) or 2000 (L10); nW = number of 10-s windows (2 or 1). Axis conventions: virtual channel = TX slot x 4 + RX (12), 18 = absolute range bins 3-20.
Readings `go` in (0,-1,1,3,-3,4,-4,5,-5). No invalid frames in any of the three measurements (`invalid.sum() == 0`).

## Final results (legacy CPU run, identical to the earlier numbers to 3 decimals)
| case | SBP | DBP | (v8.1 SBP) |
|---|---|---|---|
| bao_L10 | 108.0144 | 74.0821 | 108.128 |
| bao_L20 | 107.8722 | 73.3891 | 107.637 |
| phat_L10 | 126.4104 | 81.8414 | 126.429 |

Member values (`result.json["members"]`): A3, the A3 members, beat member (`RBSt_Laug_sbp` / `RBS20t_sbp`), `RLA18A` (L10) / `R20T18A` (L20) = beat TTA mean,
`G1` = mean over windows of the median over seeds of the ridge, `RBN16gB`.

## Per-case files (`<case>/`)
| file | content |
|---|---|
| `adc.npz` | `adc` int16 (n, 24576) = `final_v81.read_measurement(session, 0.0, L)[0]`; `invalid` bool (n,) |
| `grids.npz` | `grid512` complex64 (n,12,42); `grid1024` (n,12,42) (odd 1024 bins 1..83); `grid2048` (n,12,84) (odd 2048 bins 1..167) = `final_v81.grids_exact(adc, 4)`; asserted equal to the grids inside `FastFrontEnd82.features` |
| `readings.npz` | `raw/<go>` and `filled/<go>`, complex64 (n,12,18), go as above. raw = `final_v8.readings(g512,g1024,g2048,GS9)[go]`, filled = `signal.fill_invalid(raw, invalid)` |
| `features.npz` (+ `features_meta.json`) | the legacy feature dict `P.fe.features(adc, invalid, L, P.need(L))` flattened with `/`-joined keys (below); `features_meta.json` holds the `need` dict and the seconds |
| `model_inputs.npz` | tensors legacy builds for the networks (below) |
| `model_outputs.npz` | raw network outputs, aggregation intermediates, members, final (below) |
| `model_calls.json` | `beat_calls`: for every beat-network call its member, ctx (`plain`/`tta`), index, reading and rows; `input_keys` = shape/dtype of every input |
| `result.json` | sbp, dbp, sbp_v81, members, cen, expected values, timings |

### features.npz keys (flattened; go = reading, e.g. `dbp/-1/m40`)
`start` (nW,) f8 window starts in s; `dbp/<go>/{m40 (nW,12,18,40) f4, hf (nW,12,18,40) f4, bsm (nW,3,18,40) f4, xr (nW,3,18,40) f4, xra (nW,3,18,40) f4}` for the 9 readings;
`grp/<go>/{xr_rx, xra_rx}` (nW,12,18,40) f4 (grouping option `rx`, 9 readings); `sbp/<go>` (nW,12,18,40) f4 (SBP map `sbp_c40`; readings G5 for L10, G3 for L20);
`tok10/<go>/{W (nW,24,48,2,64) f2, m (nW,24) bool, tk, rr (nW,24) f4, T (nW,) f8, seg (nW,3) f8, ci (nW,) i8, cf (nW,) f8, per (nW,3,16,2) f4, bpl (nW,3,16,4) f4, cbins (nW,5) i8, start (nW,) f8}` (9 readings);
`tok20/<go>/...` same fields with 1 window (L20 only; W (1,48,48,2,64)), readings G5; `seconds/*` scalar timings. The key `grids` (rF512, rQ, rE) is omitted here (identical to `grids.npz`).
There are no nested lists left: `seg` = [T, q, ns] stacked as float (nW,3), `cbins` is the padded list of 5 ints.

### model_inputs.npz keys
Map members (called once per measurement, rows = reading-major then window, readings in the order of `selection/<m>/readings` in outputs):
`<member>/X` = selection map fed to `MapModel.inputs` (concatenated feature maps; SBP: sbp_c40 of G3/G5 readings, DBP: m40 of 9 readings); `<member>/X2` extra streams (DBP only;
`Predictor._x2`); `<member>/z` = the network input (after standardisation, clip, position channels) = output of `MapModel.inputs`; `idx` selected bins, `cf` chest fraction.
Members present: L10 -> XSxikdO_sbp, PSxikdO_sbp, BSXaDHn_dbp, NXa2n_dbp (z = packed whole region, `_pack`), BSXaHA_dbp, RBNdm_dbp, RBSt_Laug_sbp; L20 -> XSxikdO_sbp, PSxi_sbp, the 3 DBP maps, RBNdm_dbp, RBS20t_sbp.
(PSxikdO is used for 10 s only, PSxi_sbp for 20 s only; all 9 networks are covered by the three cases together. `head_out` / `embed_out` are also repeated in the inputs file by the recorder; the same values are in the outputs file.)
Beat members: `<member>/<ctx>/<i>/{W,m,tk,rr,T}` = the dict `D` passed to `BeatModel.raw` for the i-th call (W float32 (N,K,33,2,64) = `final_v8.beat_block`).
ctx `plain`: `RBNdm_dbp` 9 calls (readings GS9, N = (K_cand+1) x nW rows: slot 0 = standard block, then 3 chest candidates), `RBSt_Laug_sbp` (L10) / `RBS20t_sbp` (L20): calls for readings G5 (L10) / G3 (L20) with N = nW;
ctx `tta`: `Predictor82.beat_tta` calls, 5 readings G5, N = (3+1) x nW (slot 0 standard, 1-3 candidates). Exact member / reading mapping: `model_calls.json["beat_calls"]`.
`beat_candidates/<i>_<ctx>/{bpl_input, cci, ccf, cwr, cwc}` = input and outputs of every `ccand_n12.beat_candidates` call (0 = DBP beat candidates, 1 = beat_tta).

### model_outputs.npz keys
`<beat member>/<ctx>/<i>/raw_out` (N,12) f4 mmHg (12 seeds); `XSxikdO_sbp/head_out` etc. (rows,12) f4 mmHg and `<dbp map>/embed_out` (18,12,D) f4 (D 384/320/384) = window embeddings;
`tta/A` (5,nW20,12), `tta/P_slots` (5,4,nW,12), `tta/cand/*` = `beat_tta` return; `raw/<name>` = `out["raw"]` (f8): A3 members (readings,nW,12), `G1` (9,nW,12) ridge, `RBN16gB` (nW,12),
`RBNdm_slot0` (9,nW,12), `RBSt_Laug_sbp` / `RBS20t_sbp`, `RLA18A` / `R20T18A` (5,nW,12) and `*_slots`; `members/<name>` scalars; `final/{sbp,dbp,sbp_v81}`; `cen/{sbp,dbp}`;
`selection/*` (chosen bins, block starts, chest per member / reading / window), `candidates/*`, `candidates_sbp_beat/*`, `windows`.

## Top level
`training_stats.npz` / `training_stats.json`: `<member>/cen` (label centre of the training people, f8), `<member>/ym`, `<member>/ys` (label mean / SD, shape (2,)), `<member>/loc/<name>` = all other small numeric constants
of the trainer (`mu`, `sd`, `bmu`, `bsd`, `stats`, `muw_`, `sdw_`, `mu2`, `sd2`, ...), `G1_ridge/*` (mu, sd, w, b, lam, alpha, cen, ...), `predictor/cen_{sbp,dbp}` (112.2667 / 74.2333 = mean of the 15 training people).
Json: module name, col, seeds, people list per member, A3 weights, grouping (`rx`), PRODUCTS, A3_MEMBERS. `summary.json` = all three result.json.
Provenance: `Predictor82(model_dir=.../weights, dev="cpu", choices=configs/choices_v82.json, cpu_threads=4, tok_threads=2)`, `P.fe.features`, `P.predict_features(F, L, diag=True)`.

Notes: `cen` as the Predictor uses it is computed from the label table (`final_v8._labels()`, subjects in `S["people"]`); it equals the checkpoint's `cen` (asserted by the legacy constructor).
The raw ADC was read from the NAS (about 200 s for the first read).
