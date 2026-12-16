# Bước 23 — chest_slots (test-time augmentation trên ứng viên bin ngực)
> Mức chắc chắn tổng thể: B (cùng bài toán với "test-time augmentation có trọng số" của Shanmugam et al. 2021: chạy mô hình trên nhiều phiên bản biến đổi của cùng một đầu vào rồi gộp. Khác ở ba điểm lớn: phép biến đổi là dịch điểm neo khối bin chứ không phải biến đổi ảnh; bài toán là hồi quy chứ không phải phân loại; trọng số KHÔNG được học mà tính từ công suất thở của tín hiệu. Phần chọn ứng viên (cực đại cục bộ của công suất thở theo bin) tương ứng ý tưởng với chọn range bin trong Pi-ViMo ở mức B-/C.)

## 1. Tóm tắt (vào → ra)
- **Vào**: `tokens` của bước 11 (reading 0, -1, +1) và `tokens_fine` của bước 18 (các reading mịn; tuỳ chọn). Phải có reading 0: ứng viên lấy từ `bpl (nW, 3, 16, 4)` của reading 0 (công suất 4 băng tần theo TX và bin của vùng S = bin 4..19).
- **Ra**:
  - `cand10`, `cand20` = `{"index": (nW, 3) int64 (-1 = không có), "frac": (nW, 3) float (NaN nếu không có), "w_breathing": (nW, 3), "w_cardiac": (nW, 3)}`.
  - `slots10[go]`, `slots20[go]` = `{"W": (4 nW, K, 33, 2, 64) float32, "m", "tk", "rr": (4 nW, K), "T": (4 nW,)}`; hàng xếp **slot-major**: chỉ số hàng = slot * nW + cửa sổ; slot 0 = khối tại ngực riêng của reading, slot 1..3 = ba ứng viên.
- **Shape thật** (chạy `fe.beat_input_with_candidates` trên `data/features/20261105_Bao_lan1.npz`, bố cục huấn luyện): reading 0 (token 10 s, 146 cửa sổ) `W (584, 24, 33, 2, 64) float32`; token 20 s của reading 0 (141 cửa sổ) `W (564, 48, 33, 2, 64)`; reading +3 (30 cửa sổ, bước 10 s) `(120, 24, 33, 2, 64)`. Với đo 10 s trong triển khai (nW = 1): `(4, 24, 33, 2, 64)` mỗi reading; đo 20 s: `(8, 24, ...)` và `(4, 48, ...)` (theo tài liệu 23 bước).
- **Lưu ở đâu**: không lưu trong `data/features/<recording>.npz`. Ứng viên và các slot được tính lúc suy luận từ `tok10`/`tok20` (đường dự đoán gọi `fe.chest_candidates` rồi tự dựng khối trong `core/models/beat_blocks.py`; tôi đã kiểm tra rằng khối dựng ở đó và khối của `fe.beat_input_with_candidates` giống hệt từng phần tử, trên reading +3 của một file).

## 2. Bài toán cần giải
Bước 20 neo khối 33 kênh tại bin có công suất thở lớn nhất của cửa sổ. Cách chọn bằng một `argmax` có thể sai: công suất thở mạnh nhất có thể ở bin không phải ngực (ví dụ một vật rung chuyển động, hoặc một phần cơ thể khác), hoặc ngực trải qua hai bin liền kề. Pi-ViMo nêu đúng vấn đề này: một bin chọn theo một tiêu chí có thể không ứng với vị trí cố định trên ngực qua thời gian, và một vị trí cố định trên ngực có thể rơi vào bin khác nhau ở các thời điểm khác nhau.

Ngực cũng không nhỏ so với bin: bài Pi-ViMo tính ở cự ly gần, ngực trải khoảng 3 bin khoảng cách (với độ phân giải 4,35 cm của họ). Trong repo, bin rộng 4,683 cm; trung vị bin ngực đo được trên 33 file là 12,69 (59 cm). Nên một lỗi chọn lệch một bin là chuyện bình thường.

Thay vì tin vào một lựa chọn, bước 23 làm **test-time augmentation (TTA)**: lấy tối đa 3 vị trí ứng viên, chạy mạng cho từng vị trí, rồi lấy trung bình có trọng số. Nếu bỏ bước này, kết quả của nhánh beat Transformer chỉ phụ thuộc vào một lần chọn `argmax` duy nhất (slot 0), nhạy với lỗi chọn bin.

Ví dụ thật, cửa sổ đầu tiên của `Bao_lan1` (reading 0): log10 công suất thở (TX-trung bình, tuyến tính) theo bin của S: `[5.96 5.86 5.77 6.02 6.26 7.44 7.11 6.82 6.03 5.68 5.12 4.96 4.93 4.88 4.92 4.94]`. Cực đại là S-index 5 (bin tuyệt đối 9); cực đại cục bộ thứ hai theo thứ hạng là S-index 0 (5,96) và thứ ba S-index 15 (4,94). Ứng viên: `index = [5, 0, 15]`, `frac = [9,279, 4,0, 19,0]`, `w_breathing = [0,9653, 0,0317, 0,0030]`.

## 3. Repo làm gì
Ba việc: (1) chọn ứng viên và trọng số, (2) neo lại khối cho từng reading, (3) mạng chạy trên các slot và kết quả được gộp.

**(1) Chọn ứng viên.** Hằng số: `MAX_CANDIDATES = 3`, `MIN_CANDIDATE_SEPARATION = 2` (bin).

```python
# core/feature_extraction.py L162-162
MAX_CANDIDATES, MIN_CANDIDATE_SEPARATION = 3, 2
```

Hàm làm việc cho một cửa sổ (`r` = log10 công suất thở TX-trung bình theo 16 bin, `rc` = tương tự cho băng tim, `first` = argmax của `r`):

```python
# core/feature_extraction.py L874-887
    n = len(r)
    local_max = [i for i in range(n) if (i == 0 or r[i] >= r[i - 1]) and (i == n - 1 or r[i] >= r[i + 1])]
    local_max = sorted(local_max, key=lambda i: -r[i])
    chosen = [first]
    for i in local_max:
        if len(chosen) >= MAX_CANDIDATES:
            break
        if all(abs(i - s) >= MIN_CANDIDATE_SEPARATION for s in chosen):
            chosen.append(i)
    lw = np.array([r[i] for i in chosen])
    lc = np.array([r[i] + rc[i] for i in chosen])
    wbr = 10.0 ** (lw - lw.max())
    wbc = 10.0 ** (lc - lc.max())
    return chosen, wbr / wbr.sum(), wbc / wbc.sum()
```

- `local_max`: các bin mà `r` lớn hơn hoặc bằng cả hai láng giềng; bin ở mép (S-index 0 hoặc 15) chỉ so với một láng giềng nên cũng được tính là cực đại cục bộ.
- Sắp theo `r` giảm dần; ứng viên đầu tiên luôn là `first` (cực đại toàn cục, chính là bin ngực của bước 11), sau đó thêm lần lượt các cực đại cục bộ cách mọi ứng viên đã chọn ít nhất 2 bin, dừng khi đủ 3. Vậy **"3 ứng viên" gồm cả bin ngực chuẩn** (ứng viên 0), không phải 3 cái thêm vào.
- Trọng số `wbr`: `10 ** (lw - lw.max())` rồi chia tổng, tức `wbr_j = 10^{r_j} / sum_i 10^{r_i}` = tỷ lệ công suất thở tuyến tính của ứng viên j trong tổng công suất thở của các ứng viên đã chọn. `wbc` làm tương tự với `r + rc` (tích công suất thở và công suất tim); docstring ghi "indication only" (chỉ để tham khảo).

Gói lại cho tất cả cửa sổ và thêm bin phân số (parabol qua ba điểm, kẹp +-0,5; ở mép là 0):

```python
# core/feature_extraction.py L898-913
    r = np.log10(np.mean(10.0 ** bpl[..., BREATHING_BAND].astype(np.float64), 1))       # (n, 16)
    rc = np.log10(np.mean(10.0 ** bpl[..., CARDIAC_BAND].astype(np.float64), 1))
    n = len(bpl)
    index = np.full((n, MAX_CANDIDATES), -1, int)
    offset = np.zeros((n, MAX_CANDIDATES))
    w_breathing = np.zeros((n, MAX_CANDIDATES))
    w_cardiac = np.zeros((n, MAX_CANDIDATES))
    for k in progress(range(n), desc="chest candidates", unit="window", leave=False):
        first = int(np.argmax(r[k]))
        chosen, wbr, wbc = _candidates_of_window(r[k], rc[k], first)
        m = len(chosen)
        index[k, :m] = chosen
        offset[k, :m] = [_parabola_offset_clipped(r[k], j) if 0 < j < r.shape[1] - 1 else 0.0 for j in chosen]
        w_breathing[k, :m], w_cardiac[k, :m] = wbr, wbc
    frac = np.where(index >= 0, SEARCH_FIRST_BIN + np.clip(index, 0, None) + offset, np.nan)
    return index, frac, w_breathing, w_cardiac
```

Kết quả: `index (n, 3)` (-1 nếu thiếu), `frac = 4 + index + offset` (bin tuyệt đối phân số; NaN nếu thiếu), `w_breathing`, `w_cardiac` (0 nếu thiếu; mỗi hàng của `w_breathing` cộng lại bằng 1). Mọi ứng viên đều là bin của **reading 0**.

**(2) Neo lại khối.** Reading `go` đọc phổ lệch `READING_OFFSET_BINS[go]` bin (ví dụ +0,25 cho +3, -0,5 cho -1; `core/recipes.py` L55) nên bin phân số của ứng viên được dịch đi trước khi làm chỉ số:

```python
# core/feature_extraction.py L922-924
    has = candidate_index >= 0
    shifted = np.round(candidate_frac - READING_OFFSET_BINS[reading]) - SEARCH_FIRST_BIN
    return np.where(has, np.clip(shifted, 0, N_SEARCH_BINS - 1), np.asarray(own_chest_index)[:, None]).astype(int)
```

`shifted = round(frac - offset) - 4` (4 = bin tuyệt đối đầu tiên của S), kẹp 0..15; nếu ứng viên thiếu thì lấy `ci` riêng của reading (trọng số của nó là 0 nên không ảnh hưởng). Ví dụ cửa sổ đầu của Bao: `frac = 9,279`; reading +3 (offset +0,25): 9,279 - 0,25 = 9,029, làm tròn 9, S-index 5; reading -1 (offset -0,5): 9,779 làm tròn 10, S-index 6.

Ghép các slot (slot-major):

```python
# core/feature_extraction.py L934-939
    first, _ = beat_block_input(tokens)
    parts = [first]
    anchors = candidate_chest_index(candidate_index, candidate_frac, tokens["ci"], reading)
    for j in range(candidate_index.shape[1]):
        parts.append(beat_block_input(tokens, anchors[:, j])[0])
    return {k: np.concatenate([p[k] for p in parts]) for k in first}
```

`first` là khối tại ngực riêng (bước 20, slot 0); mỗi ứng viên j dựng khối bằng chính `beat_block_input` (bước 20) nhưng với `chest_index` bị ghi đè, rồi `np.concatenate` trên trục cửa sổ nên kích thước đầu tiên là `(1 + 3) * nW`. Mạng chạy trên toàn bộ và đầu ra được reshape `(4, nW, ...)`.

Hàm bước chỉ gói lại việc này cho từng reading (tìm hàng của cùng thời điểm khi reading có ít cửa sổ hơn reading 0 trong bố cục huấn luyện):

```python
# core/preprocessing_steps.py L551-562
    for key in tokens:
        merged = dict(tokens[key])
        if tokens_fine is not None and key in tokens_fine:
            merged.update(tokens_fine[key])
        index, frac, w_breathing, w_cardiac = fe.chest_candidates(merged[0]["bpl"])
        suffix = key[3:]
        out[f"cand{suffix}"] = {"index": index, "frac": frac, "w_breathing": w_breathing, "w_cardiac": w_cardiac}
        # A reading whose windows are a subset of those of reading 0 (training layout: 10-s step vs 2-s step) uses the candidate rows of the same start time.
        starts0 = list(merged[0]["start"])
        rows = {go: [starts0.index(a) for a in merged[go]["start"]] for go in merged}
        out[f"slots{suffix}"] = {go: fe.beat_input_with_candidates(merged[go], index[rows[go]], frac[rows[go]], go) for go in merged}
    return out
```

**(3) Mạng gộp kết quả thế nào** — đây là điều code thật sự làm. Lưu ý: đường suy luận KHÔNG gọi `beat_input_with_candidates`; `core/ensemble.py` gọi `fe.chest_candidates` rồi `sbp_beat_member_value` / `dbp_beat_member_value`, các hàm này gọi `chest_candidate_predictions` trong `core/models/beat_blocks.py`, nơi lặp lại cùng công thức bằng `chest_anchored_block`:

```python
# core/models/beat_blocks.py L383-395
    n_windows, n_cand = candidate_bin.shape
    out = np.zeros((len(readings), n_cand + 1, n_windows, net.n_members))
    for i, go in enumerate(readings):
        tokens = tokens_by_reading[go]
        blocks = [chest_anchored_block(tokens)[0]]
        for j in range(n_cand):
            has = candidate_bin[:, j] >= 0
            moved = np.clip(np.round(candidate_fraction[:, j] - READING_OFFSET_BINS[go]) - FIRST_SEARCH_BIN, 0, N_BINS_SEARCH - 1)
            chest = np.where(has, moved, np.asarray(tokens["ci"])).astype(int)
            blocks.append(chest_anchored_block(tokens, chest)[0])
        pred = predict_members(net, stats, BeatBlock.concatenate(blocks), device)                 # ((J+1) * nW, G)
        out[i] = np.asarray(pred, np.float64).reshape(n_cand + 1, n_windows, -1)
    return out
```

Đầu ra `P (R readings, J + 1 slot, nW, G = 12 member)`, slot 0 là khối chuẩn. Rồi hai hàm đọc ra:

```python
# core/models/beat_blocks.py L398-411
def sbp_candidate_readout(slots: np.ndarray, candidate_weight: np.ndarray) -> np.ndarray:
    """SBP read-out: per reading, breathing-power-weighted sum over the candidates.
    slots (R, J+1, nW, G); candidate_weight (nW, J), rows sum to 1.  -> (R, nW, G).  (The mean over readings, windows and members is
    taken by the caller / product.)"""
    assert np.allclose(candidate_weight.sum(1), 1.0)
    return (slots[:, 1:] * candidate_weight.T[None, :, :, None]).sum(1)


def dbp_candidate_readout(slots: np.ndarray, candidate_weight: np.ndarray) -> np.ndarray:
    """DBP read-out: per candidate the MEDIAN over the readings, then the breathing-power-weighted sum over the candidates.
    slots (R, J+1, nW, G); candidate_weight (nW, J)  -> (nW, G)."""
    assert np.allclose(candidate_weight.sum(1), 1.0)
    median = np.median(slots[:, 1:], 0)                                                            # (J, nW, G)
    return (median * candidate_weight.T[:, :, None]).sum(0)
```

- **SBP beat**: với mỗi reading, `sum_j w_j * P[reading, j]` với j = 1..3 (`slots[:, 1:]`), trọng số `w` = `w_breathing` của cửa sổ. Sau đó (trong `member_values`, `core/ensemble.py` L318) lấy **trung bình thường** trên 5 reading `(0, -1, +1, +3, -3)`, các cửa sổ và 12 member.
- **DBP beat**: với mỗi ứng viên j lấy **trung vị** trên 9 reading, rồi `sum_j w_j * median_R`, rồi trung bình trên cửa sổ và member.
- **Slot 0 không được dùng** trong cả hai đọc ra (chỉ lấy `slots[:, 1:]`), dù mạng vẫn chạy trên nó (suy luận từ code: `predict_members` nhận cả `(J + 1) * nW` khối). Ứng viên 0 trùng với bin `argmax` của reading 0 nên với reading 0 nó thay vai trò slot 0.
- Trọng số là `w_breathing` (`ensemble.py` L210 và L298: `index, fraction, weight, _ = fe.chest_candidates(...)`, phần tử thứ tư `w_cardiac` bị bỏ). **Không phải trung bình đều, không phải `w_cardiac`, và không được học**: trọng số tính từ công suất thở của chính cửa sổ đó, không dùng nhãn.

Công thức tổng (docstring `ensemble.py` L12, L15):

```python
# core/ensemble.py L12-15
    beat_sbp  = mean_{R5, nW, G} sum_j wbr_j * P(reading, chest candidate j)    chest-candidate TTA of the SBP beat Transformer
                (10 s: SbpBeatTransformer10s on the 10-s windows;  20 / 30 s: SbpBeatTransformer20s on every 20-s window)
    G1        = mean_{nW, G} median_R( ridge_g(concat of the embeddings of the 3 DBP map networks) )     R = all 9 readings
    beat_dbp  = mean_{nW, G} sum_j wbr_j * median_R P(reading, candidate j)       DbpBeatTransformerWasserstein, 9 readings
```

Gọi `P(R, n, j, g)` là dự đoán mmHg của member g cho reading R, cửa sổ n, ứng viên j:

    SBP_beat = mean_{R in {0,-1,1,3,-3}, n, g}  sum_{j=1..3}  w_{n,j} * P(R, n, j, g)
    DBP_beat = mean_{n, g}  sum_{j=1..3}  w_{n,j} * median_{R in 9 readings} P(R, n, j, g)
    w_{n,j}  = 10^{r_{n,j}} / sum_{i chosen} 10^{r_{n,i}},  r = log10 công suất thở TX-trung bình (0,1-0,6 Hz)

Sau đó SBP_beat đi vào tích cuối cùng với trọng số cố định 0,15 và DBP_beat với 0,5625 (`ensemble.py` L7-8, hằng số theo nhánh trong `recipes.DURATIONS`; nằm ngoài bước 23).

**Số đo thật của hành vi này** (33 file, 4278 cửa sổ 10 s, reading 0; tôi tính bằng `chest_candidates` và `candidate_chest_index`):
- Số ứng viên: 3 ở 3763 cửa sổ (88,0%), 2 ở 515 (12,0%), không có cửa sổ nào chỉ có 1.
- Ứng viên 0 luôn bằng `ci` của bước 11 (4278/4278).
- Trọng số trung bình theo thứ hạng: `(0,847, 0,125, 0,027)`. `w_0` > 0,9 ở 59,6% cửa sổ, < 0,6 ở 12,6%, nhỏ nhất 0,335.
- 61,5% trong 8041 ứng viên "thêm" nằm ở mép của S (S-index 0 hoặc 15), nơi cực đại cục bộ có thể chỉ là hiệu ứng mép; trọng số trung bình của chúng chỉ 0,042 so với 0,145 cho ứng viên không ở mép.
- Sau khi dịch theo offset và kẹp, khối của các ứng viên thường trùng nhau (`block_start` bị kẹp [0, 5]): số `block_start` khác nhau trong một cửa sổ là 1 ở 705 cửa sổ (16,5%), 2 ở 2581 (60,3%), 3 ở 992 (23,2%); phần trọng số rơi vào khối giống hệt khối của ứng viên 0 trung bình 96,1%. Vậy TTA này thực tế chỉ làm lệch kết quả ở mức nhỏ (khoảng 4% trọng số trung bình) so với chạy một khối duy nhất.

## 4. Thuật toán gốc và tác dụng
**Test-time augmentation (TTA)**: tại thời điểm kiểm tra, tạo nhiều phiên bản đã biến đổi của cùng một đầu vào, chạy mô hình trên từng phiên bản rồi gộp dự đoán để có kết quả ổn định hơn trước một biến đổi bất lợi. Phép biến đổi ở đây là **dịch điểm neo của khối bin** (một dạng "crop" dọc trục khoảng cách), và còn một họ biến đổi thứ hai là **dịch phân số bin** (các reading 0, +-1/2, +-1/4, ... ; điều này là suy luận của tôi: reading cũng đóng vai trò augmentation trong nghĩa của bài báo, dù repo không gọi như vậy).
- Tham số: tối đa 3 ứng viên, tách nhau >= 2 bin, trọng số theo công suất thở; 5 reading (SBP) / 9 reading (DBP); 12 member.
- Tác dụng so với cách đơn giản hơn: (i) bớt nhạy với một lần chọn `argmax` sai; (ii) trọng số phụ thuộc cửa sổ nên một ứng viên rất yếu (công suất thở thấp hơn nhiều) gần như không ảnh hưởng, còn khi hai bin có công suất gần nhau thì trọng số gần đều. Chi phí: số lần chạy mạng nhân 4 (bài Shanmugam cũng nêu chi phí tăng tuyến tính theo kích thước chính sách).

## 5. Nguồn: đọc chỗ nào, bài nói gì
### (a) Shanmugam et al. 2021, Better Aggregation in Test-Time Augmentation — 2021_better_aggregation_tta_shanmugam
Đọc: Abstract và mục 1 (trang 1) để hiểu TTA; mục 3 "Why weight augmentations differently?" (trang 2-5) vì sao trung bình đều có thể kém tối ưu; mục 4 "Method" (trang 5) cách học trọng số; mục 5 (trang 6-8) kết quả và trọng số học được; mục 5.4 (trang 8) chi phí.

**TTA là gì và bài làm gì (trang 1).**

> "Traditionally, predictions are combined using a simple average." [src:2021_better_aggregation_tta_shanmugam p.1]

> "TTA depends on two choices: which augmentations to include, and how to aggregate the resulting predictions." [src:2021_better_aggregation_tta_shanmugam p.1]

> "For example, one could average the predictions from various cropped versions of a test image, so that the final prediction is robust to any single unfavorable crop." [src:2021_better_aggregation_tta_shanmugam p.1]

Giải thích: bài tách TTA thành hai lựa chọn: tập phép biến đổi và cách gộp; và bài tập trung vào cách gộp. Ví dụ "cắt (crop) ảnh nhiều kiểu rồi lấy trung bình" là đúng tinh thần của bước 23: "cắt" khối bin ở nhiều vị trí dọc trục khoảng cách rồi gộp dự đoán để không phụ thuộc một lần cắt (một lần chọn bin ngực).

**Vì sao trọng số không đều (trang 2-3).**

> "While this is a reasonable approach, there are cases in which non-uniform weights are preferable." [src:2021_better_aggregation_tta_shanmugam p.2]

> "Averaging implicitly assumes that the augmentation set has no influence on which predictions are corrected and which are corrupted." [src:2021_better_aggregation_tta_shanmugam p.3]

Giải thích: bài chỉ ra trung bình đều ngầm giả định mọi phép biến đổi đều "vô hại"; thực tế một số phép biến đổi (ví dụ crop gây thiên lệch nhãn) làm hỏng dự đoán đúng. Trong repo, ứng viên ở mép S (thường chỉ là cực đại mép, 61,5% ứng viên thêm) là loại "phép biến đổi có khả năng gây hỏng"; trọng số theo công suất thở làm giảm ảnh hưởng của chúng (số đo ở mục 3: trọng số trung bình 0,042). Đó là điểm gặp nhau về tinh thần, không phải cùng phương pháp.

**Cách học trọng số (trang 5-6).**

> "In words, g learns a weight for each augmentation-class pair, and sums the weighted predictions over the augmentations to produce a final prediction." [src:2021_better_aggregation_tta_shanmugam p.5]

> "impose a constraint that its elements must be nonnegative to favor interpretability of the resulting weights." [src:2021_better_aggregation_tta_shanmugam p.5]

> "We apply projected gradient descent by clipping the weights to zero after each update to ensure the learned parameters are non-negative." [src:2021_better_aggregation_tta_shanmugam p.6]

Giải thích: bài định nghĩa hai dạng. ClassTTA: một trọng số cho mỗi cặp (phép biến đổi, lớp), tổng có trọng số các dự đoán. AugTTA: một trọng số cho mỗi phép biến đổi (khi dữ liệu có nhãn ít). Trọng số không âm, học bằng gradient descent có chiếu (cắt về 0 sau mỗi bước) để giảm entropy chéo trên một tập validation có nhãn (mục 4: "A validation set ... We assume this set is representative of the test domain"). Trọng số học xong là hằng số cho mọi đầu vào của mô hình/tập dữ liệu đó. Đối chiếu repo: trọng số của repo KHÔNG học; mỗi cửa sổ có bộ trọng số riêng tính trực tiếp từ công suất thở (không cần nhãn), cộng lại bằng 1.

**Kết quả của trọng số học được (trang 6-8).**

> "Mean: Average logits across augmentations" [src:2021_better_aggregation_tta_shanmugam p.6]

> "Implemented naively, the cost scales linearly with the magnitude of the TTA policy." [src:2021_better_aggregation_tta_shanmugam p.8]

Giải thích: "Mean" là baseline trung bình đều (đây là thứ bài báo nhắm cải thiện; bài còn có baseline "Max" và GPS, không có trung vị). Câu thứ hai: chi phí tăng tuyến tính theo số phép biến đổi. Ở repo, mỗi reading chạy 4 khối (3 ứng viên + slot 0): 5 reading SBP là 20 lần chạy mỗi cửa sổ (x 12 member), 9 reading DBP là 36. Tôi cũng ghi nhận trong code rằng slot 0 được chạy nhưng bỏ ở đọc ra (suy luận), nên khoảng 25% phần chạy mạng không đóng góp kết quả cuối.

### (b) Pi-ViMo — 2023_pi_vimo_zhang (chọn bin)
Đọc: Introduction (trang 2), mục 2.2.1 "Geometric Interpretations" (trang 5) và mục 2.2.3 "MSP selection" (trang 6).

> "Single range bin selection may wrongly select the second or the third range bin with severe distortion in Figure 1a." [src:2023_pi_vimo_zhang p.2]

> "Second, a fixed position on a chest wall may fall into different range bins at different time." [src:2023_pi_vimo_zhang p.2]

> "the human chest-wall spans roughly three range bins and six angle-bins in a range-angle radar map." [src:2023_pi_vimo_zhang p.5]

Giải thích: bài cho thấy chọn một range bin đơn lẻ có thể chọn sai (bin bị méo nặng) và vị trí cố định trên ngực rơi vào các bin khác nhau theo thời gian; ngực ở cự ly gần chiếm khoảng 3 bin. Đây là động cơ của việc không tin vào một `argmax` và thử vài bin lân cận hoặc thay thế.

> "The conventional constant false alarm rate (CFAR) algorithm works on a range map and outputs local maximums with energy higher than an adaptive threshold." [src:2023_pi_vimo_zhang p.6]

Giải thích: Pi-ViMo cũng dùng cực đại cục bộ của bản đồ khoảng cách làm bin ứng viên (sửa CFAR để gom bin lân cận). Repo cũng lấy cực đại cục bộ (của công suất thở, không phải năng lượng phản xạ) làm ứng viên, và dùng một khoảng cách tối thiểu 2 bin thay cho "đồng thời lấy cả láng giềng". Khác biệt lớn: Pi-ViMo hợp nhất các bin bằng kết hợp pha (coherent combining) ở mức tín hiệu; repo gộp ở mức dự đoán của mạng.

### (c) Yu et al. 2026 — 2026_yu_scg_cardiac_beamforming_fmcw (chọn bin theo năng lượng lớn nhất)
Đọc: mục 3 "Methods" (trang 4).

> "the index corresponding to the maximum energy is identified, and the complex value at that index is extracted to form a slow-time complex sequence at the range gate corresponding to the human target." [src:2026_yu_scg_cardiac_beamforming_fmcw p.4]

Giải thích: đây là cách chọn bin điển hình bằng một argmax năng lượng; cũng là ứng viên 0 của repo (argmax công suất thở). Bài không thử nhiều bin; bước 23 thêm các bin khác bên cạnh argmax đó.

### (d) PolyPulse — 2025_polypulse_multisite_ptt_zhu (ý tưởng nhiều vị trí)
Đọc: Hình 2 (trang 7) và đoạn mô tả mạng (trang 8).

> "An adaptive bin ranking algorithm is applied to identify the bins with the strongest cardiac signal features, followed by a DNN model for PTT estimation." [src:2025_polypulse_multisite_ptt_zhu p.7]

> "Instead of relying only on the highest-ranked bins, we input a contiguous spatial region of bins centered around the four physiological sites to the DNN model." [src:2025_polypulse_multisite_ptt_zhu p.8]

Giải thích: PolyPulse xếp hạng các bin theo cường độ đặc trưng tim và đưa vùng quanh bin xếp hạng cao vào mạng thay vì chỉ một bin. "Nhiều vị trí" của PolyPulse là nhiều điểm cơ thể (tim, cổ, cổ tay, đầu) cho đo PTT, không phải nhiều giả thuyết về cùng một điểm; repo chỉ dùng chung ý "xếp hạng bin rồi dùng nhiều bin thay vì một", nên đây là liên hệ lỏng.

Nguồn không có toàn văn: không có nguồn bị khoá nào áp dụng cho bước này.

## 6. Khác biệt giữa bài báo và repo
| | Shanmugam et al. 2021 | Repo (bước 23) |
|---|---|---|
| bài toán | phân loại ảnh (logit, softmax) | hồi quy huyết áp (mmHg) |
| phép biến đổi | lật, crop, scale, chỉnh cường độ... | dịch điểm neo khối bin (ứng viên ngực) và dịch phân số bin (reading) |
| số phép biến đổi | 30 (chính sách chuẩn) hoặc 128 | tối đa 3 ứng viên x 5 hoặc 9 reading |
| cách gộp | baseline: trung bình logit (Mean), max (Max), GPS; đề xuất: tổng có trọng số học được (AugTTA / ClassTTA) | tổng có trọng số `w_breathing` trên ứng viên; trung bình (SBP) hoặc trung vị (DBP) trên reading |
| trọng số | học bằng gradient descent, không âm, trên tập validation có nhãn; cố định cho mọi đầu vào | không học; tính từ công suất thở của từng cửa sổ; cộng lại bằng 1; không dùng nhãn |
| đầu vào gốc (không biến đổi) | nằm trong tập (scale 1) | slot 0 tính nhưng không dùng; ứng viên 0 là bin argmax của reading 0 |

Điều đúng với câu hỏi "repo gộp bằng trung bình hay có trọng số": **có trọng số theo `w_breathing` giữa các ứng viên** (không phải `w_cardiac`, không phải trung bình đều), rồi **trung bình thường** (SBP) hoặc **trung vị** (DBP) giữa các reading, và trung bình thường giữa cửa sổ và 12 member.

## 7. Chưa xác minh / lưu ý
- Tôi không có checkpoint mạng trong môi trường này nên không chạy mạng và không đo xem TTA trọng số có tốt hơn trung bình đều hay chỉ slot 0; các nhận xét về hiệu quả là suy luận từ cấu trúc (mục 3, số đo về `block_start`).
- Hệ số mũ của trọng số là 1 (công suất tuyến tính / tổng); repo không giải thích vì sao không dùng mũ khác (lý do: không rõ).
- Cực đại ở mép S được tính là cực đại cục bộ; nhận xét "chỉ là hiệu ứng mép" là suy luận (không có nhãn vị trí ngực thật để kiểm tra).
- Phép dịch phân số bin có `np.round` kiểu làm tròn về số chẵn (halves-to-even) nên ví dụ như 3,5 và 4,5 đều ra 4; điều này được ghi trong docstring của `chest_candidate_predictions`.
- `w_cardiac` có trong đầu ra bước 23 nhưng không ảnh hưởng dự đoán (docstring: "indication only"; `ensemble.py` bỏ nó).
- Nơi duy nhất mà repo học trọng số gộp là `choose_a3_weights` (`core/ensemble.py` L365): chọn trọng số lưới cho nhóm mạng bản đồ SBP bằng sai số tuyệt đối trên dự đoán ngoài mẫu (leave-one-person-out). Đây là cùng tinh thần với "học trọng số trên dữ liệu có nhãn đã giữ lại" của Shanmugam, nhưng áp cho các mạng (member) chứ không phải cho ứng viên TTA.
