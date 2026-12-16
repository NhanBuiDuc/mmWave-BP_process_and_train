# Bước 18 — beat-tokens-fine (`step_18_beat_tokens_fine`)
> Mức chắc chắn tổng thể: C (kỹ thuật là bước 11, mà bước 11 ở mức B/C; việc chạy trên reading lẻ bin để lấy nhiều phiên bản token của cùng nhịp là thiết kế của repo)

Bước này áp bước 11 (`step_11_beat_tokens`) lên 6 reading mịn. Lý thuyết cắt nhịp, hình dạng token, chest beat, "P" segmentation nằm ở [step_11_beat_tokens.md](step_11_beat_tokens.md); sub-bin ở [step_15_fine_readings_dbp.md](step_15_fine_readings_dbp.md). File này tóm tắt và giải thích đúng reading nào có token loại nào, ở độ dài phép đo nào.

## 1. Tóm tắt (vào → ra)

- **Vào**: `grid1024 (n, 12, 42) complex64`, `grid2048 (n, 12, 84) complex64`, `invalid (n,) bool`, `duration_s` (10/20/30 hoặc `None` = train), `threads`.
- **Ra**: `{"tok10": {go: dict}, "tok20": {go: dict}}`; mỗi `dict` là token đã chồng theo `nW` cửa sổ (như bước 11): `W (nW, K, 48, 2, 64) float16`, `m (nW, K) bool`, `tk, rr (nW, K) float32`, `T, ci, cf (nW,)`, `seg (nW, 3)`, `per (nW, 3, 16, 2)`, `bpl (nW, 3, 16, 4)`, `cbins (nW, 5)`, `start (nW,)`. K = 24 (cửa sổ 10 s) hoặc 48 (20 s) (`BEAT_SLOTS = {10: 24, 20: 48, 30: 72}`).

| chế độ | `tok10` | `tok20` |
|---|---|---|
| đo 10 s | 6 reading mịn, `W (1, 24, 48, 2, 64)` | không có khoá `tok20` |
| đo 20 s | 6 reading mịn, `W (2, 24, 48, 2, 64)` | chỉ `+3, -3`, `W (1, 48, 48, 2, 64)` |
| đo 30 s | 6 reading mịn, `W (3, ...)` | chỉ `+3, -3`, 2 cửa sổ |
| train (`duration_s=None`) | cả 6, `W (30, 24, 48, 2, 64)` | cả 6, `W (29, 48, 48, 2, 64)` |

(Số cửa sổ ở 30 s tính từ `window_starts`; tôi đã chạy `_token_readings` và `window_starts` và thấy: 20 s -> 2 cửa sổ 10 s, 1 cửa sổ 20 s; 30 s (6000 frame) -> 2 cửa sổ 20 s. Số 30 và 29 là shape thật từ file train bên dưới.)

**Trong npz train** `data/features/20261105_Bao_lan1.npz` (kiểm tra thật): với mỗi `go` trong `3, -3, 4, -4, 5, -5` có 12 khoá `tok10/<go>/*` và 12 khoá `tok20/<go>/*`: `tok10/3/W (30, 24, 48, 2, 64) float16`, `tok20/3/W (29, 48, 48, 2, 64) float16`, `tok10/3/m (30, 24) bool`; reading 0 để so sánh: `tok10/0/W (146, 24, ...)`, `tok20/0/W (141, 48, ...)`. Lúc triển khai: `features["tok10"][go]`, `features["tok20"][go]`.

## 2. Bài toán cần giải

Mạng beat (Transformer) ăn các nhịp tim đã cắt, quy chuẩn 64 mẫu, từ 11 bin x 3 TX quanh bin ngực. Giống bản đồ phổ, kết quả phụ thuộc vị trí đọc lưới range: mỗi reading cho một bộ token hơi khác nhau của CÙNG cửa sổ thời gian. Dùng nhiều reading làm test-time augmentation: `beat_dbp` là trung bình có trọng số theo ứng viên chest của median trên 9 reading; `beat_sbp` là trung bình trên 5 reading (docstring `core/ensemble.py`). Nếu thiếu token của reading mịn, hai thành viên beat của ensemble không có đủ reading.

Đo thật độ khác nhau của token (tôi tính trên file `20261105_Bao_lan1`, 30 cửa sổ 10 s, so với reading 0 cùng thời điểm bắt đầu):

| reading | offset | số nhịp thật trung bình (reading 0: 12.07) | mean abs(T - T0) (s) | `ci` trùng reading 0 | `cf - cf0` trung bình (bin) |
|---|---|---|---|---|---|
| +3 | +1/4 | 12.30 | 0.1085 | 97 % | -0.223 |
| -3 | -1/4 | 11.43 | 0.0961 | 63 % | +0.195 |
| +4 | +1/8 | 11.73 | 0.0933 | 100 % | -0.079 |
| -4 | -1/8 | 11.07 | 0.0876 | 83 % | +0.086 |
| +5 | +3/8 | 11.90 | 0.0917 | 90 % | -0.336 |
| -5 | -3/8 | 12.23 | 0.0835 | 37 % | +0.338 |

Hai điều đọc được: (1) chu kỳ T và số nhịp tìm được thay đổi nhẹ theo reading (đó là lý do median/trung bình trên reading có tác dụng); (2) bin ngực phân số `cf` dịch ngược dấu với offset và gần bằng độ lớn của offset (+3: -0.22; -5: +0.34), đúng như kỳ vọng vì cột `b` của reading `go` đọc vị trí `b + offset`. Điều này khớp với `candidate_chest_index` của bước 23, trừ `READING_OFFSET_BINS[reading]` khỏi vị trí ứng viên.

## 3. Repo làm gì

### 3.1 Bước 18 gọi `_token_pass`

```python
# core/preprocessing_steps.py L485-492
def step_18_beat_tokens_fine(grid1024, grid2048, invalid, duration_s=None, threads=4):
    """Step 18 beat-tokens-fine: beat tokens (step 11) of the fine readings.

    INPUTS   grid1024, grid2048, invalid, duration_s, threads.
    OUTPUTS  tok10[go] for the 6 fine readings and tok20[go] (measurement >= 20 s: readings 3, -3; training: all fine readings): stacked token
             dicts as in step 11.
    Calls    feature_extraction.compute_token_windows.   Research caches: scratch/n7/tokq_part, toke_part."""
    return _token_pass((None, grid1024, grid2048), invalid, duration_s, FINE_READINGS, threads)
```

Chỉ có một dòng tính toán: `_token_pass` trên `(None, grid1024, grid2048)` với `FINE_READINGS`. Danh sách reading và vị trí cửa sổ đến từ hai hàm trợ giúp:

```python
# core/preprocessing_steps.py L132-143
def _token_readings(duration_s, window_s):
    """Readings that get beat tokens of `window_s` seconds: training all 9; measurement `deployed_needs` (20-s tokens only at 5 readings, from 20 s)."""
    if duration_s is None:
        return fe.READING_IDS
    return fe.deployed_needs(duration_s).get("tok10" if window_s == 10 else "tok20", ())


def _token_starts(n_frames, duration_s, window_s, go):
    """Start frames of the token windows: training = `training_window_starts`; measurement = non-overlapping 10-s steps."""
    if duration_s is None:
        return fe.training_window_starts(n_frames, go, window_s)
    return fe.window_starts(n_frames, window_s * fe.FRAME_RATE_HZ, fe.WINDOW_FRAMES)
```

```python
# core/preprocessing_steps.py L173-183
def _token_pass(grids, invalid, duration_s, readings, threads):
    """Beat tokens of `readings` for 10-s and (when the mode has them) 20-s windows: {"tok10": {go: stacked dict}, "tok20": {...}}."""
    n = _n_frames(invalid, duration_s)
    raw = _raw_readings(grids, readings, n)
    out = {}
    for window_s, key in ((10, "tok10"), (20, "tok20")):
        starts = {go: _token_starts(n, duration_s, window_s, go) for go in _token_readings(duration_s, window_s) if go in readings}
        starts = {go: s for go, s in starts.items() if len(s)}
        if starts:
            out[key] = fe.compute_token_windows(raw, invalid[:n], starts, window_s, threads)
    return out
```

Đọc code:
- `_raw_readings` đọc reading từ lưới nhưng KHÔNG nội suy frame mất (bước 15 dùng bản "filled"); frame mất được nội suy bên trong từng cửa sổ (`compute_beat_tokens(raw_readings[go][a:a+frames], invalid[a:a+frames], window_s)`).
- Với mỗi độ dài cửa sổ 10 s và 20 s, danh sách reading lấy từ `_token_readings` rồi giao với `readings` (sáu reading mịn). Nếu không có reading nào (cửa sổ rỗng) thì khoá không được tạo (`if starts:`).
- `_token_starts`: đo = cửa sổ không chồng lấn 10 s cho token 10 s (`step = fe.WINDOW_FRAMES`); với token 20 s, cửa sổ dài 4000 frame bước 10 s (nên 20 s đo cho 1 cửa sổ, 30 s đo cho 2); train = `training_window_starts`, reading khác 0 bước 10 s.

### 3.2 Reading nào có tok10 và tok20

`_token_readings`: ở chế độ train trả cả 9 reading cho cả hai độ dài; ở chế độ đo lấy từ `deployed_needs`:

```python
# core/feature_extraction.py L490-497
def deployed_needs(duration_s):
    """Readings needed per feature for a measurement of `duration_s` (10, 20 or 30 s) in the deployed v8.2:
    dbp = maps / streams of the DBP members (all 9 readings), grp = per-RX grouped streams (9), sbp = SBP map (5 readings at 10 s,
    3 at 20 / 30 s), tok10 = 10-s beat tokens (9), tok20 = 20-s beat tokens at 5 readings (only for duration >= 20 s)."""
    needs = dict(dbp=READING_IDS, grp=READING_IDS, sbp=READINGS_5 if duration_s == 10 else READINGS_3, tok10=READING_IDS)
    if duration_s >= 20:
        needs["tok20"] = READINGS_5
    return needs
```

- `tok10 = READING_IDS` (9) ở mọi độ dài, nên 6 reading mịn đều có `tok10` khi đo.
- `tok20 = READINGS_5 = (0, -1, 1, 3, -3)` và chỉ khi `duration_s >= 20`. Giao với reading mịn: `(3, -3)`. Ở 10 s không có `tok20` (cũng không thể có: một cửa sổ 20 s cần 4000 frame mà phép đo chỉ có 2000).

Tôi đã in kết quả giao cho mọi chế độ: `10 -> tok10 [3,-3,4,-4,5,-5], tok20 []; 20 và 30 -> tok10 như trên, tok20 [3,-3]; None -> cả hai đủ 6`.

### 3.3 Chế độ train

```python
# core/preprocessing.py L301-307
    for window_s in progress((10, 20), desc="token windows (s)", unit="length", leave=False):
        token_starts = {go: fe.training_window_starts(n_frames, go, window_s) for go in readings}
        tokens = fe.compute_token_windows(raw, invalid, token_starts, window_s, threads)
        for go in readings:
            for name, value in tokens[go].items():
                out[f"tok{window_s}/{go}/{name}"] = value
        log(f"  {window_s}-s tokens done ({time.time() - t0:.0f} s)")
```

`build_training_features` gọi `compute_token_windows` cho mọi `go` trong `readings` (mặc định `READING_IDS`) với cả 10 s và 20 s, nên file train chứa 6 + 6 bộ token mịn. Tuy nhiên:

- Mạng beat được train trên reading 0 (`build_beat_windows(store, labels, sessions, recipe.window_seconds)`, mặc định `readings=(0,)`, `core/training.py` L644); `TRAIN_INPUT` có `extra_train_readings=()` cho mọi mạng beat. Token của reading mịn trong file train được dùng ở phía đánh giá.
- `store_features` (`core/dataset.py` L211) đọc `tok10` cho 9 reading và `tok20` chỉ cho `READINGS_5`, giống `deployed_needs`.

```python
# core/dataset.py L211-216
    for window_s, key, readings in ((10, "tok10", fe.READING_IDS), (20, "tok20", fe.READINGS_5)):
        out[key] = {}
        for go in readings:
            r = rows(f"tok{window_s}/{go}/start")
            out[key][go] = {k: store.get(session, f"tok{window_s}/{go}/{k}")[r]
                            for k in ("W", "m", "tk", "rr", "T", "ci", "cf", "seg", "per", "bpl", "cbins", "start")}
```

Vì vậy `tok20` của `+4, -4, +5, -5` có trong file train nhưng không có đoạn nào trong `core/` đọc chúng (tôi grep `tok20`: chỉ `dataset.py` L211, `ensemble.py` L209, L297 và `evaluation.py` L100, đều theo `READINGS_5` hoặc reading 0). Đây là dữ liệu dư ở phía train (suy luận từ grep `*.py` trên cả repo, trừ `_old_flat_source` và `verification/fixtures`; không loại trừ cách đọc động bằng chuỗi khoá).

## 4. Thuật toán gốc và tác dụng

- **Không có thuật toán mới so với bước 11**: tạo token nhịp (displacement, SCG envelope) trên 48 kênh (3 TX x 16 bin) cho mỗi cửa sổ.
- **Tham số**: K = 24 / 48 slot; 64 mẫu mỗi nhịp; 2 băng; reading mịn offset 1/8, 1/4, 3/8 bin.
- **Tác dụng**: cho mạng beat nhiều phiên bản token của cùng cửa sổ (test-time augmentation). Ở 20/30 s dùng ít reading mịn hơn (chỉ ±3) so với 10 s (cả sáu) vì token 20 s được giới hạn ở `READINGS_5` (SBP beat dùng `READINGS_5` ở mọi độ dài; DBP beat dùng token 10 s của cả 9 reading) (hành vi trong code; lý do thiết kế không được ghi, xem mục 7).
- Vì token dựng từ reading chưa nội suy, mỗi cửa sổ nội suy frame mất riêng (xem `docs/KNOWN_ISSUES.md` mục feature_extraction 7).

## 5. Nguồn: đọc chỗ nào, bài nói gì

Nguồn cho kỹ thuật cắt nhịp / token ở [step_11_beat_tokens.md](step_11_beat_tokens.md). Với bước này (augmentation bằng nhiều phiên bản cùng một tín hiệu):

**Shanmugam et al., Better Aggregation in Test-Time Augmentation (`2021_better_aggregation_tta_shanmugam`)**. Đọc: trang 1.

> "Typically, data augmentation is performed when a model is being trained. However, it can also be used at test-time to obtain greater robustness" [src:2021_better_aggregation_tta_shanmugam p.1]

Giải thích: bài phân biệt augmentation lúc train và lúc test. Với mạng beat, các token của reading mịn đóng vai trò augmentation lúc test (mạng train trên reading 0, đã nêu ở 3.3), gộp bằng median (DBP) hoặc trung bình (SBP).

**Zhu et al., PolyPulse (`2025_polypulse_multisite_ptt_zhu`)**. Đọc: trang 8.

> "This design is motivated by the observation that the neighboring range and angle bins also contain valuable information as the pulse propagates across adjacent tissue regions." [src:2025_polypulse_multisite_ptt_zhu p.8]

Giải thích: phần tín hiệu hữu ích không nằm gọn trong một bin range; các bin lân cận cũng chứa thông tin. Repo xử lý bằng khối 11 bin quanh ngực và nhiều vị trí đọc lẻ bin; PolyPulse xử lý bằng vùng bin liên tục đưa vào mạng.

Không tìm thấy đoạn trong các bài có toàn văn nói trực tiếp về token nhịp trên reading lẻ bin.

## 6. Khác biệt giữa bài báo và repo

- PolyPulse và Pi-ViMo không đọc lưới range ở vị trí lẻ bin; reading lẻ bin là thiết kế của repo.
- Shanmugam học trọng số gộp; repo dùng median/trung bình cố định (và trọng số theo chest candidate cho beat, bước 23).

## 7. Chưa xác minh / lưu ý

- Vì sao `tok20` chỉ cho 5 reading (kể cả khi file train có 9) và vì sao beat SBP 20 s chỉ dùng `READINGS_5`: không có trong docstring; chỉ biết hành vi từ `deployed_needs` và `dataset.store_features`.
- Bảng mục 2 là thống kê trên một phiên ghi, so với reading 0 tại 30 cửa sổ trùng thời điểm bắt đầu; không dùng để kết luận chất lượng.
- Với phép đo 30 s, tok20 của reading mịn có 2 cửa sổ (bước 10 s); tôi suy từ `window_starts(6000, 4000, 2000)` (đã chạy: ra 2), không chạy cả pipeline trên một phiên đo 30 s thật.
