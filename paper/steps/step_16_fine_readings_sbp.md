# Bước 16 — fine-readings-sbp (`step_16_fine_readings_sbp`)
> Mức chắc chắn tổng thể: C (thiết kế của repo: bản đồ SBP trên reading mịn chỉ dùng như test-time augmentation ở phép đo 10 s; không có bài nào trong bộ nguồn nói về việc này. Khái niệm TTA là B.)

Bước này không tính gì mới: nó chọn khoá `sbp_c40` ra khỏi kết quả của lượt tính ở bước 15. Điều đáng giải thích là KHI NÀO khoá đó tồn tại và vì sao ở 20/30 s và lúc train thì rỗng. Lý thuyết về `sbp_c40` (phần điều chế pha, Hadamard, multitaper) ở [step_05_selection_maps.md](step_05_selection_maps.md); reading mịn và sub-bin ở [step_15_fine_readings_dbp.md](step_15_fine_readings_dbp.md).

## 1. Tóm tắt (vào → ra)

- **Vào**: `all_maps` của bước 15 (khuyên dùng) hoặc `grid1024 (n,12,42)` + `grid2048 (n,12,84)` + `invalid (n,)` (khi đó phải tính lại lượt bản đồ mịn); `duration_s`.
- **Ra**: `{"maps": {go: {...}}, "start_s": {go: (nW,)}}` với `go` trong `(3, -3, 4, -4, 5, -5)`.
  - Phép đo 10 s: `maps[3]["sbp_c40"]` và `maps[-3]["sbp_c40"]`, mỗi cái `(1, 12, 18, 40) float32`; `maps[4]`, `maps[-4]`, `maps[5]`, `maps[-5]` là dict RỖNG `{}`.
  - Phép đo 20 s / 30 s, và chế độ train (`duration_s=None`): cả 6 dict đều rỗng `{}`.
- **Lưu trong npz train**: không có. Kiểm tra file thật `data/features/20261105_Bao_lan1.npz`: không tồn tại khoá `maps/<go>/sbp_c40` với `go` thuộc `3, -3, 4, -4, 5, -5`; `sbp_c40` chỉ có ở `maps/0/`, `maps/-1/`, `maps/1/` (ví dụ `maps/0/sbp_c40 (146, 12, 18, 40) float32`). Lúc triển khai, kết quả đi vào `features["sbp"][go]`.

(Chi tiết cấu trúc: `_pick_maps` trả dict rỗng cho từng `go` chứ không bỏ hẳn `go`; tôi đã gọi thử hàm với `all_maps` giả để thấy `{3: ['sbp_c40'], -3: ['sbp_c40'], 4: [], -4: [], 5: [], -5: []}`. Ở 20/30 s thực tế, `compute_window_maps` không sinh khoá nên cả sáu dict rỗng.)

## 2. Bài toán cần giải

Mạng SBP dạng bản đồ (`sbp-map-cnn-distill`, `sbp-prototype-map-distill`, `sbp-prototype-map`) ăn `sbp_c40`, bản đồ tần số của phần điều chế pha, cho từng reading. Ở phép đo 10 s chỉ có MỘT cửa sổ nên chỉ có một "lần nhìn" mỗi reading; dùng thêm reading ±1/4 bin là cách có thêm hai lần nhìn khác nhau của cùng cửa sổ (test-time augmentation). Ở 20/30 s đã có 2-3 cửa sổ 10 s nên đủ để trung bình (suy luận; repo không ghi lý do).

Nếu bỏ bước này, `features["sbp"]` ở 10 s chỉ có 3 reading (0, -1, +1) thay vì 5 (`READINGS_5`), và đầu ra mạng SBP map sẽ khác hơi so với bản đã triển khai (`docs/KNOWN_ISSUES.md`, mục evaluate 2: "`predict.py` uses 5 readings (0, +-1/2, +-1/4 bin) in the 10-s branch").

## 3. Repo làm gì

### 3.1 Bước 16 chỉ lọc khoá

```python
# core/preprocessing_steps.py L459-471
def step_16_fine_readings_sbp(grid1024=None, grid2048=None, invalid=None, all_maps=None, duration_s=None, device="cpu"):
    """Step 16 fine-readings-sbp: SBP map sbp_c40 at the fine readings that the mode uses.

    Maths: as sbp_c40 of step 05 at the fine readings.  Which readings: measurement of 10 s = +3, -3 (the deployed 5 SBP readings are 0, -1, 1, 3, -3);
    measurement of 20 / 30 s and the training layout (`build_training_features`: SBP maps at 0, -1, 1 only) = none, then the outputs are empty dicts.
    INPUTS   invalid, all_maps from step 15 (preferred) OR grid1024 + grid2048 (then the fine map pass is repeated).
    OUTPUTS  maps[go]["sbp_c40"] (nW, 12, 18, 40) float32; start_s[go]
    Calls    feature_extraction.compute_window_maps (only when all_maps is None).
    Research caches: scratch/n7/cache_qs, cache_qs8, runs_5min/newn7/cache_qt (the 20-s raw windows and cache_raw30q belong to the 20/30-s fine variants
    that v8.2 does not use)."""
    if all_maps is None:
        all_maps = _map_pass((None, grid1024, grid2048), invalid, duration_s, FINE_READINGS, device)
    return _pick_maps(all_maps, invalid, duration_s, FINE_READINGS, ("sbp_c40",))
```

Nếu có `all_maps` (đã tính ở bước 15) thì lọc ngay; nếu không, gọi lại `_map_pass` trên sáu reading mịn (tốn công). `_pick_maps` (L165-170) lấy khoá nào có trong `all_maps[go]`; khoá không có thì bị bỏ, nên `maps[go]` thành dict rỗng.

### 3.2 Vì sao khoá không có: `_sbp_readings` và `sbp_mask`

Lượt bản đồ của bước 15 gọi `_map_pass`, trong đó danh sách reading cần SBP map được cắt từ `_sbp_readings`:

```python
# core/preprocessing_steps.py L127-129
def _sbp_readings(duration_s):
    """Readings that get an SBP map: training (0, -1, 1) as `build_training_features`; measurement `deployed_needs` (5 readings at 10 s, else 3)."""
    return fe.READINGS_3 if duration_s is None else fe.deployed_needs(duration_s)["sbp"]
```

Với phép đo, `deployed_needs` quyết định (đây là chỗ duy nhất tách 10 s khỏi 20/30 s):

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

- `duration_s == 10`: `sbp = READINGS_5 = (0, -1, 1, 3, -3)` (định nghĩa ở `core/recipes.py` L56). Giao với `FINE_READINGS` cho `(3, -3)`.
- `duration_s` 20 hoặc 30: `sbp = READINGS_3 = (0, -1, 1)` (L57). Giao với reading mịn là rỗng.
- Train (`duration_s=None`): `_sbp_readings` trả `READINGS_3`, giao cũng rỗng.

Tôi đã chạy `_sbp_readings` và `_token_readings` cho các chế độ và in ra: `10 -> sbp [3, -3]; 20 -> []; 30 -> []; None -> []` (đã giao với `FINE_READINGS`).

Danh sách này đi vào `compute_window_maps` dưới dạng `sbp_readings`, rồi thành mặt nạ `sbp_set`:

```python
# core/feature_extraction.py L438-448
    pairs = [(go, a) for go in sorted(starts) for a in starts[go]]
    sbp_set = set(sbp_readings)
    results = {}
    with stage("window maps", f"{len(pairs)} windows of {WINDOW_S} s, {len(starts)} readings, device {device}",
               reading=next(iter(filled_readings.values()))) as st:
        for i in progress(range(0, len(pairs), batch_size), desc="window maps", unit="batch", leave=False):
            chunk = pairs[i:i + batch_size]
            z = np.stack([filled_readings[go][a:a + WINDOW_FRAMES].astype(np.complex128) for go, a in chunk])
            out = computer.compute(z, np.array([go in sbp_set for go, _ in chunk]))
            for k, (go, a) in enumerate(chunk):
                results[(go, a)] = {key: v[k] for key, v in out.items() if key != "sbp_c40" or go in sbp_set}
```

Mỗi cửa sổ được gán cờ `go in sbp_set`; nếu `go` không thuộc, khoá `sbp_c40` bị loại khỏi kết quả của cửa sổ đó (điều kiện `key != "sbp_c40" or go in sbp_set` ở L448). Bên trong `WindowMapComputer.compute`, phần SBP chỉ chạy cho các cửa sổ được mặt nạ chọn:

```python
# core/feature_extraction.py L411-421
        # SBP map: Hadamard over the 4 RX of each TX, ONE 10-s segment, 5 DPSS tapers
        if sbp_mask is not None and np.any(sbp_mask):
            chosen = torch.as_tensor(np.nonzero(sbp_mask)[0], device=self.device)
            p = pm[chosen]                                                                      # (b, 2000, 12, nb)
            nb = p.shape[-1]
            p = torch.einsum("kr,xntrb->xntkb", self.hadamard, p.reshape(len(chosen), p.shape[1], 3, 4, nb)).reshape(p.shape)
            sbp_power = (self._segment_spectra(p, WINDOW_FRAMES, WINDOW_FRAMES, self.sbp_tapers).abs() ** 2).mean(1)   # (b, 2000, 12, nb)
            sbp = np.full((B, N_CHANNELS, nb, N_CELLS), np.nan, np.float32)
            sbp[np.nonzero(sbp_mask)[0]] = torch.log10(torch.einsum("cf,nfib->nibc", self.cells_sbp, sbp_power) + 1e-12) \
                .to(torch.float32).cpu().numpy()
            out["sbp_c40"] = sbp
```

Đọc code: tín hiệu `pm` (điều chế pha) được trộn qua ma trận Hadamard 4x4 trên 4 RX của mỗi TX, rồi một đoạn 10 s duy nhất (`WINDOW_FRAMES`) với 5 taper DPSS (`SBP_TAPERS = dpss(2000, 3.0, 5)`), 40 ô tần số (`CELLS_SBP`, độ phân giải 0.1 Hz). Không có mặt nạ thì khoá không được tạo.

### 3.3 Lúc train

`build_training_features` có tham số mặc định `sbp_readings=(0, -1, 1)`:

```python
# core/preprocessing.py L271-272
def build_training_features(session_dir, readings=READING_IDS, sbp_readings=(0, -1, 1), device="cpu", threads=4, log=print,
                            max_seconds=None, chunk=25, radar_index=0):
```

và lúc dựng:

```python
# core/preprocessing.py L293-294
    starts = {go: fe.training_window_starts(n_frames, go) for go in readings}
    maps = fe.compute_window_maps(filled, starts, [go for go in sbp_readings if go in readings], device)
```

nên file đặc trưng train không bao giờ có `sbp_c40` của reading mịn. Phía dùng cũng đã tính đến việc này:

```python
# core/dataset.py L205-210
    for go in fe.READING_IDS:
        r = rows(f"start_s/{go}")
        out["dbp"][go] = {k: store.get(session, f"maps/{go}/{k}")[r] for k in ("m40", "bsm", "xr", "xra", "hf")}
        out["grp"][go] = {k: store.get(session, f"maps/{go}/{k}")[r] for k in ("xr_rx", "xra_rx")}
        if f"maps/{go}/sbp_c40" in store.file(session).files:                   # the feature files hold sbp_c40 for readings 0, -1, +1 only
            out["sbp"][go] = store.get(session, f"maps/{go}/sbp_c40")[r]
```

(chú thích trong code: "the feature files hold sbp_c40 for readings 0, -1, +1 only"). Ngoài ra, trong `TRAIN_INPUT` cả ba mạng SBP map đều có `extra_train_readings=()` (`core/recipes.py` L101-103): mạng SBP map chỉ học trên reading 0, khác với `dbp-subbin-augmented-cnn` được thêm 8 reading (L108). Hệ quả: `sbp_c40` của ±3 là đầu vào chỉ có ở lúc suy luận 10 s, không bao giờ xuất hiện lúc train hay đánh giá leave-one-person-out (`LOPO_SBP_READINGS = (0, -1, 1)`, `core/recipes.py` L273).

Cuối cùng `ensemble.py` (docstring đầu) ghi rõ: A3 = tổng có trọng số của trung bình trên R reading, với "readings 0, +-1/2, +-1/4 bin = G5 at 10 s; 0, +-1/2 bin = G3 at 20 / 30 s".

### 3.4 Điều không bị cấm: ±3 vẫn được dùng ở 20/30 s qua beat token

Dù SBP map ở 20/30 s chỉ 3 reading, `DURATIONS[20/30]["readings"]["sbp_beat"] = READINGS_5` (`core/recipes.py` L83, L88): mạng beat SBP vẫn dùng ±3 (token 20 s). Đó là bước 18, không phải bước 16 ([step_18_beat_tokens_fine.md](step_18_beat_tokens_fine.md)).

## 4. Thuật toán gốc và tác dụng

- **Test-time augmentation (TTA)**: gộp dự đoán trên nhiều phiên bản biến đổi của cùng đầu vào. Ở đây "biến đổi" = dịch vị trí đọc lưới range ±1/4 bin (và ±1/2 bin ở reading ±1), không phải biến đổi ảnh. Tham số: 5 reading ở 10 s, 3 reading ở 20/30 s; đầu ra được lấy trung bình (`mean(0)` trên trục reading trong `member_values`/A3).
- **Tác dụng**: với phép đo ngắn nhất (10 s, một cửa sổ) thêm hai căn chỉnh lưới khác để giảm phương sai do vị trí ngực so với lưới range (suy luận).
- **Ràng buộc của cách này**: vì mạng SBP map không được train với reading ±3, TTA ở đây đưa vào mạng một biến thể đầu vào chưa gặp khi train (tuy vậy ±1/4 bin gần reading 0 hơn so với ±1/2 bin mà mạng đã thấy khi train: trên `m40`, bảng ở step 15 cho độ chênh trung bình 0.13 so với 0.22; chưa đo trên `sbp_c40`). Đây là hành vi của hệ thống triển khai, không phải điều tôi suy ra là tối ưu.

## 5. Nguồn: đọc chỗ nào, bài nói gì

**Shanmugam et al., Better Aggregation in Test-Time Augmentation (`2021_better_aggregation_tta_shanmugam`)**. Đọc: trang 1 (phần mở đầu).

> "Test-Time Augmentation (TTA) entails pooling predictions from several transformed versions of a given test input" [src:2021_better_aggregation_tta_shanmugam p.1]

> "TTA is popular because it is easy to use." [src:2021_better_aggregation_tta_shanmugam p.1]

Giải thích: TTA không cần train lại mô hình, chỉ gộp dự đoán trên nhiều biến thể của đầu vào. Điều này đúng với việc dùng `sbp_c40` của ±3 chỉ ở suy luận: mô hình không đổi, chỉ thêm đầu vào. Khác biệt: bài học trọng số gộp theo từng augmentation; repo lấy trung bình đều trên reading (và A3 chỉ có trọng số theo mạng, không theo reading).

**Không tìm thấy** đoạn trong các bài có toàn văn nói trực tiếp về việc chỉ dùng bản đồ SBP của reading lẻ bin ở phép đo ngắn; không có đoạn nào để trích cho phần này.

## 6. Khác biệt giữa bài báo và repo

- Bài TTA nói chung đề cập augmentation ảnh; repo dùng dịch vị trí lấy mẫu của lưới range.
- Số reading phụ thuộc độ dài phép đo (5 vs 3): đây là quy ước của repo, không có trong bài báo.

## 7. Chưa xác minh / lưu ý

- Lý do thiết kế vì sao `±3` không có trong SBP map ở 20/30 s, và vì sao không đưa `sbp_c40` của reading mịn vào file train, KHÔNG được ghi trong code hay docs mà tôi đọc (`recipes.py`, `preprocessing_steps.py`, `KNOWN_ISSUES.md`); chỉ nói được hành vi và các nơi nó được thực thi. Có thể do chi phí lưu trữ/tính hoặc do cách chọn khi nghiên cứu (suy luận).
- Docstring của `step_16` ghi "the outputs are empty dicts"; thực tế mỗi reading là dict rỗng (xem mục 1), `maps` vẫn có sáu khoá.
- Hiệu quả của việc dùng 5 thay vì 3 reading ở 10 s chưa được tôi kiểm tra bằng số liệu; `KNOWN_ISSUES.md` chỉ nói đánh giá trên file train (3 reading) khác `predict.py` (5 reading) "slightly ... by design".
