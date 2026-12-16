# Bước 17 — fine-readings-grouped (`step_17_fine_readings_grouped`)
> Mức chắc chắn tổng thể: C (kỹ thuật cặp chéo phổ / coherency nhiều taper có gốc trong tài liệu, nhưng cách gom kênh theo RX và áp lên reading mịn là thiết kế của repo; phần coherency thuần là B)

Bước này lặp lại bước 13 (`xr_rx`, `xra_rx`) trên 6 reading mịn `+3, -3, +4, -4, +5, -5`. Công thức coherency gốc ở bước 08/09, lý thuyết multitaper ở [step_05_selection_maps.md](step_05_selection_maps.md); sub-bin ở [step_15_fine_readings_dbp.md](step_15_fine_readings_dbp.md). File này tóm tắt và chỉ ra cách gom kênh.

## 1. Tóm tắt (vào → ra)

- **Vào**: `all_maps` của bước 15 (ưu tiên), hoặc `grid1024`, `grid2048`, `invalid` (khi đó lặp lại cả lượt bản đồ mịn).
- **Ra**: `{"maps": {go: {"xr_rx": (nW,12,18,40) float32, "xra_rx": (nW,12,18,40) float32}}, "start_s": {go: (nW,)}}`, `go` trong `(3, -3, 4, -4, 5, -5)`.
- **Trong npz train** (`data/features/20261105_Bao_lan1.npz`, kiểm tra thật): `maps/<go>/xr_rx` và `maps/<go>/xra_rx`, mỗi cái `(30, 12, 18, 40) float32`. Lúc triển khai: `features["grp"][go]` cho cả 9 reading (`deployed_needs`: `grp=READING_IDS`).
- **Ai dùng**: `DBP_STREAMS` (`core/recipes.py` L63) chỉ cho mạng `BSXaDHn_dbp` (`dbp-multistream-cnn`) dùng `xr_rx`, `xra_rx` (12 kênh mỗi dòng); hai mạng DBP kia dùng `xr`, `xra` 3 kênh.

## 2. Bài toán cần giải

Bước 08 tính coherency giữa tín hiệu của từng bin với bin ngực, cộng (tử số, mẫu số) trên cả 12 kênh ảo, nên mỗi bin chỉ còn 3 số trên mỗi ô tần số (Re, Im, |γ|²). Cộng trên 12 kênh trộn cả các anten thu khác nhau và có thể làm triệt tiêu khác pha giữa chúng. Bản "grouped" giữ riêng từng RX: nhóm `g` gồm 3 kênh `g, g+4, g+8` (cùng một RX, ba TX), nên mỗi bin có 4 bộ (Re, Im, |γ|²) = 12 kênh, đúng số kênh của `m40`.

Bước 17 cần tồn tại vì mạng `dbp-multistream-cnn` được train và chạy trên cả 9 reading (G1 là median trên 9 reading); nếu thiếu `xr_rx`/`xra_rx` của reading mịn thì chuỗi đầu vào `(9 nW, 53, 5, 40)` không dựng được (`map_inputs.dbp_extra_streams` đọc `features["grp"][go]` cho từng reading).

## 3. Repo làm gì

### 3.1 Bước 17 chỉ chọn khoá

```python
# core/preprocessing_steps.py L474-482
def step_17_fine_readings_grouped(grid1024=None, grid2048=None, invalid=None, all_maps=None, duration_s=None, device="cpu"):
    """Step 17 fine-readings-grouped: xr_rx and xra_rx (per-RX grouped streams, step 13) at the fine readings.

    INPUTS   invalid, all_maps from step 15 (preferred) OR grid1024 + grid2048.
    OUTPUTS  maps[go]["xr_rx"], maps[go]["xra_rx"] (nW, 12, 18, 40) float32; start_s[go]
    Calls    feature_extraction.compute_window_maps (only when all_maps is None).   Research cache: runs_5min/newn7/cache_qg."""
    if all_maps is None:
        all_maps = _map_pass((None, grid1024, grid2048), invalid, duration_s, FINE_READINGS, device)
    return _pick_maps(all_maps, invalid, duration_s, FINE_READINGS, ("xr_rx", "xra_rx"))
```

Giống bước 16: nếu đã có `all_maps` (bước 15) thì lọc hai khoá; nếu không thì chạy lại `_map_pass` trên `(None, grid1024, grid2048)` với `FINE_READINGS`.

### 3.2 Định nghĩa nhóm RX và phép tính

```python
# core/feature_extraction.py L115-117
# channel grouping of xr / xra deployed in v8.2 (option "rx"): the 3 TX of each RX, group g = channels {g, g + 4, g + 8}
RX_GROUPS = [np.array([r, r + 4, r + 8]) for r in range(4)]
RX_GROUP_MATRIX = np.stack([np.isin(np.arange(N_CHANNELS), g).astype(np.float64) for g in RX_GROUPS])   # (4, 12)
```

`RX_GROUP_MATRIX` là ma trận 4x12 mà hàng `g` đánh dấu kênh `{g, g+4, g+8}`. Kênh ảo xếp theo `TX slot * 4 + RX` nên các kênh cùng RX cách nhau 4.

```python
# core/feature_extraction.py L398-410
        # grouped streams (per-RX groups): channel sums restricted to each group
        auto_cell_ch = torch.einsum("cf,nfib->ncib", self.cells_dbp_positive, auto)             # (B, 40, 12, nb)
        cross_cell_ch = torch.einsum("cf,nfib->ncib", self.cells_dbp_positive.to(cross.dtype), cross)
        cross_adj_cell_ch = torch.einsum("cf,nfib->ncib", self.cells_dbp_positive.to(cross_adjacent.dtype), cross_adjacent)
        m = self.rx_group_matrix
        auto_g = torch.einsum("gc,nlcb->nglb", m, auto_cell_ch)                                 # (B, 4, 40, nb)
        gamma_g = torch.einsum("gc,nlcb->nglb", m.to(cross_cell_ch.dtype), cross_cell_ch) \
            / torch.sqrt(auto_g[rows, :, :, chest_col][..., None] * auto_g + 1e-30)
        out["xr_rx"] = self._re_im_abs2(gamma_g.transpose(2, 3))
        gamma_adj_g = torch.einsum("gc,nlcb->nglb", m.to(cross_adj_cell_ch.dtype), cross_adj_cell_ch) \
            / torch.sqrt(auto_g[..., :-1] * auto_g[..., 1:] + 1e-30)
        gamma_adj_g = torch.cat([gamma_adj_g, torch.ones_like(gamma_adj_g[..., :1])], 3)
        out["xra_rx"] = self._re_im_abs2(gamma_adj_g.transpose(2, 3))
```

Tóm tắt phép tính (một cửa sổ 10 s; `pm` là tín hiệu điều chế pha `Im[zd conj(s)] / |s|`, `X` là FFT nhiều taper của nó, b = bin, j = bin ngực của reading này, g = nhóm RX, c chạy trên kênh thuộc g):

- `auto_g[g, f, b] = sum_{c in g} mean_taper |X_c(f, b)|^2` rồi lấy trung bình trong ô tần số (chỉ nửa tần số dương, `cells_dbp_positive`).
- `cross_g[g, f, b] = sum_{c in g} mean_taper conj(X_c(f, j)) X_c(f, b)`.
- `xr_rx[g, f, b] = cross_g / sqrt(auto_g[g, f, j] * auto_g[g, f, b])`, lưu 3 số: Re, Im, |.|².
- `xra_rx`: thay bin ngực bằng bin kề phải, `cross_adj_g[g, f, b] = sum_c mean conj(X_c(f, b)) X_c(f, b+1)`, mẫu số `sqrt(auto_g[b] auto_g[b+1])`; bin cuối (cột 17) gán 1.

Bố cục kênh (nhóm trước, rồi Re, Im, |γ|²): kênh `3g`, `3g+1`, `3g+2`. Tôi đã kiểm tra với dữ liệu thật reading +3 và +4: tại bin ngực của cửa sổ đầu, kênh 0, 1, 2 là `1, 0, 1` ở mọi ô tần số (γ của một bin với chính nó); các kênh |γ|² (2, 5, 8, 11) nằm trong [0, 1]; kênh 0 (Re) có dải [-0.919, 1.0] ở +3 và [-0.912, 1.0] ở +4; cột cuối của `xra_rx` bằng 1 (trung bình 1.0); không có NaN. Với reading mịn, `j` là bin ngực tìm trên `m40` của CHÍNH reading đó (xem step 15), không phải bin của reading 0.

## 4. Thuật toán gốc và tác dụng

- **Coherency (magnitude-squared coherence) bằng cross-spectrum trung bình trên nhiều taper**. Hai chuỗi có phổ chéo và phổ riêng; `|gamma|² = |S_xy|² / (S_xx S_yy)` nằm trong [0, 1] và đo mức hai tín hiệu cùng pha tuyến tính ở từng tần số. Cách ước lượng tốt nhất: trung bình phổ chéo trên nhiều eigencoefficient (multitaper, Thomson 1982) thay vì periodogram. Ở đây tín hiệu là điều chế pha của các bin range, tần số chia 40 ô (0.1-50 Hz).
- **Tham số**: taper DPSS `dbp_tapers = dpss(800, 2.0, 3)` trên đoạn 800 frame (4 s), 12 đoạn mỗi cửa sổ (theo docstring `compute`: "mean over 12 taper-segments"); 40 ô log; 4 nhóm RX.
- **Tác dụng so với bản cộng 12 kênh (`xr`)**: giữ thông tin theo từng anten thu để mạng CNN thấy được sự khác nhau giữa các RX (suy luận; repo không ghi lý do), với chi phí 12 kênh thay vì 3.
- **Trên reading mịn**: cho cùng cửa sổ thời gian, coherency của bin b với bin ngực thay đổi nhẹ theo vị trí đọc, thành một biến thể augmentation tự nhiên.

## 5. Nguồn: đọc chỗ nào, bài nói gì

**Thomson 1982, Spectrum estimation and harmonic analysis (`thomson1982`)**. Đọc: trang 33, mục XIV "Estimation of coherence and polyspectra".

> "Naive estimators of these functions (i.e., those corresponding to the periodogram or simple use of ensemble equations for estimators) are typically badly biased" [src:thomson1982 p.33]

Giải thích: Thomson nói các ước lượng coherence / cross-spectrum ngây thơ (periodogram) bị thiên lệch nặng, và đề xuất dùng eigencoefficient (multitaper) cho coherence. Repo dùng DPSS nhiều taper khi tính `auto` và `cross`, đúng hướng đó. Điểm lệch: bài làm coherence giữa hai chuỗi; repo cộng tử và mẫu số trên một nhóm kênh trước khi chia.

**Carter, Knapp & Nuttall 1973** (coherence): toàn văn không truy cập được trong môi trường này; không trích.

**Không tìm thấy** đoạn trong các bài radar có toàn văn (Pi-ViMo, PolyPulse, Singh, Yu) nói trực tiếp về việc gom coherency theo nhóm RX hoặc tính trên reading lẻ bin.

## 6. Khác biệt giữa bài báo và repo

- Thomson mô tả coherence giữa hai chuỗi; repo tính coherency của bin này với bin chuẩn (ngực) hoặc với bin kề, kèm gom kênh theo RX.
- Repo lưu Re, Im và |γ|² của γ phức (mang cả pha), không chỉ độ lớn.

## 7. Chưa xác minh / lưu ý

- Lý do chọn gom theo RX (chứ không theo TX) không ghi trong repo; code nghiên cứu còn có gom theo tx / ch nhưng không triển khai (docstring bước 13).
- `xr_rx`/`xra_rx` được lưu cho cả 9 reading nhưng chỉ `dbp-multistream-cnn` đọc chúng; ảnh hưởng thực của chúng lên kết quả cuối chưa được tôi đo.
- Các giá trị thật nêu ở 3.2 lấy từ một file (`20261105_Bao_lan1`, cửa sổ đầu), không phải thống kê toàn bộ.
