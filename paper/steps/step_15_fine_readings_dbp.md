# Bước 15 — fine-readings-dbp (`step_15_fine_readings_dbp`)
> Mức chắc chắn tổng thể: C (bài toán "đọc lưới range ở vị trí lẻ bin" là kỹ thuật chuẩn của xử lý tín hiệu, nhưng không có bài nào trong bộ nguồn mô tả đúng cách đa dạng hoá 9 vị trí đọc này; phần lớn nội dung là thiết kế của repo. Phần lý thuyết zero-padding/FFT là B, phần "chọn bin theo chất lượng tín hiệu" là B.)

Bước này KHÔNG có thuật toán mới: nó chạy lại đúng một lượt tính của các bước 05 / 06 / 08 / 09 / 14 (bản đồ tần số, dòng bsm, hai dòng coherency, dòng tần số cao) trên 6 "reading mịn" thay vì 3 reading thô. Phần lý thuyết của từng dòng nằm ở [step_05_selection_maps.md](step_05_selection_maps.md) (m40, chest, multitaper); file này chỉ tóm tắt và tập trung vào điểm mới: bài toán sub-bin.

## 1. Tóm tắt (vào → ra)

**Vào** (xem `STEP_TABLE[15]` trong `core/preprocessing_steps.py`):
- `grid1024 (n, 12, 42) complex64`: các bin lẻ của FFT 1024 điểm (bước 01/03), vị trí `(2q+1)/4` bin của lưới 256.
- `grid2048 (n, 12, 84) complex64`: các bin lẻ của FFT 2048 điểm (bước 01/04), vị trí `(2e+1)/8` bin.
- `invalid (n,) bool`: frame mất; `duration_s` (10/20/30 s hoặc `None` = cả bước radar 5 phút khi train).

**Ra** (với mỗi reading mịn `go` trong `FINE_READINGS = (3, -3, 4, -4, 5, -5)`):

| key | shape (1 reading) | dtype | ghi chú |
|---|---|---|---|
| `m40` | `(nW, 12, 18, 40)` | float32 | log10 công suất multitaper 0.1-50 Hz (bước 05) |
| `hf` | `(nW, 12, 18, 40)` | float32 | cùng PSD nhưng 50-100 Hz (bước 14) |
| `chest` | `(nW,)` | int64 | bin ngực tuyệt đối, tính trên `m40` của CHÍNH reading đó |
| `bsm`, `xr`, `xra` | `(nW, 3, 18, 40)` | float32 | bước 06, 08, 09 |
| `start_s[go]` | `(nW,)` | float64 | giây |
| `all_maps[go]` | như trên + `xr_rx`, `xra_rx` (+ `sbp_c40` nếu chế độ cần) | | kết quả đầy đủ của một lượt, bước 16/17 chỉ lấy khoá từ đây |

`nW` = 2 khi đo 20 s (cửa sổ 10 s không chồng lấn); khi train (`duration_s=None`) mỗi reading mịn có 30 cửa sổ (bước 10 s). Đã kiểm tra trên file thật `data/features/20261105_Bao_lan1.npz`: `maps/3/m40 (30, 12, 18, 40) float32`, `maps/3/chest (30,) int64`, `maps/3/bsm (30, 3, 18, 40)`, `start_s/3 (30,)`; cả sáu reading mịn có đúng tám khoá `bsm, chest, hf, m40, xr, xr_rx, xra, xra_rx` và KHÔNG có `sbp_c40` (xem [step_16_fine_readings_sbp.md](step_16_fine_readings_sbp.md)). Lúc triển khai, `extract_features` đưa chúng vào `features["dbp"][go]` và `features["grp"][go]`.

## 2. Bài toán cần giải

### 2.1 Vì sao có "reading" ở vị trí lẻ bin

Radar FMCW biến khoảng cách thành tần số phách; FFT 256 điểm theo thời gian nhanh (range FFT) cho các "bin" cách nhau 4.683 cm (repo ghi trong `core/preprocessing.py`: "Range bin of the 256-point FFT = 4.683 cm (3.2 GHz sweep)"; `c / 2B = 3e8 / (2 * 3.2e9) = 4.6875 cm`, tính nhẩm khớp). Một mặt phản xạ thật, ví dụ thành ngực, nằm ở khoảng cách bất kỳ, tức thường rơi GIỮA hai bin. Khi đó năng lượng của nó bị chia cho các bin lân cận (rò phổ, "scalloping").

Ví dụ số (thí nghiệm tổng hợp do tôi chạy bằng numpy cho tài liệu này, KHÔNG phải dữ liệu radar): một tín hiệu phức đơn tần ở vị trí 7.3 bin, 256 mẫu, cửa sổ chữ nhật (đúng như repo: không dùng window cho range FFT). Biên độ chuẩn hoá tại các vị trí đọc quanh bin 7:

| vị trí đọc (bin) | 6.5 | 6.625 | 6.75 | 6.875 | 7.0 | 7.125 | 7.25 | 7.375 | 7.5 |
|---|---|---|---|---|---|---|---|---|---|
| biên độ | 0.234 | 0.402 | 0.572 | 0.728 | 0.858 | 0.950 | 0.996 | 0.991 | 0.935 |

Tại bin nguyên 7 ta chỉ thấy 0.858 và ở bin 8 chỉ 0.368 (không có trong bảng), trong khi đỉnh thật ≈ 1.0 ở 7.3. Nói cách khác: cùng một vật, tuỳ vị trí tuyệt đối của nó so với lưới 256 bin mà mẫu tại "bin 7" khác nhau về biên độ và về pha trộn lẫn của các bin lân cận. Với radar vital-sign, thứ ta quan tâm là dao động rất nhỏ (mm) của pha/biên độ nên sự trộn lẫn này ảnh hưởng thẳng đến bản đồ phổ `m40` của từng bin.

### 2.2 Zero-padding không làm tăng độ phân giải

Đệm số 0 cho tín hiệu 256 mẫu lên 512/1024/2048 điểm rồi FFT chỉ lấy mẫu dày hơn CÙNG một phổ liên tục (DTFT) của cửa sổ 256 mẫu; nó không thêm thông tin, không tách được hai vật gần hơn 4.68 cm. Độ phân giải chỉ phụ thuộc băng thông quét. Đây là điều TI nói về độ phân giải (mục 5 dưới đây), còn cái zero-padding mang lại là: cho phép ĐỌC phổ ở vị trí `k + 1/8, k + 1/4, k + 3/8, k + 1/2` bin thay vì chỉ ở `k`. Chỗ lẻ cho ta những "góc nhìn" khác nhau của cùng một khối dữ liệu.

### 2.3 Vì sao dùng nhiều offset, và vì sao DBP dùng cả 9

Repo giữ 9 reading tương ứng 9 offset cách nhau 1/8 bin trong khoảng [-1/2, +1/2]: `-1/2, -3/8, -1/4, -1/8, 0, +1/8, +1/4, +3/8, +1/2`. Trong code, mục đích của chúng được nói thẳng ở docstring của `DbpSubBinAugmentedCnn`: mạng được train trên nhiều reading và cửa sổ test được lấy trung bình trên nhiều căn chỉnh lưới range ("trained on, and test windows are averaged over, several range-grid alignments"). Nghĩa là các reading này đóng vai trò augmentation lúc train (chỉ mạng `dbp-subbin-augmented-cnn`) và test-time augmentation lúc suy luận (mọi nhánh DBP). Chi tiết:

- `DURATIONS[10/20/30]["readings"]["dbp"] = READING_IDS` (cả 9) ở mọi độ dài đo, trong khi SBP map ở 20/30 s chỉ có 3 reading.
- DBP map networks, bộ ridge G1 và beat network DBP đều lấy MEDIAN trên 9 reading (docstring đầu `core/ensemble.py`: G1 là median theo R với R là cả 9 reading; beat DBP cũng median trên 9 reading).
- Lúc train, `dbp-subbin-augmented-cnn` có `extra_train_readings=(-1, 1, 3, -3, 4, -4, 5, -5)` (thêm 8 reading, cửa sổ bước 10 s, cùng nhãn).

```python
# core/models/dbp_cnn.py L168-174
class DbpSubBinAugmentedCnn(DbpStreamNetwork):
    """BSXaHA_dbp: streams bsm (3) + xr (3) + xra (3) + hf (12); 384-d embedding; plain 2-output head (Huber).

    "Sub-bin augmented": the TRAINING set contains, besides the standard range reading (offset 0), the 8 sub-bin range readings
    of each window (go +-1 = +-0.5 bin, +-3 = +-0.25, +-4 = +-0.125, +-5 = +-0.375 bin; same labels), so the embedding is
    trained on, and test windows are averaged over, several range-grid alignments.  Loss = Huber * LDS + 0.5 CCC + mean teacher.
    """
```

Lý do thiết kế "vì sao DBP cần 9 chứ không phải 3" không được ghi trong repo. (suy luận) Có lẽ là lựa chọn thực nghiệm của nhóm nghiên cứu: median trên nhiều căn chỉnh lưới giảm ảnh hưởng của việc ngực rơi gần ranh giới bin; repo không ghi số liệu so sánh 3 với 9 reading.

### 2.4 Các reading mịn khác nhau bao nhiêu (số liệu thật)

Trên file `20261105_Bao_lan1.npz`, so `m40` của từng reading với `m40` của reading 0 ở CÙNG thời điểm bắt đầu (30 cửa sổ: 0, 10, ..., 290 s; do tôi tính, `python -I`):

| reading | offset (bin) | mean abs(m40 - m40[0]) | tương quan | chest trùng reading 0 |
|---|---|---|---|---|
| -1 | -1/2 | 0.227 | 0.9871 | 17 % |
| +1 | +1/2 | 0.224 | 0.9863 | 83 % |
| -5 | -3/8 | 0.186 | 0.9913 | 43 % |
| +5 | +3/8 | 0.180 | 0.9910 | 97 % |
| -3 | -1/4 | 0.132 | 0.9956 | 67 % |
| +3 | +1/4 | 0.126 | 0.9955 | 97 % |
| -4 | -1/8 | 0.067 | 0.9988 | 97 % |
| +4 | +1/8 | 0.065 | 0.9988 | 97 % |

(m40 là log10 công suất; khoảng giá trị của reading 0 trong 30 cửa sổ này: từ -2.52 đến 5.75, SD 1.81.) Độ chênh tăng gần tuyến tính theo |offset|, đúng với trực giác "càng đọc xa vị trí 0 thì càng khác". "chest trùng" nhỏ ở reading âm vì bin ngực tuyệt đối dịch đi khi chỉ số cột đại diện cho vị trí `bin + offset` khác nhau (suy luận, ví dụ minh hoạ: một đỉnh ở vị trí khoảng 9.3 bin hiện mạnh nhất ở cột 9 của reading 0 nhưng ở cột 10 của reading -1, vì cột 10 của reading -1 đọc vị trí 9.5).

## 3. Repo làm gì

### 3.1 Từ ADC đến ba lưới (nhắc lại bước 01)

```python
# core/preprocessing.py L148-161
def _range_grids_chunk(adc, a: int, b: int):
    """Range FFTs of frames [a, b) at 512 / 1024 / 2048 points; returns three complex64 arrays (b - a, 12, bins)."""
    n = b - a
    x = np.asarray(adc[a:b], dtype=np.float32).reshape(n, -1)
    # Interleaved samples I0 Q0 I1 Q1 ... (decoding kept as in the trained system, see KNOWN_ISSUES.md).
    c = (x[:, 0::2] + 1j * x[:, 1::2]).reshape(n, C.N_LOOPS, C.N_TX, C.N_RX, C.N_SAMPLES)   # (n, loop, tx, rx, sample)
    c = c - c.mean(-1, keepdims=True)                              # DC removal per chirp and RX
    out = []
    for size, keep in zip(C.GRID_SIZES, C.GRID_KEEP):
        # zero-padded FFT, no window, first `keep` bins, mean over the 4 loops, scale -> (n, tx, rx, keep)
        spectrum = np.fft.fft(c, n=size, axis=-1)[..., :keep].mean(1) / C.FFT_SCALE
        out.append(spectrum.reshape(n, C.N_CHANNELS, keep))
    g512, g1024, g2048 = out
    return g512, g1024[..., 1::2], g2048[..., 1::2]               # odd bins of the finer grids (half-/quarter-bin positions)
```

- `c` là mẫu phức `I + jQ`, sau khi trừ trung bình (DC) theo từng chirp. FFT với `n=size` tự đệm 0 từ 256 lên `size` điểm; không có cửa sổ (rectangular).
- `[..., :keep]` giữ các bin đầu (`GRID_KEEP = (42, 84, 168)`), `.mean(1)` trung bình 4 loop, chia 128.
- Dòng cuối: chỉ giữ bin LẺ của 1024 và 2048. Lý do (đọc từ công thức vị trí): bin chẵn `2q` của FFT 1024 ở vị trí `2q/4 = q/2` bin, trùng đúng bin `q` của lưới 512; tương tự bin chẵn của 2048 trùng lưới 1024. Chỉ bin lẻ mới cho vị trí MỚI: `(2q+1)/4` là `k + 1/4` hoặc `k + 3/4 = (k+1) - 1/4`; `(2e+1)/8` là `k + 1/8, 3/8, 5/8 (= k+1 - 3/8), 7/8 (= k+1 - 1/8)`. Do đó 9 reading phủ đủ các bội của 1/8 bin trong [-1/2, 1/2].

### 3.2 id `go` ↔ lưới ↔ cột ↔ offset

```python
# core/recipes.py L54-55
READING_IDS = (0, -1, 1, 3, -3, 4, -4, 5, -5)                   # all nine readings (DBP maps, DBP beat member, training feature files)
READING_OFFSET_BINS = {0: 0.0, -1: -0.5, 1: 0.5, 3: 0.25, -3: -0.25, 4: 0.125, -4: -0.125, 5: 0.375, -5: -0.375}
```

`go` KHÔNG phải số bin: `-1` nghĩa là -1/2 bin, `+3` là +1/4, `+4` là +1/8, `+5` là +3/8. Hàm chọn cột:

```python
# core/preprocessing.py L200-219
def _reading_columns(reading_id: int) -> tuple[int, np.ndarray]:
    """Which grid (0: 512, 1: 1024, 2: 2048) and which grid columns (21 positions k + offset, k = 0..20) hold a reading.

    The position k - 1/2 etc. at k = 0 would be negative: the first grid column is used instead (edge rule of the legacy code).
    Only bins 3..20 are used later, so the edge never reaches the output."""
    k = np.arange(21)
    if reading_id == 0:
        return 0, 2 * k                                           # 512 grid: position m / 2 -> m = 2k
    if reading_id == 1:
        return 0, 2 * k + 1
    if reading_id == -1:
        return 0, np.concatenate([[0], 2 * k[1:] - 1])
    if reading_id == 3:
        return 1, 2 * k                                           # 1024 grid: position (2q + 1) / 4 = k + 1/4 -> q = 2k
    if reading_id == -3:
        return 1, np.concatenate([[0], 2 * k[1:] - 1])            # k - 1/4 -> q = 2k - 1
    eighth_offset = {4: 1, -4: -1, 5: 3, -5: -3}[reading_id]       # 2048 grid: (2e + 1) / 8 = k + offset / 8
    e = {1: 4 * k, -1: 4 * k - 1, 3: 4 * k + 1, -3: 4 * k - 2}[eighth_offset]
    return 2, np.clip(e, 0, 83)

```

Với `k = 0..20` là bin 256-lưới (về sau chỉ lấy bin 3..20):

| go | lưới | cột lấy cho bin k | vị trí đọc (bin 256) |
|---|---|---|---|
| 0 | 512 (index 0) | `2k` | `k` |
| +1 | 512 | `2k + 1` | `k + 1/2` |
| -1 | 512 | `2k - 1` (k = 0: cột 0) | `k - 1/2` |
| +3 | 1024 (index 1) | `2k` | `k + 1/4` |
| -3 | 1024 | `2k - 1` | `k - 1/4` |
| +4 | 2048 (index 2) | `4k` | `k + 1/8` |
| -4 | 2048 | `4k - 1` | `k - 1/8` |
| +5 | 2048 | `4k + 1` | `k + 3/8` |
| -5 | 2048 | `4k - 2` | `k - 3/8` |

(Tôi đã chạy `_reading_columns` + `_grid_positions` cho cả 9 id và bin đầu của reading, vị trí in ra là 3.0, 2.5, 3.5, 3.25, 2.75, 3.125, 2.875, 3.375, 2.625: đúng bảng trên.) Chú ý cột của mảng `grid1024` đã là mảng bin lẻ (`[..., 1::2]`), nên cột `c` ứng bin FFT `2c+1`, vị trí `(2c+1)/4`; công thức đó nằm ở:

```python
# core/preprocessing.py L224-236
def _grid_positions(grid_index: int, columns: np.ndarray) -> np.ndarray:
    """256-grid bin position of grid columns: 512 grid col / 2, 1024 grid (2 col + 1) / 4, 2048 grid (2 col + 1) / 8."""
    if grid_index == 0:
        return columns / 2
    return (2 * columns + 1) / _GRID_POSITION_SCALE[grid_index]


def read_reading(grids, reading_id: int) -> np.ndarray:
    """One reading (n, 12, 18) complex64, IF high-pass compensated, invalid frames NOT interpolated."""
    grid_index, columns = _reading_columns(reading_id)
    columns = columns[C.FIRST_BIN:C.FIRST_BIN + C.N_BINS]
    gain = _hpf_compensation(_grid_positions(grid_index, columns))   # (18,)
    return grids[grid_index][:, :, columns].astype(np.complex64) * gain
```

Điều đáng chú ý thứ hai: hệ số bù bộ lọc thông cao IF (`_hpf_compensation`) được tính tại VỊ TRÍ thật của cột (nội suy tuyến tính bảng `HPF_GAIN_DB`, kẹp ở giá trị bin 15 trở đi). Ví dụ với bin 3: reading 0 (vị trí 3.0) nhân 8.1846; reading +4 (3.125) nhân 7.7175; reading +3 (3.25) nhân 7.2772; reading +1 (3.5) nhân 6.4704 (tôi tính bằng `np.interp`, cùng công thức với code). Nếu không bù đúng vị trí, các reading lệch nhau một hệ số biên độ không có thật.

Ngoại lệ biên: `-1`, `-3` tại `k = 0` dùng cột đầu (quy tắc "legacy edge rule", `docs/KNOWN_ISSUES.md` mục preprocessing 5) và không bao giờ vào đầu ra vì reading bắt đầu ở bin tuyệt đối 3.

### 3.3 Lượt tính chung của bước 15

```python
# core/preprocessing_steps.py L156-162
def _map_pass(grids, invalid, duration_s, readings, device):
    """ONE pass of `fe.compute_window_maps` over `readings` (all keys). Returns all_maps {go: {key: (nW, ...)}}."""
    n = _n_frames(invalid, duration_s)
    filled = _filled_readings(grids, invalid, readings, n)
    starts = {go: _map_starts(n, duration_s, go) for go in readings}
    sbp = [go for go in _sbp_readings(duration_s) if go in readings]
    return fe.compute_window_maps(filled, starts, sbp, device)
```

`filled_readings` đọc từng reading từ lưới rồi nội suy tuyến tính các frame mất (`fill_invalid`) trên cả phép đo; `compute_window_maps` chạy một lượt `WindowMapComputer` tính đủ m40, hf, xr, xra, xr_rx, xra_rx, bsm, chest (và sbp_c40 cho các reading trong `sbp`). Cửa sổ 10 s = 2000 frame, tính theo lô 9.

```python
# core/preprocessing_steps.py L444-456
def step_15_fine_readings_dbp(grid1024, grid2048, invalid, duration_s=None, device="cpu"):
    """Step 15 fine-readings-dbp: DBP maps and streams of the fine readings +3, -3 (1024 grid) and +4, -4, +5, -5 (2048 grid).

    Maths: as steps 05, 06, 08, 09, 14 (m40, chest, bsm, xr, xra, hf) with the readings read at the sub-bin offsets 1/4, 1/8, 3/8.
    INPUTS   grid1024 (n, 12, 42) complex64 (step 03), grid2048 (n, 12, 84) complex64 (step 04), invalid (n,) bool, duration_s, device.
    OUTPUTS  maps[go]{m40, chest, bsm, xr, xra, hf} (nW, ...) as in steps 05-14, go in FINE_READINGS; start_s[go];
             all_maps[go]: the complete pass of the fine readings (adds xr_rx, xra_rx and sbp_c40 where the mode needs it) for steps 16 and 17.
    Calls    feature_extraction.compute_window_maps.   Research caches: scratch/n7/cache_qm, cache_qm8 (the raw beat windows rawq10 / rawe10 are the
    intermediates of step 18 and are not stored)."""
    all_maps = _map_pass((None, grid1024, grid2048), invalid, duration_s, FINE_READINGS, device)
    out = _pick_maps(all_maps, invalid, duration_s, FINE_READINGS, ("m40", "chest", "bsm", "xr", "xra", "hf"))
    out["all_maps"] = all_maps
    return out
```

Chỉ có ba điểm khác với bước 05: (1) tuple lưới là `(None, grid1024, grid2048)`, tức không dùng lưới 512; (2) danh sách reading là `FINE_READINGS`; (3) chỉ lấy sáu khoá `m40, chest, bsm, xr, xra, hf` (`sbp_c40` là việc của bước 16, `xr_rx`/`xra_rx` của bước 17) nhưng trả luôn `all_maps` để các bước 16/17 khỏi tính lại. Cửa sổ: đo = `fe.window_starts(n_frames)` (0, 10, 20 s, không chồng lấn); train = `fe.training_window_starts` (reading khác 0 bước 10 s, 30 cửa sổ trên 300 s). Mỗi reading tự tìm `chest` trên `m40` của chính nó.

## 4. Thuật toán gốc và tác dụng

- **Zero-padded FFT (nội suy phổ)**. Đệm 0 rồi FFT = đánh giá DTFT của cửa sổ 256 mẫu tại lưới dày hơn. Tham số trong repo: 512 / 1024 / 2048 điểm (gấp 2, 4, 8). Cho ta giá trị phổ ở các vị trí 1/2, 1/4, 1/8 bin mà không đổi độ phân giải thật.
- **Đọc ở nhiều offset như augmentation**. Mỗi offset cho một "lát cắt" khác của cùng dữ liệu; train trên chúng tăng số mẫu và làm mạng ít phụ thuộc vào việc ngực rơi đúng vào đâu so với lưới. Khi suy luận, gộp (median / trung bình) trên 9 reading là một dạng test-time augmentation.
- **Cái mà cách đơn giản hơn không cho**: chỉ một reading (offset 0) cố định phép lấy mẫu; nếu ngực nằm gần ranh giới giữa hai bin, biên độ và pha tại hai bin đó thay đổi mạnh so với khi ngực nằm giữa tâm bin (xem bảng 2.1).
- Cùng họ bài toán: ước lượng vị trí đỉnh phổ ở mức lẻ bin từ các bin lân cận (Jacobsen-Kootsookos 2007; toàn văn không truy cập được trong môi trường này; (kiến thức chung, chưa đối chiếu toàn văn): họ bàn cách ước lượng tần số lẻ bin từ vài bin FFT quanh đỉnh). Repo có một phiên bản tương tự riêng cho chest: `detect_chest` / `beat_chest` tính `d = 0.5 (r[-1] - r[+1]) / (r[-1] - 2 r[0] + r[+1])` (parabol trên log công suất băng thở), kẹp ±0.5. Đó là cách tìm vị trí ngực lẻ bin, và được dùng cho hiệu chỉnh offset ở bước 23 (`candidate_chest_index` trừ `READING_OFFSET_BINS[reading]`). Hai việc này khác nhau: nội suy parabol ước lượng vị trí; zero-padding + nhiều reading đa dạng hoá phép đọc.

## 5. Nguồn: đọc chỗ nào, bài nói gì

**TI, Iovescu & Rao, The fundamentals of millimeter wave radar sensors (`ti_spyy005`)**. Đọc: trang 5, mục "Range resolution".

> "Fourier transform theory states that you can increase the resolution by increasing the length of the IF signal." [src:ti_spyy005 p.5]

> "The range resolution (dRes) depends only on the bandwidth swept by the chirp (Equation 9):" [src:ti_spyy005 p.5]

Giải thích: bài nói độ phân giải range chỉ phụ thuộc băng thông quét và độ dài (thời gian quan sát) của tín hiệu IF thật, không nói tới zero-padding. Điều này đối chiếu với phần 2.2: đệm 0 không tăng độ phân giải (suy luận từ lý thuyết Fourier thông thường; bài TI không bàn zero-padding), nên bin 4.68 cm là giới hạn; 9 reading là 9 cách đọc, không phải 9 lần đo độc lập về không gian.

**Zhang et al., Pi-ViMo (`2023_pi_vimo_zhang`)**. Đọc: trang 2 (mục mở đầu, lý do chọn range bin) và trang 6 (mục 2.2.3 MSP selection).

> "Second, a fixed position on a chest wall may fall into different range bins at different time." [src:2023_pi_vimo_zhang p.2]

> "The selection criteria is associated with the signal quality in each range bin, instead of energy level alone." [src:2023_pi_vimo_zhang p.6]

Giải thích: bài chỉ ra đúng vấn đề nền tảng của bước này: vị trí cố định trên ngực không trùng cố định với một range bin, và nên chọn bin theo chất lượng tín hiệu chứ không theo năng lượng. Repo xử lý theo hướng khác (đọc 9 vị trí lẻ bin, chọn bin ngực bằng công suất băng thở, rồi để mạng/ridge học); bài Pi-ViMo không dùng zero-padding hay reading lẻ bin (trong các đoạn tôi đã đọc không có).

**Zhu et al., PolyPulse (`2025_polypulse_multisite_ptt_zhu`)**. Đọc: trang 8 (thiết kế đầu vào) và trang 30 (data augmentation).

> "This design is motivated by the observation that the neighboring range and angle bins also contain valuable information as the pulse propagates across adjacent tissue regions." [src:2025_polypulse_multisite_ptt_zhu p.8]

> "This technique forces the model to learn from different spatial combinations, preventing it from over-relying on specific bins that might have strong signals in the training data but could be less reliable in real-world scenarios." [src:2025_polypulse_multisite_ptt_zhu p.30]

Giải thích: PolyPulse dùng một vùng bin lân cận và augmentation kiểu bỏ ngẫu nhiên bin không gian để mạng không dựa vào một bin duy nhất. Đây là cùng tinh thần (đa dạng hoá lựa chọn không gian khi train) nhưng cơ chế khác (bỏ bin, không phải đọc lẻ bin).

**Shanmugam et al., Better Aggregation in Test-Time Augmentation (`2021_better_aggregation_tta_shanmugam`)**. Đọc: trang 1.

> "For example, one could average the predictions from various cropped versions of a test image, so that the final prediction is robust to any single unfavorable crop." [src:2021_better_aggregation_tta_shanmugam p.1]

Giải thích: định nghĩa test-time augmentation: gộp dự đoán trên nhiều phiên bản biến đổi của đầu vào. 9 reading của một cửa sổ là 9 "phiên bản" của cùng nhịp đo; repo gộp bằng median (G1, beat DBP) thay vì trọng số học được của bài này.

**Không có toàn văn**: Jacobsen & Kootsookos 2007 (ước lượng tần số bằng nội suy FFT) và Choi 2021 (chọn range bin bằng MPC): toàn văn không truy cập được trong môi trường này; chỉ nêu tên, không trích. Choi 2021 được brief ghi là bài về chọn range bin ("MPC range selection"); tôi không có toàn văn nên không đối chiếu và không dùng làm bằng chứng.

## 6. Khác biệt giữa bài báo và repo

- Các bài trong bộ nguồn chọn MỘT hay vài bin theo tiêu chí chất lượng (Pi-ViMo) hoặc dùng vùng bin lân cận (PolyPulse); repo giữ nguyên 18 bin (3..20) cho mỗi reading, và tạo 9 phiên bản của toàn bộ lưới bằng cách dịch vị trí đọc.
- Không bài nào trong bộ nguồn dùng zero-padding như một phương tiện augmentation; đây là thiết kế của repo.
- TTA của Shanmugam học trọng số gộp; repo dùng median/trung bình cố định (G1: median trên 9 reading; A3: trung bình).

## 7. Chưa xác minh / lưu ý

- Lý do cụ thể chọn đúng 9 offset (bội của 1/8 trong [-1/2, +1/2]) và chọn median thay vì trung bình cho DBP không được ghi trong repo (suy luận ở mục 2.3).
- Các con số ở mục 2.1 là mô phỏng một tín hiệu đơn tần lý tưởng (không nhiễu, không cửa sổ), chỉ để minh hoạ scalloping; ngực thật là một mặt phản xạ trải rộng.
- Bảng 2.4 tính trên một phiên ghi (`20261105_Bao_lan1`), 30 cửa sổ; không tổng quát hoá cho người khác.
- Quy tắc biên của reading âm tại k = 0 là kế thừa từ code nghiên cứu (KNOWN_ISSUES) và không ảnh hưởng đầu ra.
- Các bước 05/06/08/09/14 của reading mịn chạy trên bản "filled" của reading (nội suy frame mất); beat token (bước 18) dùng bản "raw". Chi tiết trong [step_18_beat_tokens_fine.md](step_18_beat_tokens_fine.md).
