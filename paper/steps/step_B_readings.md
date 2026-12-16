# Stage B — readings (từ lưới ra `(n, 12, 18)`; bù high-pass IF; bản raw và bản filled)
> Mức chắc chắn tổng thể: C   (khái niệm "reading" = lưới đọc ở offset dưới-bin, và nội suy tuyến tính frame lỗi là thiết kế của repo. Phần vật lý, radar có bộ lọc high-pass IF làm méo biên độ theo bin, được datasheet TI xác nhận ở mức A; còn bảng độ lợi cụ thể và việc bù bằng `10^(-gain_dB/20)` là của repo.)

Stage B không phải một bước đánh số riêng: nó chạy bên trong các bước 05, 11, 15 và 18 (`PREPROCESSING_23_STEPS.md`, "Stage B: readings (inside steps 05, 11, 15, 18)"). Các hàm: `preprocessing.read_reading`, `fill_invalid`, `build_readings`.

## 1. Tóm tắt (vào → ra)
- **Vào**: `grids = (grid512, grid1024, grid2048)` của bước 01 và `invalid (n,) bool` của bước 00; danh sách id reading (mặc định 9 id: 0, -1, +1, +3, -3, +4, -4, +5, -5).
- **Ra**: hai dict `{reading id: (n, 12, 18) complex64}`:
  - `raw_readings`: bù high-pass, **không** nội suy frame lỗi (dùng cho beat token, vì token tự nội suy trong cửa sổ của nó);
  - `filled_readings`: frame lỗi được nội suy tuyến tính trên cả phép đo (dùng cho bản đồ).
- 12 = kênh ảo (3 TX x 4 RX); 18 = các bin tuyệt đối 3..20 của lưới 256 (14 cm tới 94 cm), mỗi bin đọc ở offset dưới-bin của reading.
- **Con số thật**: 2 s đầu `20261105_Bao_lan1`: `raw[0].shape = (400, 12, 18)`, `complex64`; 9 reading cho mỗi dict; 0 frame lỗi nên `filled` bằng `raw`. Với 60000 frame, 9 reading là 0,93 GB (`60000 x 12 x 18 x 8` byte x 9), nhân đôi nếu giữ cả raw và filled.
- **Lưu ở đâu**: không lưu. Cả hai dict chỉ là trung gian; file `.npz` chỉ giữ map và token tính ra từ chúng.

## 2. Bài toán cần giải
Ba vấn đề, ba phần của stage B.

**(a) Chọn đúng vị trí đọc trên lưới (reading).** Mỗi reading là 18 vị trí cách nhau đúng 1 bin lưới 256 (từ bin 3 đến 20) cộng một offset dưới-bin (0, ±1/8, ±1/4, ±3/8, ±1/2). Offset chọn lưới nào (512/1024/2048) và cột nào. Chi tiết ánh xạ ở `step_03_fine_grids_quarter.md` và `step_04_fine_grids_eighth.md`.

**(b) Bù đáp ứng high-pass của mạch IF.** Radar có mạch lọc thông cao ở tầng IF (kiến thức chung, chưa đối chiếu: để cắt thành phần gần tần số 0 như rò TX-RX và vật rất gần). Bộ lọc này làm yếu các tần số IF thấp, tức các bin gần. Biên độ đọc ra vì vậy bị bóp nhiều ở bin nhỏ và ít ở bin lớn, dù phản xạ thật có thể cùng mạnh. Nếu không bù, đường cong biên độ theo bin (mà các bản đồ và mạng đọc trên 18 bin) bị biến dạng bởi phần cứng, không phản ánh cơ thể. Ví dụ đo thật (Bao, 2 s): bin 3 của reading 0 đọc từ cột 6 của `grid512` có độ lớn trung bình 106,84; sau bù là 874,47 (nhân 8,185), phù hợp với hệ số của bảng.

**(c) Frame lỗi.** Frame lỗi ở bước 00 (đã mất dữ liệu, điền 0) sẽ tạo nhảy trong chuỗi phức theo thời gian. Stage B nội suy tuyến tính phần thực và phần ảo riêng từng (kênh, bin).

## 3. Repo làm gì
**Bảng độ lợi high-pass** (đơn vị dB, tại các bin 0..15 của lưới 256):

```python
# core/preprocessing.py L59-62
    # IF high-pass gain (dB) of the radar at the 256-grid bins 0..15; compensation is 10^(-gain/20), the gain is linearly
    # interpolated at the (fractional) bin position of a sample and clamped to the last value beyond bin 15.
    HPF_GAIN_DB = np.array([-30.0, -30.0, -24.5646, -18.2599, -14.1774, -11.3245, -9.2381, -7.6629, -6.4448, -5.4844,
                            -4.7149, -4.0901, -3.5767, -3.1503, -2.793, -2.491])
```

Nhận xét của repo: độ lợi nội suy tuyến tính tại vị trí bin (có thể lẻ) của mẫu và giữ không đổi (clamp) ở giá trị cuối cho vị trí vượt bin 15. Bù là `10^(-gain_dB / 20)`.

**Hệ số bù**:

```python
# core/preprocessing.py L194-197
def _hpf_compensation(positions: np.ndarray) -> np.ndarray:
    """float32 amplitude factor 10^(-gain/20) at fractional 256-grid bin positions (gain interpolated linearly)."""
    gain_db = np.interp(positions, np.arange(16), C.HPF_GAIN_DB)
    return (10 ** (-gain_db / 20)).astype(np.float32)
```

`np.interp(positions, np.arange(16), HPF_GAIN_DB)`: nội suy tuyến tính, và `np.interp` giữ giá trị biên ngoài 0..15. Hệ số là một số thực (không có phần pha) ép về `float32`.

**Vị trí của cột lưới trên trục 256**:

```python
# core/preprocessing.py L224-228
def _grid_positions(grid_index: int, columns: np.ndarray) -> np.ndarray:
    """256-grid bin position of grid columns: 512 grid col / 2, 1024 grid (2 col + 1) / 4, 2048 grid (2 col + 1) / 8."""
    if grid_index == 0:
        return columns / 2
    return (2 * columns + 1) / _GRID_POSITION_SCALE[grid_index]
```

Lưới 512: cột/2. Lưới 1024 và 2048: `(2 col + 1) / 4` và `(2 col + 1) / 8` (cột đã là cột của mảng bin lẻ).

**Đọc một reading**:

```python
# core/preprocessing.py L231-236
def read_reading(grids, reading_id: int) -> np.ndarray:
    """One reading (n, 12, 18) complex64, IF high-pass compensated, invalid frames NOT interpolated."""
    grid_index, columns = _reading_columns(reading_id)
    columns = columns[C.FIRST_BIN:C.FIRST_BIN + C.N_BINS]
    gain = _hpf_compensation(_grid_positions(grid_index, columns))   # (18,)
    return grids[grid_index][:, :, columns].astype(np.complex64) * gain
```

Các bước: (1) `_reading_columns` chọn lưới và 21 cột (xem `step_03`); (2) `columns[3:21]` giữ 18 bin tuyệt đối 3..20; (3) tính vị trí 256-grid của từng cột để lấy hệ số bù; (4) chọn các cột từ lưới `(n, 12, 42 hoặc 84)` và nhân với hệ số `(18,)` theo trục bin.

Công thức (ASCII), cho reading id g với offset d (đơn vị bin) và bin tuyệt đối b = 3..20:

    pos(g, b) = b + d
    reading_g[n, ch, b-3] = grid[n, ch, col(g, b)] * 10^( -HPF_dB(pos(g, b)) / 20 )

Ví dụ thật cho reading 0 (bin 3..20): hệ số bù là 8,1846; 5,1153; 3,6832; 2,8967; 2,4163; 2,1001; 1,8803; 1,7209; 1,6014; 1,5095; 1,4372; 1,3793; 1,3321 ở bin 15, và giữ nguyên 1,3321 cho các bin 16..20. Reading +3 ở bin 3 (vị trí 3,25): 7,2772. Tôi kiểm tra: `reading0 == grid512[:, :, 6:42:2][..., :18] * hệ_số_bin` với sai khác 0,0.

**Nội suy frame lỗi**:

```python
# core/preprocessing.py L239-250
def fill_invalid(x: np.ndarray, invalid: np.ndarray) -> np.ndarray:
    """Linear interpolation over invalid frames (axis 0), real and imaginary part separately, per (channel, bin)."""
    if not invalid.any():
        return x
    x = x.copy()
    t = np.arange(len(x))
    good = ~invalid
    flat = x.reshape(len(x), -1)                                   # view of the copy, (n, 12 * 18)
    for j in range(flat.shape[1]):
        flat[invalid, j] = (np.interp(t[invalid], t[good], flat[good, j].real)
                            + 1j * np.interp(t[invalid], t[good], flat[good, j].imag))
    return flat.reshape(x.shape)
```

Với từng cột `j` trong `12 x 18 = 216` cột, tại các frame lỗi: giá trị = `np.interp(t, t_tốt, phần thực) + 1j * np.interp(t, t_tốt, phần ảo)`. Nếu không có frame lỗi thì hàm trả **chính mảng x** (không sao chép). Hệ quả: khi `invalid.sum() == 0`, `filled[rid]` và `raw[rid]` là cùng một mảng, không tốn thêm RAM.

Ví dụ thật có điều khiển (mặt nạ **nhân tạo**: tôi đánh dấu frame 100, 101, 102 của 2 s Bao là lỗi, vì session Bao không có frame lỗi thật): với kênh 0, bin 5, reading 0, giá trị tại frame 99 là (-279,65 + 3,79j), tại 103 là (-289,57 + 18,27j); sau fill, frame 101 là (-284,61 + 11,03j) đúng bằng điểm giữa tuyến tính (-284,614 + 11,029j). Giá trị thật chưa bị che ở frame 101 là (-285,76 + 11,20j), lệch khoảng 1,2 trên biên độ 286 (0,4 %). Biên: đánh dấu frame 0, 1, 2 là lỗi thì cả ba nhận đúng giá trị frame 3 (kiểm tra `np.allclose`: True), vì `np.interp` giữ giá trị biên, không ngoại suy (khớp `docs/KNOWN_ISSUES.md` mục 4).

**Dựng cả hai bản**:

```python
# core/preprocessing.py L253-267
def build_readings(grids, invalid, reading_ids=READING_IDS):
    """(grid512, grid1024, grid2048), invalid (n,) bool -> (raw_readings, filled_readings).

    Both are dicts {reading id: (n, 12, 18) complex64}. raw: HPF compensation only (used by the beat tokens, which interpolate
    inside their own window); filled: invalid frames linearly interpolated over the whole measurement (used by the maps)."""
    invalid = np.asarray(invalid, bool)
    with stage("readings", f"{len(reading_ids)} readings, {int(invalid.sum())} invalid frames to fill", grid512=grids[0], invalid=invalid) as st:
        raw = {}
        for rid in progress(reading_ids, desc="readings", unit="reading", leave=False):
            raw[rid] = read_reading(grids, rid)
        filled = {}
        for rid in progress(reading_ids, desc="fill invalid", unit="reading", leave=False):
            filled[rid] = fill_invalid(raw[rid], invalid)
        st.out(raw_readings=raw, filled_readings=filled)
    return raw, filled
```

Hai vòng: đọc mọi reading, rồi nội suy mọi reading. `raw` không nội suy; `filled` nội suy toàn phép đo.

Hàm bọc trong `preprocessing_steps.py` (dùng cho các bước 05, 11, 15, 18):

```python
# core/preprocessing_steps.py L146-153
def _raw_readings(grids, readings, n_frames):
    """{go: (n, 12, 18) complex64} readings, HPF compensated, invalid frames NOT filled (input of the beat tokens). grids = (g512, g1024, g2048), unused entries None."""
    return {go: pre.read_reading(grids, go)[:n_frames] for go in readings}


def _filled_readings(grids, invalid, readings, n_frames):
    """{go: (n, 12, 18) complex64} readings with invalid frames linearly interpolated over the measurement (input of the maps)."""
    return {go: pre.fill_invalid(pre.read_reading(grids, go)[:n_frames], invalid[:n_frames]) for go in readings}
```

`_raw_readings` cho beat token, `_filled_readings` cho bản đồ.

## 4. Thuật toán gốc và tác dụng
**Bù đáp ứng tần số của bộ lọc analog (equalisation).** Bộ lọc thông cao bậc nhất có biên độ `|H(f)| = f / sqrt(f^2 + fc^2)`; hai bộ ghép nối tiếp có tích hai đáp ứng. Bù là nhân với `1 / |H|`.

Tôi thử khớp bảng `HPF_GAIN_DB` với mô hình hai bộ lọc bậc nhất nối tiếp có tần số góc 175 kHz và 350 kHz, tại tần số IF của bin k là `k x 8 MHz / 256 = 31,25 x k kHz`:

    gain_dB(k) = -10 log10( (1 + (175/f)^2) * (1 + (350/f)^2) ),   f = 31,25 k kHz

Kết quả: khớp bảng với sai lệch lớn nhất 4,6e-5 dB cho k = 2..15; hai giá trị đầu (-30, -30) tương ứng với mô hình vô hạn / -36 dB tại k = 0 và 1 và bị cắt ở -30 dB. Các góc 175 và 350 kHz trùng với `hpfCornerFreq1 = 0, hpfCornerFreq2 = 0` ở dòng `profileCfg` của `config_used.cfg` (hai chỉ số 0 ứng với giá trị đầu tiên trong từng danh sách của datasheet, theo quy ước chỉ số mà tôi suy ra, chưa đối chiếu với tài liệu SDK). Đây là phát hiện của tôi, không phải điều repo viết ra (suy luận mạnh, có kiểm tra số).

Hệ quả suy ra từ mô hình đó (suy luận): với bin 16..20 repo giữ hệ số 1,3321 (clamp theo bảng, độ lợi -2,491 dB), trong khi mô hình cho 1,293 (bin 16), 1,233 (bin 18), 1,190 (bin 20); tức là bù thừa tới khoảng 12 % ở bin 20. Mô hình cũng cho biết bộ lọc làm lệch pha 136,8 độ ở bin 3 và 44,9 độ ở bin 20; repo chỉ bù biên độ (hệ số thực), không bù pha. Vì độ lệch pha này cố định cho mỗi bin, không phụ thuộc thời gian, nó không làm đổi các thay đổi pha theo thời gian của một bin (suy luận).

**Nội suy tuyến tính** frame lỗi: `x(t) = x(t0) + (x(t1) - x(t0)) (t - t0)/(t1 - t0)` cho phần thực và ảo riêng. Hợp lý khi khoảng trống rất ngắn so với tần số của tín hiệu (nhịp tim cỡ 1 Hz; vài frame ở 200 Hz là vài ms); không hợp lý với khoảng trống dài (đường thẳng thay cho một dao động).

Tham số trong repo:

| tham số | giá trị | ý nghĩa |
|---|---|---|
| `FIRST_BIN` / `N_BINS` | 3 / 18 | bin tuyệt đối 3..20 |
| `HPF_GAIN_DB` | 16 giá trị | độ lợi high-pass tại bin 0..15 |
| `READING_OFFSET_BINS` | -1/2 ... +1/2 | offset 9 reading |
| nội suy | `np.interp`, riêng thực / ảo | giữ biên |

## 5. Nguồn: đọc chỗ nào, bài nói gì
**TI IWR6843/IWR6443 datasheet** [`ti_iwr6843_ds`]. Đọc: mục 7.9 "RF Specification", trang 32, chú thích (2) dưới bảng "Receiver".

> "The analog IF stages include high-pass filtering, with two independently configurable first-order high-pass corner frequencies." [src:ti_iwr6843_ds p.32]

> "HPF1 HPF2 175, 235, 350, 700 350, 700, 1400, 2800" [src:ti_iwr6843_ds p.32]

Giải thích: chip có hai bộ lọc thông cao bậc nhất ở tầng IF, mỗi bộ có bốn tần số góc chọn được (kHz): HPF1 là 175, 235, 350, 700 và HPF2 là 350, 700, 1400, 2800. Đây là cơ sở vật lý của bước bù: đáp ứng biên độ không phẳng trong dải IF. Datasheet không cho bảng độ lợi theo bin; bảng của repo là kết quả riêng, mà tôi thấy khớp với hai bộ bậc nhất 175 và 350 kHz (mục 4).

**TI, The fundamentals of millimeter wave radar sensors** [`ti_spyy005`]. Đọc: trang 5, mục "Velocity measurement".

> "The range-FFT corresponding to each chirp will have peaks in the same location, but with a different phase." [src:ti_spyy005 p.5]

Giải thích: tại một bin của range-FFT, các frame liên tiếp có cùng vị trí đỉnh và khác nhau ở pha. Mỗi "reading" là chuỗi phức theo thời gian tại một vị trí, và chuỗi đó chứa pha mà các bước sau khai thác. Bù biên độ không đổi pha tương đối giữa hai frame (hệ số bù thực dương, cùng một bin).

**Chọn range bin trong các bài FMCW** (nối với việc reading giữ cả 18 bin):

**Pi-ViMo (Zhang et al.)** [`2023_pi_vimo_zhang`]. Đọc: phần giới thiệu, trang 2.

> "To estimate chest-wall displacements, one needs to identify one or a few range bins that contain the most informative signals, also called range bin selection." [src:2023_pi_vimo_zhang p.2]

> "Single range bin selection may wrongly select the second or the third range bin with severe distortion in Figure 1a." [src:2023_pi_vimo_zhang p.2]

Giải thích: bài nói chọn range bin là khâu then chốt và chọn một bin có thể sai. Repo không chọn bin ở stage B: nó giữ 18 bin và 12 kênh làm một reading để các bước sau (bước 05 chọn "chest bin") tự chọn.

**Singh et al. 2023** [`2023_singh_bp_mmwave_fmcw_sensors`]. Đọc: mục 3, trang 5.

> "Then, the next step entailed locating the range bin where the human subject was detected." [src:2023_singh_bp_mmwave_fmcw_sensors p.5]

Giải thích: bài định vị một range bin rồi lấy pha ở đó. Reading của repo là "tất cả các bin ứng viên" thay vì một bin.

**Yu et al. 2026** [`2026_yu_scg_cardiac_beamforming_fmcw`]. Đọc: phần phương pháp, trang 4.

> "the index corresponding to the maximum energy is identified, and the complex value at that index is extracted to form a slow-time complex sequence" [src:2026_yu_scg_cardiac_beamforming_fmcw p.4]

Giải thích: bài lấy giá trị phức ở bin năng lượng lớn nhất theo thời gian làm chuỗi slow-time. Reading của repo chính là chuỗi slow-time phức đó nhưng cho tất cả bin 3..20 trước khi chọn.

**Về nội suy frame lỗi và bù high-pass bằng bảng độ lợi:** không tìm thấy đoạn trong bài nói trực tiếp điều này. Phần đó là mức C.

## 6. Khác biệt giữa bài báo và repo
- Bài mở chọn một bin (cực đại biên độ hoặc năng lượng); repo giữ 18 bin x 12 kênh và đọc ở 9 offset dưới-bin.
- Không bài nào trong bộ nguồn mô tả bù đáp ứng high-pass. Datasheet chỉ cho biết có bộ lọc và các góc có thể chọn.
- Bài mở không nói về frame bị mất; nội suy tuyến tính là lựa chọn của repo.
- Hai bản (raw / filled) là thiết kế của repo: beat token nội suy lại trong cửa sổ của nó, `docs/KNOWN_ISSUES.md` mục 4: "build_readings fills over the whole measurement, the beat tokens later fill again inside their own window".

## 7. Chưa xác minh / lưu ý
- **Hiệu chuẩn.** Giá trị reading ở "ADC units (/128 FFT scaling), not calibrated" (docstring đầu `preprocessing.py`); không có đơn vị vật lý.
- **Bù thừa ở bin 16..20** và **không bù pha** là suy luận từ mô hình hai bộ lọc tôi khớp; chưa kiểm tra trên đáp ứng đo thật của radar.
- **Chỉ số cấu hình HPF**: tôi suy 175/350 kHz từ chỉ số 0, 0 của `profileCfg`; mối liên hệ chỉ số - tần số theo SDK chưa được đối chiếu ở đây. Cấu hình có thể khác ở session khác; tôi chỉ đọc `config_used.cfg` của `20261105_Bao_lan1`.
- **Mặt nạ nhân tạo** ở ví dụ nội suy (session Bao không có frame lỗi). Frame toàn số 0 nhưng không có trong `frame_clock.csv` không được coi là lỗi (xem `step_00_load.md`, mục 7), nên chúng đi vào reading như số 0 và không được nội suy.
- **Cờ lỗi.** `invalid` có thể đánh dấu cả một frame mà phần lớn mẫu vẫn còn (ví dụ session Phuc: frame 11056 có `missing_bytes = 21664` nhưng vẫn có 13731 giá trị khác 0); toàn bộ frame bị thay bằng nội suy.
- Mép `k = 0`: các reading âm dùng cột đầu; không ảnh hưởng vì reading bắt đầu ở bin 3 (`docs/KNOWN_ISSUES.md` mục 5).
