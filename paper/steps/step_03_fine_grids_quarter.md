# Bước 03 — fine-grids-quarter (lưới 1024 điểm, các vị trí 1/4 bin)
> Mức chắc chắn tổng thể: C   (phép biến đổi là zero-padded FFT, kiến thức chuẩn; nhưng việc dùng bin lẻ của FFT 1024 điểm làm các "reading" +3 / -3 là thiết kế của repo, không bài nào trong bộ nguồn mở làm thế. Jacobsen & Kootsookos 2007, bài về nội suy đỉnh FFT, không có toàn văn.)

## 1. Tóm tắt (vào → ra)
- **Vào**: `adc` `(n, 24576)` `int16`, hoặc `grids` là dict đầu ra của bước 01.
- **Ra**: `grid1024` `(n, 12, 42)` `complex64`: bin `2q + 1` của FFT 1024 điểm, tức vị trí `(2q + 1) / 4` trên lưới 256 bin (q = 0..41, vị trí 0,25; 0,75; 1,25; ... 20,75).
- **Con số thật**: 2 s đầu của `20261105_Bao_lan1`: `grid1024 (400, 12, 42) complex64`.
- **Lưu ở đâu**: không lưu (xem bước 01, `.npz` chỉ giữ map / token).
- **Không tính lại**: nếu truyền `grids` thì bước chỉ trả mảng sẵn có; nếu chỉ truyền `adc`, nó chạy lại cả lượt của bước 01 và giữ lưới 1024 (cùng chi phí bước 01).
- Dùng cho hai reading: **+3** (offset +1/4 bin) và **-3** (offset -1/4 bin).

## 2. Bài toán cần giải
Lưới 256 bin cách nhau 4,68 cm, còn vị trí thật của lồng ngực không trùng với bin. Giá trị đọc ở một vị trí cố định phụ thuộc vào vị trí đó nằm cách đỉnh bao xa (mất tới 3,92 dB khi lệch nửa bin; xem bảng dưới). Để mạng thấy ngực qua nhiều "lát cắt" khác nhau của cùng một phổ, repo đọc phổ ở các vị trí lệch nhau: nguyên bin, ±1/2, ±1/4, ±1/8, ±3/8 bin. Bước 03 cung cấp hai vị trí ±1/4 bin.

Đo thật (2 s Bao, trung bình độ lớn trên thời gian và 12 kênh, không bù high-pass) quanh đỉnh của người (khoảng 9 bin, 42 cm):

| vị trí (bin 256) | 8,5 | 8,75 | 9,0 | 9,25 | 9,5 |
|---|---|---|---|---|---|
| nguồn | grid512 | grid1024 | grid512 | grid1024 | grid512 |
| trung bình độ lớn | 150,5 | 216,8 | 258,7 | 267,4 | 245,7 |

Đỉnh rơi gần 9,1-9,25 (giá trị 267,3 và 267,4 ở 9,125 và 9,25 từ lưới 2048 và 1024), cao hơn bin nguyên 9,0 khoảng 3 % và bin 9,5 khoảng 9 %. Ví dụ này minh hoạ vì sao vị trí lấy mẫu thay đổi giá trị đọc.

Thí nghiệm tổng hợp (một hàm mũ phức ở vị trí p, FFT 256 điểm không zero-pad): độ lớn đỉnh chia cho 256: p = 6,0: 1,000; 6,125: 0,974; 6,25: 0,900; 6,375: 0,784; 6,5: 0,637 (mất 3,92 dB). Lưới mịn không cải thiện độ phân giải, chỉ cho phép đọc ở p.

Nếu bỏ bước 03 thì các reading +3 và -3 không có; mạng SBP map 10 s (5 reading) và mạng beat dùng 5 reading, và DBP dùng cả 9 reading, sẽ thiếu các lát cắt này (`recipes.py` L52-56).

## 3. Repo làm gì
Phần FFT dùng chung với bước 01; riêng lưới 1024 là dòng cuối:

```python
# core/preprocessing.py L156-161
    for size, keep in zip(C.GRID_SIZES, C.GRID_KEEP):
        # zero-padded FFT, no window, first `keep` bins, mean over the 4 loops, scale -> (n, tx, rx, keep)
        spectrum = np.fft.fft(c, n=size, axis=-1)[..., :keep].mean(1) / C.FFT_SCALE
        out.append(spectrum.reshape(n, C.N_CHANNELS, keep))
    g512, g1024, g2048 = out
    return g512, g1024[..., 1::2], g2048[..., 1::2]               # odd bins of the finer grids (half-/quarter-bin positions)
```

`g1024[..., 1::2]` giữ cột 1, 3, 5, ... của 84 bin đầu (`GRID_KEEP[1] = 84`), tức 42 cột: bin `2q + 1`. Bin chẵn `2q` trùng với bin `q` của FFT 512 điểm (vị trí q/2), nên đã có ở `grid512`.

Hàm bọc của bước:

```python
# core/preprocessing_steps.py L252-263
def step_03_fine_grids_quarter(adc=None, grids=None, threads=4, chunk=25):
    """Step 03 fine-grids-quarter: ADC -> 1024-point grid (quarter-bin readings +3, -3).

    Maths: as step 01 with a 1024-point FFT, odd bins 2q + 1 (256-grid position (2q + 1) / 4).
    INPUTS   adc (n, 24576) int16, OR grids = the output dict of step 01 (then nothing is computed, the array is handed on).
    OUTPUTS  grid1024 (n, 12, 42) complex64
    RECOMPUTATION: `compute_range_grids` makes the three grids in one pass; given only `adc` this step runs that pass and keeps the
    1024 grid (the same cost as step 01).  Give `grids` to avoid it.
    Calls    preprocessing.compute_range_grids.   Research cache: runs_5min/newn7/cache_q."""
    if grids is not None:
        return {"grid1024": grids["grid1024"]}
    return {"grid1024": step_01_range_grids(adc, threads, chunk)["grid1024"]}
```

Các reading +3, -3 đọc lưới này ở đâu (`_reading_columns`):

```python
# core/preprocessing.py L200-218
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

Với `reading_id = 3`: cột `2k` của `grid1024`, vị trí `(2 * 2k + 1) / 4 = k + 1/4`. Với `reading_id = -3`: cột `2k - 1`, vị trí `(2(2k - 1) + 1) / 4 = k - 1/4` (k = 0 dùng cột 0, "edge rule", không ảnh hưởng đầu ra vì reading bắt đầu ở bin 3). Tôi in thật các cột cho bin 3.. của reading: `+3` dùng cột 6, 8, 10, 12, ... (vị trí 3,25; 4,25; 5,25; ...); `-3` dùng cột 5, 7, 9, ... (2,75; 3,75; 4,75; ...).

Công thức: `grid1024[n, ch, q] = FFT_1024(c')[2q + 1] / 128` (trung bình 4 loop, như bước 01). Tôi kiểm tra số: bin lẻ của FFT 1024 bằng DTFT của chirp 256 mẫu tính tại vị trí `(2q+1)/4` (sai khác cỡ 6e-12).

## 4. Thuật toán gốc và tác dụng
**FFT có zero-padding** = lấy mẫu dày phổ liên tục DTFT của chuỗi hữu hạn. Với chuỗi 256 mẫu, đệm 0 tới 1024 điểm thì FFT cho DTFT ở các tần số `k / 1024` vòng mỗi mẫu, tức các vị trí `k / 4` bin của lưới 256. Hệ quả:

- không có thông tin mới ngoài 256 mẫu; chỉ có lấy mẫu dày. Độ phân giải vẫn `c / (2B) = 4,68 cm`;
- bin chẵn lặp lại lưới 512, nên chỉ bin lẻ là mới;
- hai vị trí 1/4 và 3/4 trong mỗi bin: `+1/4` và `-1/4` của bin kế tiếp.

Tham số: `GRID_SIZES[1] = 1024`, `GRID_KEEP[1] = 84`, `READING_OFFSET_BINS = {3: 0.25, -3: -0.25}` (`recipes.py` L55).

Việc zero-pad để nội suy đỉnh phổ khá phổ biến trong xử lý tín hiệu; một họ phương pháp khác là ước lượng tần số đỉnh từ vài bin quanh đỉnh (Jacobsen & Kootsookos 2007: toàn văn không truy cập được trong môi trường này; kiến thức chung, chưa đối chiếu toàn văn). Repo không ước lượng đỉnh ở bước này, chỉ đọc phổ tại vị trí cố định.

## 5. Nguồn: đọc chỗ nào, bài nói gì
**TI, The fundamentals of millimeter wave radar sensors** [`ti_spyy005`]. Đọc: trang 5, mục "Range resolution".

> "The range resolution (dRes) depends only on the bandwidth swept by the chirp" [src:ti_spyy005 p.5]

Giải thích: độ phân giải khoảng cách phụ thuộc băng thông quét, không phụ thuộc số điểm FFT. Vì vậy lưới 1024 cho điểm đọc dày hơn chứ không tách được vật gần nhau hơn. Với B = 3,2 GHz, c/(2B) = 4,68 cm; mỗi bước 1/4 bin = 1,17 cm.

Không có bài nào trong bộ nguồn mở nói về zero-padding hay đọc phổ ở vị trí 1/4 bin (tôi tìm các từ khoá "zero-pad", "interpolat", "sub-bin" trong các text: không có đoạn liên quan trong các bài radar). Mức C: thiết kế của repo.

## 6. Khác biệt giữa bài báo và repo
- Các bài mở (Singh, Yu, Pi-ViMo) lấy một range bin (cực đại biên độ) hoặc vài bin, ở vị trí nguyên. Repo tạo 9 phiên bản đọc phổ ở các vị trí lệch nhau và dùng chúng như các lát cắt khác nhau (huấn luyện: `dbp-subbin-augmented-cnn` thêm 8 reading vào tập huấn luyện, `core/dataset.py` L458-465; suy luận: test-time augmentation cho các mạng 10 s dùng `READINGS_5`).
- Repo không dùng nội suy đỉnh kiểu Jacobsen-Kootsookos ở bước này.

## 7. Chưa xác minh / lưu ý
- Tôi chưa đo tác dụng của các reading ±1/4 lên sai số huyết áp (thuộc phần huấn luyện / đánh giá).
- Bù đáp ứng high-pass tại vị trí lẻ dùng nội suy tuyến tính của bảng độ lợi (xem `step_B_readings.md`): ở bin 3 của reading +3 hệ số là 7,277, so với 8,185 của reading 0.
- Mô tả "đỉnh gần 9,1-9,25" là trung bình 2 s, 12 kênh; chưa kiểm cho từng người hoặc kênh.
