# Bước 04 — fine-grids-eighth (lưới 2048 điểm, các vị trí 1/8 và 3/8 bin)
> Mức chắc chắn tổng thể: C   (cùng cơ chế zero-padded FFT như bước 03, chỉ mịn hơn; việc dùng bin lẻ của FFT 2048 điểm làm 4 reading +4, -4, +5, -5 là thiết kế của repo. Jacobsen & Kootsookos 2007 không có toàn văn.)

## 1. Tóm tắt (vào → ra)
- **Vào**: `adc` `(n, 24576)` `int16`, hoặc `grids` là dict đầu ra của bước 01.
- **Ra**: `grid2048` `(n, 12, 84)` `complex64`: bin `2e + 1` của FFT 2048 điểm, vị trí `(2e + 1) / 8` trên lưới 256 bin (e = 0..83: 0,125; 0,375; 0,625; ...; 20,875).
- **Con số thật**: 2 s đầu của `20261105_Bao_lan1`: `grid2048 (400, 12, 84) complex64`.
- **Lưu ở đâu**: không lưu.
- Dùng cho bốn reading: **+4** (+1/8), **-4** (-1/8), **+5** (+3/8), **-5** (-3/8).
- Như bước 03: nếu có `grids` thì chỉ chuyển tiếp mảng; chỉ có `adc` thì chạy lại lượt FFT của bước 01.

## 2. Bài toán cần giải
Mục đích như bước 03, thêm các vị trí lấy mẫu giữa. Với cả bốn lưới (256 gốc, 512, 1024, 2048), một bin 4,683 cm được đọc ở 8 vị trí cách nhau 1/8 bin (0,585 cm). Tập chín reading của repo là chín offset cách đều nhau:

| id | -1 | -5 | -3 | -4 | 0 | +4 | +3 | +5 | +1 |
|---|---|---|---|---|---|---|---|---|---|
| offset (bin) | -1/2 | -3/8 | -1/4 | -1/8 | 0 | +1/8 | +1/4 | +3/8 | +1/2 |
| lưới | 512 | 2048 | 1024 | 2048 | 512 | 2048 | 1024 | 2048 | 512 |

(bảng lấy từ `READING_OFFSET_BINS` trong `core/recipes.py` L55 và `_reading_columns`; các offset ±1/2 là vị trí giữa hai bin, nên thực chất offset +1/2 của bin k trùng với -1/2 của bin k+1).

Đo thật (2 s Bao, trung bình độ lớn trên thời gian và 12 kênh, không bù high-pass), các vị trí 1/8 lẻ quanh đỉnh của người:

| vị trí (bin 256) | 8,125 | 8,375 | 8,625 | 8,875 | 9,125 | 9,375 | 9,625 | 9,875 |
|---|---|---|---|---|---|---|---|---|
| độ lớn | 70,6 | 115,3 | 185,6 | 241,7 | 267,3 | 259,6 | 227,5 | 188,2 |

Cùng bản đồ ở bước 03 (vị trí 1/4: 8,75 là 216,8; 9,25 là 267,4). Cực đại ghi nhận được là khoảng 267,4 ở vị trí 9,25, trong khi vị trí nguyên gần nhất (9,0) cho 258,7. Điểm đo tại vị trí 1/8 vì thế cho thêm các lát cắt của cùng một cấu trúc, mỗi lát có biên độ và pha hơi khác.

Nếu bỏ bước 04 thì mất các reading ±4 và ±5; các mạng DBP dùng cả 9 reading (`DBP_CHECK_READINGS = READING_IDS`), nên chúng sẽ mất dữ liệu đầu vào ở các reading này.

## 3. Repo làm gì
Dòng tạo lưới 2048 là dòng cuối của vòng FFT:

```python
# core/preprocessing.py L156-161
    for size, keep in zip(C.GRID_SIZES, C.GRID_KEEP):
        # zero-padded FFT, no window, first `keep` bins, mean over the 4 loops, scale -> (n, tx, rx, keep)
        spectrum = np.fft.fft(c, n=size, axis=-1)[..., :keep].mean(1) / C.FFT_SCALE
        out.append(spectrum.reshape(n, C.N_CHANNELS, keep))
    g512, g1024, g2048 = out
    return g512, g1024[..., 1::2], g2048[..., 1::2]               # odd bins of the finer grids (half-/quarter-bin positions)
```

`g2048[..., 1::2]` giữ cột lẻ của 168 bin đầu (`GRID_KEEP[2] = 168`), tức 84 cột. Về vị trí, bin j của FFT 2048 là `j / 8`. Bin `j ≡ 0 (mod 4)` trùng lưới 512, `j ≡ 2 (mod 4)` trùng bin lẻ của lưới 1024; chỉ bin lẻ là mới, và có bốn dạng `j mod 8 = 1, 3, 5, 7` ứng với `k + 1/8, k + 3/8, k + 5/8, k + 7/8`.

Hàm bọc của bước:

```python
# core/preprocessing_steps.py L266-276
def step_04_fine_grids_eighth(adc=None, grids=None, threads=4, chunk=25):
    """Step 04 fine-grids-eighth: ADC -> 2048-point grid (eighth-bin readings +4, -4, +5, -5).

    Maths: as step 01 with a 2048-point FFT, odd bins 2e + 1 (256-grid position (2e + 1) / 8).
    INPUTS   adc (n, 24576) int16, OR grids = the output dict of step 01 (then the array is handed on).
    OUTPUTS  grid2048 (n, 12, 84) complex64
    RECOMPUTATION: as step 03 (one pass makes all three grids).
    Calls    preprocessing.compute_range_grids.   Research cache: runs_5min/newn7/cache_e."""
    if grids is not None:
        return {"grid2048": grids["grid2048"]}
    return {"grid2048": step_01_range_grids(adc, threads, chunk)["grid2048"]}
```

Các reading đọc lưới này (`_reading_columns`, phần cuối):

```python
# core/preprocessing.py L216-218
    eighth_offset = {4: 1, -4: -1, 5: 3, -5: -3}[reading_id]       # 2048 grid: (2e + 1) / 8 = k + offset / 8
    e = {1: 4 * k, -1: 4 * k - 1, 3: 4 * k + 1, -3: 4 * k - 2}[eighth_offset]
    return 2, np.clip(e, 0, 83)
```

Ánh xạ cột `e` theo `eighth_offset` (đơn vị 1/8 bin):

| reading | `eighth_offset` | cột `e` | vị trí `(2e + 1) / 8` |
|---|---|---|---|
| +4 | +1 | `4k` | `k + 1/8` |
| -4 | -1 | `4k - 1` | `k - 1/8` |
| +5 | +3 | `4k + 1` | `k + 3/8` |
| -5 | -3 | `4k - 2` | `k - 3/8` |

Tôi in thật các cột cho bin 3.. và vị trí tương ứng: `+4`: cột 12, 16, 20, ... (3,125; 4,125; ...); `-4`: 11, 15, 19, ... (2,875; 3,875; ...); `+5`: 13, 17, 21, ... (3,375; 4,375; ...); `-5`: 10, 14, 18, ... (2,625; 3,625; ...). `np.clip(e, 0, 83)` giữ cột trong 0..83 (chỉ chạm tới ở k = 0, vùng không dùng).

Công thức: `grid2048[n, ch, e] = FFT_2048(c')[2e + 1] / 128` (trung bình 4 loop). Tôi kiểm tra số: bin lẻ của FFT 2048 điểm bằng DTFT tại `(2e + 1)/8` (sai khác cỡ 1e-11).

## 4. Thuật toán gốc và tác dụng
Như bước 03: zero-padding để lấy mẫu dày DTFT của chirp 256 mẫu; ở đây dày 8 lần. Tham số: `GRID_SIZES[2] = 2048`, `GRID_KEEP[2] = 168`, `READING_OFFSET_BINS` cho +-4 và +-5 là +-0,125 và +-0,375 (`recipes.py` L55). Không có thông tin mới ngoài các mẫu ADC; độ phân giải vẫn 4,68 cm. Cái nó cho mà cách đơn giản hơn không cho: các điểm đọc cách nhau 0,585 cm của cùng một phổ và đủ để tạo chín reading đều nhau trên một bin.

Chi phí: FFT 2048 điểm trên mỗi chirp là tốn nhất trong ba lưới (suy luận: số phép tính tăng theo N log N; tôi không đo riêng).

## 5. Nguồn: đọc chỗ nào, bài nói gì
Như bước 03; không nguồn nào trong bộ nguồn mở nói về zero-padding hay vị trí 1/8 bin.

**TI, The fundamentals of millimeter wave radar sensors** [`ti_spyy005`]. Đọc: trang 5, mục "Range resolution".

> "Fourier transform theory states that you can increase the resolution by increasing the length of the IF signal." [src:ti_spyy005 p.5]

Giải thích: để tăng độ phân giải phải tăng độ dài tín hiệu IF (tức tăng băng thông quét), không phải đệm 0. Lưới 2048 điểm của repo làm dày điểm lấy mẫu phổ, không làm tăng độ phân giải; nó là một cách đọc, không phải một cảm biến chính xác hơn.

**Jacobsen & Kootsookos 2007**: toàn văn không truy cập được trong môi trường này. Kiến thức chung, chưa đối chiếu toàn văn: họ bài nội suy đỉnh FFT từ ba bin quanh đỉnh để ước lượng tần số mà không cần zero-padding quá nhiều. Repo chọn hướng khác ở bước này: lấy mẫu dày phổ rồi coi mỗi vị trí là một reading riêng.

Mức C cho bước này: không tìm thấy đoạn trong bài nói trực tiếp điều này.

## 6. Khác biệt giữa bài báo và repo
- Các bài mở dùng một range bin nguyên cho mỗi lần đo; repo chuẩn bị 9 vị trí đọc.
- Mức mịn 1/8 bin là lựa chọn của repo. Code ghi chú rõ rằng các phiên bản mịn hơn (1/16 bin, 16 sub-bin) đã bị loại ("Not ported (deployed path never reaches it) ... the 16-sub-bin and 1/16-bin readings", `core/preprocessing.py` L27-29).

## 7. Chưa xác minh / lưu ý
- Tôi chưa kiểm tra các reading ±4, ±5 có cải thiện sai số huyết áp hay không (thuộc phần huấn luyện).
- Bin chẵn 4m và 4m+2 của FFT 2048 trùng lưới 512 / 1024 theo đại số (bin `2m'` của FFT 2N điểm bằng bin `m'` của FFT N điểm vì cùng DTFT tại `m' / N`); tôi đã kiểm chứng số trực tiếp chỉ cho 512 so với 256 điểm (sai khác 2,3e-13) và cho các bin lẻ so với DTFT, không so từng bin chẵn của 2048.
- Bảng "đo thật" ở mục 2 là trung bình 2 s đầu của một session (Bao), chỉ để minh hoạ.
