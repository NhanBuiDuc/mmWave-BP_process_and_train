# Bước 02 — loop-grids (lưới range FFT 512 điểm, giữ riêng 4 loop)
> Mức chắc chắn tổng thể: C   (cùng phép range FFT như bước 01 nhưng không lấy trung bình; mục đích là tăng cường dữ liệu "single-loop" khi huấn luyện, thiết kế riêng của repo. Không bài nào trong bộ nguồn mở làm việc này.)

## 1. Tóm tắt (vào → ra)
- **Vào**: `adc` `(n, 24576)` `int16`.
- **Ra**: `grid_loops` `(n, 4, 12, 42)` `complex64`: lưới 512 điểm của từng trong 4 loop (không trung bình), 12 kênh ảo, 42 bin đầu.
- **Con số thật** (2 s đầu của `20261105_Bao_lan1`, n = 400): `grid_loops (400, 4, 12, 42) complex64`. Trung bình trên trục loop khớp với `grid512` của bước 01 (sai khác lớn nhất 6,8e-05, chỉ là làm tròn `complex64`).
- **Lưu ở đâu**: bản thân `grid_loops` không lưu. Kết quả cuối cùng dùng nó, các token một-loop của bước 21, nằm ở file riêng `data/features/loops_<recording>.npz` với một key `loop10/W`. Tôi kiểm tra `loops_20261105_Bao_lan1.npz`: `loop10/W (146, 24, 4, 33, 2, 64) float16`. File đặc trưng chính `<recording>.npz` không chứa lưới loop.
- Chỉ bước 21 dùng đầu ra này (`PREPROCESSING_23_STEPS.md`, bảng 02).

## 2. Bài toán cần giải
Mỗi frame gồm 4 loop; mỗi loop gồm 3 chirp, mỗi chirp của một khe TX. Bước 01 lấy trung bình phức 4 loop để giảm nhiễu. Nhưng khi huấn luyện mạng beat transformer 10 s cho huyết áp tâm thu (SBP), repo muốn mạng thấy cả những mẫu **nhiễu hơn**: cùng nhịp tim, cùng thời điểm, cùng khối bin, nhưng dạng sóng lấy từ **một** loop thay vì trung bình. Muốn vậy phải có lưới của từng loop; bước 02 tạo nó (`loop_features.py` docstring: "The 10-s SBP beat network is trained with probability 0.5 on a 'single-loop' version of each draw").

Nếu bỏ bước này thì không có `loop10/W`; mạng SBP beat 10 s không huấn luyện được với `laug` (augmentation theo loop). Triển khai (predict.py) không dùng: "the deployed prediction does not use it" (`PREPROCESSING_23_STEPS.md`, bước 21).

Cảm giác về độ lớn nhiễu (đo thật, 2 s Bao, kênh 0): độ lệch RMS của một loop so với trung bình 4 loop, chia cho biên độ trung bình của bin: 0,007 ở bin 18 (khoảng 42 cm, vùng có người), 0,025 ở bin 6 và 0,027 ở bin 12 (kênh 0). Giá trị theo kênh và bin biến động từ 0,005 đến 0,058 trong các bin tôi in (bin 6, 12, 18, 19; 6 kênh đầu). Sự lệch này gồm nhiễu và chênh lệch thật giữa các thời điểm của loop (không tách riêng được).

## 3. Repo làm gì
```python
# core/loop_features.py L44-60
    n = len(adc)
    out = np.empty((n, C.N_LOOPS, C.N_CHANNELS, 42), np.complex64)

    def run(bounds):
        a, b = bounds
        x = np.asarray(adc[a:b], dtype=np.float32).reshape(b - a, -1)
        c = (x[:, 0::2] + 1j * x[:, 1::2]).reshape(b - a, C.N_LOOPS, C.N_TX, C.N_RX, C.N_SAMPLES)       # (n, loop, tx, rx, sample)
        c = c - c.mean(-1, keepdims=True)
        spectrum = np.fft.fft(c, n=512, axis=-1)[..., :42] / C.FFT_SCALE                                 # (n, loop, tx, rx, 42)
        out[a:b] = spectrum.reshape(b - a, C.N_LOOPS, C.N_CHANNELS, 42)

    jobs = [(a, min(n, a + chunk)) for a in range(0, n, chunk)]
    with stage("loop range grids", f"{n} frames, {len(jobs)} chunks, 4 loops kept", adc=adc) as st:
        with ThreadPoolExecutor(threads) as pool:
            list(progress(pool.map(run, jobs), total=len(jobs), desc="loop range FFT", unit="chunk", leave=False))
        st.out(grid_loops=out)
    return out
```

Khác duy nhất so với bước 01 (`preprocessing._range_grids_chunk`):
- chỉ một kích thước FFT, `n=512`, và `[..., :42]`, không cắt bin lẻ;
- **không** có `.mean(1)` trên trục loop; trục loop được giữ nguyên: `reshape(b - a, C.N_LOOPS, C.N_CHANNELS, 42)`.

Công thức: `grid_loops[n, l, 4t + r, k] = (sum_s c'[n,l,t,r,s] exp(-j 2 pi k s / 512)) / 128`, với `c'` đã trừ DC mỗi chirp (xem bước 01). Trung bình trên `l` cho lại `grid512`.

Hàm bọc của bước (`preprocessing_steps.py`):

```python
# core/preprocessing_steps.py L242-249
def step_02_loop_grids(adc, threads=4, chunk=25):
    """Step 02 loop-grids: ADC -> 512-point range grid with the 4 chirp loops kept apart (not averaged).

    Maths: as step 01 for the 512-point grid, without the mean over the loops.  Only used by step 21 (training augmentation).
    INPUTS   adc: (n, 24576) int16.
    OUTPUTS  grid_loops (n, 4 loops, 12, 42) complex64
    Calls    loop_features.compute_loop_range_grids.   Research cache: runs_5min/chan/cache/adc512L."""
    return {"grid_loops": lf.compute_loop_range_grids(adc, threads, chunk)}
```

Các token một-loop được dựng từ lưới này như sau (bước 21; chỉ trích phần đầu để nối với bước 02):

```python
# core/loop_features.py L63-65
def loop_readings(grid_loops: np.ndarray, reading_id: int = 0) -> list:
    """One reading (n, 12, 18) per loop from the loop grid (n, 4, 12, 42): HPF compensated, absolute bins 3..20 (invalid frames NOT filled)."""
    return [pre.read_reading((np.ascontiguousarray(grid_loops[:, loop]), None, None), reading_id) for loop in range(grid_loops.shape[1])]
```

`loop_readings` gọi lại `read_reading` của `preprocessing.py` cho từng loop, tức đọc các bin 3..20 và bù đáp ứng high-pass IF (xem `step_B_readings.md`). Tôi kiểm tra: trung bình 4 "reading" theo loop bằng reading 0 chuẩn, sai khác lớn nhất 2,5e-4 (làm tròn `complex64`).

## 4. Thuật toán gốc và tác dụng
Thuật toán là range FFT (bước 01); cái mới là **không** lấy trung bình trên loop. Tham số:

| tham số | giá trị | ý nghĩa |
|---|---|---|
| `N_LOOPS` | 4 | số loop trong một frame |
| khoảng cách giữa hai loop | 147 us | 3 chirp x (idle 10 us + ramp 39 us) = 3 x 49 us, theo `config_used.cfg` của session |
| FFT | 512 điểm | chỉ lưới thô, không có lưới mịn của loop |

Điều nó cho mà cách đơn giản hơn (dùng một loop có sẵn) không cho: đủ 4 lưới độc lập để mạng, mỗi lần lấy mẫu huấn luyện, chọn ngẫu nhiên một loop. Về nguyên lý, tăng cường dữ liệu bằng nhiễu thật của phần cứng (suy luận).

## 5. Nguồn: đọc chỗ nào, bài nói gì
Không tìm thấy đoạn trong bài nói trực tiếp điều này: không bài nào trong bộ nguồn mở tách các chirp liên tiếp của cùng một khe TX để làm augmentation. Mức C.

Những gì nguồn mở xác nhận được là tiền đề kỹ thuật:

**TI, The fundamentals of millimeter wave radar sensors** [`ti_spyy005`]. Đọc: trang 5, đoạn "Velocity measurement with two chirps".

> "The range-FFT corresponding to each chirp will have peaks in the same location, but with a different phase." [src:ti_spyy005 p.5]

Giải thích: các chirp liên tiếp của cùng một vật cho đỉnh range-FFT ở cùng vị trí, chỉ khác pha (do vật chuyển động trong khoảng giữa hai chirp). Với ngực, khoảng giữa các loop chỉ 147 us, nên pha khác nhau rất ít, và đó là lý do bước 01 cộng phức 4 loop mà không cần hiệu chỉnh pha (suy luận). Bước 02 giữ phần khác nhau đó (nhiễu và chuyển động rất nhỏ) lại để làm augmentation.

## 6. Khác biệt giữa bài báo và repo
- Bài mở không dùng nhiều chirp cùng TX trong một frame để làm augmentation; repo dùng cho riêng mạng SBP beat 10 s và chỉ khi huấn luyện.
- Chỉ lưới 512 có phiên bản theo loop; các lưới mịn 1024/2048 không có.

## 7. Chưa xác minh / lưu ý
- Tôi chưa kiểm tra tác dụng của `laug` lên độ chính xác (thuộc phần huấn luyện).
- Nhận xét "chuyển động trong 147 us là nhỏ" là suy luận từ bước sóng khoảng 4,8 mm (`config_used.cfg`: bắt đầu 60 GHz, độ dốc 100,02 MHz/us, ADC bắt đầu 6 us) và chuyển động ngực cỡ mm/giây, chưa đo.
- Memory: một lưới loop chiếm `n x 4 x 12 x 42 x 8` byte, 60000 frame là 0,97 GB (bằng ba lưới của bước 01).
