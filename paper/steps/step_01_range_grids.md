# Bước 01 — range-grids (range FFT 512 / 1024 / 2048 điểm)
> Mức chắc chắn tổng thể: B   (range FFT của tín hiệu IF theo fast-time và bỏ thành phần DC trước FFT là kỹ thuật chuẩn, các bài mở đều làm; nhưng việc zero-pad lên 512/1024/2048, giữ bin lẻ làm "lưới" vị trí 1/2, 1/4, 1/8 bin và lấy trung bình 4 loop là thiết kế riêng của repo.)

## 1. Tóm tắt (vào → ra)
- **Vào**: `adc` `(n, 24576)` `int16` (kết quả bước 00).
- **Ra** (một lượt tính cho cả ba, đều `complex64`):
  - `grid512`  `(n, 12, 42)`: bin m của FFT 512 điểm = vị trí m/2 trên lưới 256 bin.
  - `grid1024` `(n, 12, 42)`: bin 2q+1 của FFT 1024 điểm = vị trí (2q+1)/4.
  - `grid2048` `(n, 12, 84)`: bin 2e+1 của FFT 2048 điểm = vị trí (2e+1)/8.
  - 12 = 3 khe TX x 4 RX (thứ tự `TX x 4 + RX`).
- **Con số thật** (chạy `compute_range_grids` trên 2 s đầu `20261105_Bao_lan1`, n = 400): `grid512 (400, 12, 42) complex64`, `grid1024 (400, 12, 42) complex64`, `grid2048 (400, 12, 84) complex64`, mất 0,6 s với 4 thread. Với 60000 frame, ba lưới chiếm `60000 x 12 x (42 + 42 + 84) x 8` byte = 0,97 GB, khớp "about 1 GB of output per 60000 frames" trong `docs/KNOWN_ISSUES.md` mục 6.
- **Lưu ở đâu**: không lưu. Tôi đã liệt kê key của `data/features/20261105_Bao_lan1.npz`: chỉ có `n_frames`, `invalid_frames`, `start_s/<go>`, `maps/...`, `tok10/...`, `tok20/...`. Lưới chỉ là bước trung gian trong lúc tính.

## 2. Bài toán cần giải
Radar FMCW phát chirp tần số tăng tuyến tính. Với vật cách d mét, tín hiệu sau bộ trộn (IF) là một sin có tần số tỉ lệ với d và pha ban đầu `4 pi d / lambda`. Tìm khoảng cách = tìm tần số của sin đó, nên làm FFT theo thời gian nhanh (fast-time, 256 mẫu của một chirp). Mỗi bin FFT là một "range bin"; giá trị **phức** của bin đó, theo thời gian (200 frame/s), có pha thay đổi theo chuyển động nhỏ của lồng ngực. Mọi bước sau của repo (bản đồ phổ, nhịp tim, huyết áp) đọc pha và biên độ của các bin này, nên bước 01 phải giữ **giá trị phức** của từng bin cho từng kênh ảo.

Ba việc cụ thể:

1. **Bỏ DC của mỗi chirp.** Mẫu ADC có offset không đổi (offset ADC, rò TX-RX ở tần số 0). Đo thật (2 s Bao): trị tuyệt đối trung bình của DC mỗi chirp là 44,8, so với độ lệch chuẩn biên độ mẫu 430 (khoảng 10 %). Nếu không bỏ, bin 0 của lưới có giá trị trung bình 89,6 (so với 0,0 khi bỏ), và DC còn lan sang bin 1 (182,4 khi không bỏ, 198,1 khi bỏ). Bin gần DC là vùng ngực 14 cm trở đi cần dùng, nên phải sạch.
2. **Lấy mẫu dày hơn trục khoảng cách.** FFT 256 điểm cho một bin mỗi 4,68 cm. Zero-padding chèn thêm số 0 vào cuối chirp để FFT 512/1024/2048 điểm cho cùng phổ nhưng lấy mẫu dày hơn 2/4/8 lần. Nó **không** tăng độ phân giải (hai vật cách nhau < 4,68 cm vẫn không tách được), chỉ cho thêm các điểm của phổ. Ví dụ đo thật (tín hiệu mô phỏng, một hàm mũ phức ở vị trí 6,25 bin): FFT 256 điểm cho độ lớn 46,1 / 230,5 / 76,8 / 32,9 ở các bin 5/6/7/8 (tối đa lý thuyết 256, mất 0,91 dB); FFT 1024 điểm tìm thấy đỉnh ở đúng 6,25. Ở vị trí 6,5, FFT 256 chỉ còn 0,637 của đỉnh thật (mất 3,92 dB, "scalloping loss"), trong khi lưới 512 trúng đỉnh.
3. **Giảm nhiễu bằng cách lấy trung bình 4 loop.** Một frame gồm 4 loop liên tiếp (mỗi loop 3 chirp TX1, TX3, TX2, cách nhau 3 x 49 us = 147 us). Chuyển động của ngực trong 0,6 ms là không đáng kể so với bước sóng 4,8 mm (suy luận), nên 4 loop đo cùng một vị trí và trung bình phức làm giảm nhiễu nhiệt (suy luận: nếu độc lập, biên độ nhiễu giảm 2 lần).

## 3. Repo làm gì
Hằng số của bước:

```python
# core/preprocessing.py L66-69
    FIRST_BIN = 3                               # readings cover absolute bins 3..20
    N_BINS = 18
    GRID_SIZES = (512, 1024, 2048)              # FFT lengths (zero padding 2x, 4x, 8x)
    GRID_KEEP = (42, 84, 168)                   # leading FFT bins computed per grid
```

`FIRST_BIN = 3`, `N_BINS = 18` (các bin 3..20 dùng về sau). Bước này tính 42 / 84 / 168 bin đầu của mỗi FFT, đủ phủ tới vị trí khoảng 21 trên lưới 256.

Một đoạn 25 frame:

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

Giải thích từng dòng:
- Dòng `x = ...float32.reshape(n, -1)` đổi mảng int16 sang số thực.
- Dòng `c = (x[:, 0::2] + 1j * x[:, 1::2])...`: ghép các số chẵn (I) với số lẻ (Q) thành số phức `c = I + jQ`, rồi tách thành `(n, loop 4, tx 3, rx 4, sample 256)`. Thứ tự mẫu "I0 Q0 I1 Q1" được giữ nguyên "as in the trained system"; `docs/KNOWN_ISSUES.md` mục 1 ghi rằng dữ liệu thật khớp thứ tự hai lane của DCA1000 hơn và chỉ không sửa vì phải huấn luyện lại.
- `c = c - c.mean(-1, keepdims=True)`: trừ trung bình 256 mẫu của từng chirp và từng RX (DC).
- Vòng `for size, keep`: FFT 512/1024/2048 điểm (`n=size` zero-pad chirp 256 mẫu, không dùng cửa sổ), giữ `keep` bin đầu, **trung bình trên trục loop** (`.mean(1)`), chia `FFT_SCALE = 128`, rồi gộp `(tx, rx)` thành 12 kênh.
- Dòng cuối trả `g1024[..., 1::2]` và `g2048[..., 1::2]`: chỉ giữ bin **lẻ** của lưới mịn, vì bin chẵn trùng với vị trí đã có ở lưới thô hơn (xem dưới).

Công thức (ASCII). Với frame n, loop l, khe TX t, RX r, mẫu s (0..255):

    c[n,l,t,r,s]  = x[n, 2*i] + j * x[n, 2*i + 1]                  (i chạy theo thứ tự l, t, r, s)
    c'[n,l,t,r,s] = c[n,l,t,r,s] - (1/256) * sum_s c[n,l,t,r,s]
    X_N[n,l,t,r,k] = sum_{s=0..255} c'[n,l,t,r,s] * exp(-j*2*pi*k*s / N),     N = 512, 1024, 2048
    grid_N[n, 4*t + r, k] = (1/4) * sum_l X_N[n,l,t,r,k] / 128

Vị trí trên lưới 256: bin k của FFT N điểm ứng với `k * 256 / N`, tức `k/2`, `k/4`, `k/8`. Kiểm tra số trên dữ liệu thật: các bin chẵn của FFT 512 bằng FFT 256 điểm thẳng (sai khác lớn nhất 2,3e-13); bin lẻ của FFT 1024 và 2048 bằng phép biến đổi Fourier thời gian rời rạc (DTFT) tính trực tiếp tại vị trí (2q+1)/4 và (2e+1)/8 (sai khác cỡ 1e-11). Bin 0 của `grid512` đúng bằng 0 (do trừ DC): `max |grid512[..., 0]| = 0.0`.

Điều phối ba lưới, chạy đa luồng:

```python
# core/preprocessing.py L164-190
def compute_range_grids(adc, threads: int = 4, chunk: int = 25):
    """adc (n, 24576) int16 (array or memmap) -> (grid512 (n, 12, 42), grid1024 (n, 12, 42), grid2048 (n, 12, 84)) complex64.

    grid512[:, :, m]  = range FFT bin m of the 512-point transform  (256-grid position m / 2)
    grid1024[:, :, q] = bin 2q + 1 of the 1024-point transform      (256-grid position (2q + 1) / 4)
    grid2048[:, :, e] = bin 2e + 1 of the 2048-point transform      (256-grid position (2e + 1) / 8)
    Frames are independent; chunks of `chunk` frames run on a thread pool (numpy's FFT releases the GIL). The result does not
    depend on chunk / threads."""
    n = len(adc)
    grids = (np.empty((n, C.N_CHANNELS, 42), np.complex64), np.empty((n, C.N_CHANNELS, 42), np.complex64),
             np.empty((n, C.N_CHANNELS, 84), np.complex64))

    def run(bounds):
        a, b = bounds
        for dest, part in zip(grids, _range_grids_chunk(adc, a, b)):
            dest[a:b] = part

    jobs = [(a, min(n, a + chunk)) for a in range(0, n, chunk)]
    with stage("range grids", f"{n} frames, {len(jobs)} chunks of {chunk} frames, {threads} threads", adc=adc) as st:
        if threads > 1:
            with ThreadPoolExecutor(threads) as pool:
                list(progress(pool.map(run, jobs), total=len(jobs), desc="range FFT", unit="chunk", leave=False))
        else:
            for job in progress(jobs, desc="range FFT", unit="chunk", leave=False):
                run(job)
        st.out(grid512=grids[0], grid1024=grids[1], grid2048=grids[2])
    return grids
```

`jobs` chia thành khối 25 frame; mỗi khối ghi vào vùng `dest[a:b]` riêng của mảng kết quả, nên thread không dẫm lên nhau và kết quả không phụ thuộc `threads` hay `chunk` ("The result does not depend on chunk / threads"). Lưu ý đầu ra là `complex64`; với NumPy 1.26.4 ở máy này `np.fft.fft` trả `complex128`, rồi bị cắt về `complex64` khi gán vào `dest[a:b]`.

Hàm bọc của bước 01 trong `preprocessing_steps.py` chỉ gọi hàm này và trả `{"grid512", "grid1024", "grid2048"}`.

## 4. Thuật toán gốc và tác dụng
**Range FFT** (còn gọi fast-time FFT). Tín hiệu IF của một chirp là tổng các sin, mỗi sin ứng với một vật phản xạ; FFT phân tách chúng. Giá trị phức tại bin k cho biên độ (độ mạnh phản xạ) và pha (khoảng cách chính xác tới mm). Pha của bin đó theo thời gian là tín hiệu chuyển động ngực.

Tham số trong repo:

| tham số | giá trị | ý nghĩa |
|---|---|---|
| `N_SAMPLES` | 256 | mẫu mỗi chirp, 32 us ở 8 MHz, quét B = 3,2 GHz |
| bin 256 điểm | 4,683 cm | `c / (2 B)`, phân giải khoảng cách |
| `GRID_SIZES` | 512, 1024, 2048 | zero-padding 2x, 4x, 8x |
| `GRID_KEEP` | 42, 84, 168 | số bin đầu giữ lại của mỗi FFT |
| `FFT_SCALE` | 128 | chia sau FFT: một sin phức biên độ A cho đỉnh cỡ 256 A (khi rơi đúng bin), sau khi chia là 2 A. Repo không giải thích hằng số này (suy luận: chỉ để đưa số về cỡ gọn) |
| cửa sổ | không có (chữ nhật) | comment trong code: "no window" |

Zero-padding là **lấy mẫu dày phổ liên tục** của 256 mẫu (DTFT). Vì thế bin chẵn của FFT 1024 chỉ lặp lại bin của FFT 512; chỉ bin lẻ mới là thông tin mới, nên code chỉ giữ bin lẻ. Cái nó cho mà "FFT 256 điểm thường" không cho: một điểm đọc trúng gần đỉnh dù mục tiêu nằm giữa hai bin, và nhiều lần đọc của cùng một chuyển động ở các vị trí lệch nhau (dùng làm "reading", xem `step_B_readings.md`).

## 5. Nguồn: đọc chỗ nào, bài nói gì
**TI, The fundamentals of millimeter wave radar sensors** [`ti_spyy005`]. Đọc: trang 4 (IF, Hình 4-5), trang 5 ("Range resolution").

> "The mixer output signal as a magnitude function of time is a sine wave, since it has a constant frequency." [src:ti_spyy005 p.4]

> "This IF signal consisting of multiple tones must be processed using a Fourier transform in order to separate the different tones." [src:ti_spyy005 p.4]

Giải thích: tín hiệu IF của một vật là sin tần số cố định, nhiều vật cho nhiều tần số, và phải dùng biến đổi Fourier để tách. Đó chính là lý do bước 01 chạy FFT dọc 256 mẫu của mỗi chirp.

> "Each reflected chirp is processed through FFT to detect the range of the object (range-FFT)." [src:ti_spyy005 p.5]

Giải thích: tên "range-FFT" dùng trong repo ("range FFT", "range grids") cùng nghĩa với tên TI.

> "Fourier transform theory states that you can increase the resolution by increasing the length of the IF signal." [src:ti_spyy005 p.5]

> "The range resolution (dRes) depends only on the bandwidth swept by the chirp" [src:ti_spyy005 p.5]

Giải thích: độ phân giải do độ dài tín hiệu IF (tức băng thông quét) quyết định, không do số điểm FFT. Zero-padding 512/1024/2048 của repo vì vậy không làm hai vật gần nhau tách được; nó chỉ lấy mẫu dày. Con số bin 4,683 cm của repo là `c / (2 B)` với B = 3,2 GHz của session.

> "it is still true that the phase of the IF signal responds linearly to a small change in the distance" [src:ti_spyy005 p.4]

Giải thích: chú thích cuối trang của TI nói pha IF đổi tuyến tính theo thay đổi nhỏ của khoảng cách. Đây là lý do giữ giá trị phức tại mỗi bin: pha đọc ra tỉ lệ với chuyển động ngực.

**Pi-ViMo (Zhang et al.)** [`2023_pi_vimo_zhang`]. Đọc: mục 2.1 "RF Fundamentals and Preprocessing", trang 4, ngay sau Công thức (5).

> "Techniques such as DC compensation and clutter removal can be applied to remove the static background before applying range-FFT to fast-time samples." [src:2023_pi_vimo_zhang p.4]

Giải thích: bài này cũng nói bỏ DC trước range-FFT trên mẫu fast-time. Việc bỏ trung bình 256 mẫu mỗi chirp của repo đúng là "DC compensation ... before applying range-FFT to fast-time samples" (bài không nêu công thức cụ thể).

**Singh et al. 2023** [`2023_singh_bp_mmwave_fmcw_sensors`]. Đọc: mục 3 "Radar Measurement", trang 5.

> "We conducted the fast Fourier transform to the time domain data (fast time) with each frame to construct a range-time map" [src:2023_singh_bp_mmwave_fmcw_sensors p.5]

Giải thích: một FFT fast-time cho mỗi frame, tạo bản đồ khoảng cách theo thời gian. Bước 01 làm cùng việc, nhưng giữ cả 12 kênh ảo và 42+ bin.

**Yu et al. 2026** [`2026_yu_scg_cardiac_beamforming_fmcw`]. Đọc: phần phương pháp đề xuất, trang 4.

> "First, a fast-time Fourier transform (FFT) is performed on the IF signals to obtain range-bin data for all eight antennas." [src:2026_yu_scg_cardiac_beamforming_fmcw p.4]

> "To suppress static background interference, the mean value of each range bin is subtracted from itself." [src:2026_yu_scg_cardiac_beamforming_fmcw p.4]

Giải thích: câu đầu đúng với bước 01 (FFT fast-time ra range-bin cho mọi anten). Câu sau là một phép bỏ DC **khác**: bài trừ trung bình theo thời gian chậm (slow-time) của từng range bin để loại nền tĩnh, còn repo trừ trung bình theo fast-time của từng chirp (offset ADC / zero-frequency). Hai phép không thay nhau.

**Ishrak et al.** [`ishrak_dynamic_arctangent`] (EMBC 2023; radar sóng liên tục Doppler, không phải FMCW). Đọc: trang 1, cột phải.

> "This is due to the dc offset caused by clutter, TX-RX leakage, and the nominal distance between the subject and the radar." [src:ishrak_dynamic_arctangent p.1]

Giải thích: bài nói về một loại DC khác, offset trên đường tròn I/Q theo thời gian chậm (do vật tĩnh, rò TX-RX, khoảng cách danh định). Bước 01 không xử lý loại này; nó được xử lý sau khi tách pha (tâm đường tròn, xem tài liệu bước 10 / 11). Ghi ở đây để không nhầm hai loại DC.

**TI IWR6843 datasheet** [`ti_iwr6843_ds`]. Đọc: trang 32, bảng "Receiver".

> "IF bandwidth(2) 10 MHz" [src:ti_iwr6843_ds p.32]

Giải thích: băng thông IF tối đa 10 MHz. Cấu hình session lấy mẫu 8 MHz phức, bin 256 điểm cách nhau 8e6 / 256 = 31,25 kHz tần số IF, tương ứng 4,68 cm.

**Jacobsen & Kootsookos 2007** (nội suy đỉnh FFT): toàn văn không truy cập được trong môi trường này. Kiến thức chung, chưa đối chiếu toàn văn: bài mô tả ước lượng tần số của đỉnh FFT từ ba bin quanh đỉnh. Repo không dùng ước lượng đó trong bước 01; phép sub-bin của repo là đọc trực tiếp phổ ở các vị trí k + offset.

## 6. Khác biệt giữa bài báo và repo
- Các bài mở (Singh, Yu) chọn **một** range bin có biên độ lớn nhất rồi lấy pha. Repo giữ 18 bin (3..20) x 12 kênh và để các bước sau tự chọn "chest bin".
- Bỏ DC: Yu trừ trung bình theo slow-time mỗi range bin; repo trừ trung bình fast-time mỗi chirp. Repo không trừ nền tĩnh ở bước này (bước sau xử lý bằng cách trừ trung bình cửa sổ).
- Zero-padding 2x/4x/8x và tạo "reading" từ bin lẻ không có trong các bài mở. Đây là thiết kế của repo; vai trò của nó (tăng cường dữ liệu khi huấn luyện, test-time augmentation) thấy ở `core/recipes.py` L52-56 và `core/dataset.py` L458-465.
- Không dùng cửa sổ (Hann, ...) trước FFT, khác với bản mô tả nhiều tài liệu radar; hệ quả (rò phổ, sidelobe) không được đánh giá trong repo.
- Trung bình 4 loop không được mô tả trong các bài mở (tôi không tìm thấy đoạn nào nói về việc trung bình nhiều chirp trong một frame).

## 7. Chưa xác minh / lưu ý
- Giá trị 128 của `FFT_SCALE` là hằng số, không có tài liệu trong repo.
- Chọn bin lẻ (bỏ bin chẵn) chỉ đúng nếu bin chẵn thực sự lặp lại lưới thô hơn. Tôi đã kiểm tra số cho bin chẵn của 512 so với 256 điểm; các bin chẵn của 1024/2048 là bin của lưới 512/1024 theo đại số (suy luận), chưa đối chiếu từng bin.
- Mô tả "bin 2-3 và 17-19 là các đỉnh mạnh" (độ lớn trung bình `grid512` ở các bin 2 và 3 là 343,1 và 333,7; bin 18 là 258,7; 2 s đo thật của Bao) gợi ý rò TX-RX / vật gần ở khoảng 5-7 cm và người ở khoảng 40-44 cm; đó là suy luận, tôi chưa đối chiếu với khoảng cách đo thật.
- Thứ tự I/Q và lane của DCA1000: xem `docs/KNOWN_ISSUES.md` mục 1; chưa xác minh được ở đây.
