# Bước 11 — beat-tokens (`step_11_beat_tokens`)
> Mức chắc chắn tổng thể: C (thiết kế riêng của repo; các khối con cùng bài toán với bài mở: Hilbert envelope + tìm đỉnh để định vị nhịp, tự tương quan để chọn kênh tuần hoàn, xem mục 5)

## 1. Tóm tắt (vào → ra)

- **Đầu vào**: `grid512` (n, 12, 42) complex64, `invalid` (n,) bool, `duration_s` (None = bố cục huấn luyện, cả bước radar 5 phút), `threads` (4). Từ `grid512` lấy 3 reading thô `go in {0, -1, +1}` mỗi cái `(n, 12, 18)` complex64 (range bin 3..20), chưa lấp frame lỗi.
- **Đầu ra**: `tok10[go]` (cửa sổ 10 s) và `tok20[go]` (cửa sổ 20 s; chỉ khi `duration_s >= 20` hoặc ở chế độ huấn luyện); mỗi cái là một dict xếp chồng theo cửa sổ. Với file thật `data/features/20261105_Bao_lan1.npz` (reading 0, chế độ huấn luyện, đã chạy `np.load` để in shape):

| key (trong npz: `tok10/0/<key>`) | shape thật tok10 | shape thật tok20 | dtype | ý nghĩa |
|---|---|---|---|---|
| `W` | (146, 24, 48, 2, 64) | (141, 48, 48, 2, 64) | float16 | sóng từng nhịp: (cửa sổ, slot nhịp K, kênh = 3 TX x 16 bin, băng, mẫu) |
| `m` | (146, 24) | (141, 48) | bool | slot có nhịp thật (False = đệm) |
| `tk` | (146, 24) | (141, 48) | float32 | thời điểm nhịp / độ dài cửa sổ (0..1) |
| `rr` | (146, 24) | (141, 48) | float32 | khoảng RR chuẩn hóa `(t_k - t_{k-1}) / T` |
| `T` | (146,) | (141,) | float64 | chu kỳ nhịp (s) |
| `ci` | (146,) | (141,) | int64 | chỉ số chest trong S (0..15) |
| `cf` | (146,) | (141,) | float64 | bin tuyệt đối phân số của chest |
| `seg` | (146, 3) | (141, 3) | float64 | `[T, q, số nhịp trọn vẹn]` |
| `per` | (146, 3, 16, 2) | (141, 3, 16, 2) | float32 | độ tuần hoàn (chẩn đoán) |
| `bpl` | (146, 3, 16, 4) | (141, 3, 16, 4) | float32 | log10 công suất 4 băng trên S |
| `cbins` | (146, 5) | (141, 5) | int64 | 5 bin (chỉ số trong S) đã điều khiển phép tìm chu kỳ |
| `start` | (146,) | (141,) | float64 | thời điểm bắt đầu cửa sổ (s) |

Các reading -1 và +1 cho `W` shape `(30, 24, 48, 2, 64)` (cửa sổ cách nhau 10 s). Chế độ đo 20 s (triển khai thật) cho `tok10 W (2, 24, 48, 2, 64)` và `tok20 W (1, 48, 48, 2, 64)` (theo `docs/dev_notes/PREPROCESSING_23_STEPS.md`). Các reading tinh (+-3, +-4, +-5) có token ở bước 18 (cùng hàm).

- **Nhớ**: bước 10 mặc định không chạy riêng; bước 11 tự tính lại `ph`, `env`, `bpl` bên trong `compute_beat_tokens` (xem file `step_10_beat_raw_windows.md`). Vì thế bước 11 là nơi việc nặng thật sự xảy ra.

## 2. Bài toán cần giải

Mục tiêu cuối của repo là ước lượng huyết áp (SBP/DBP) từ radar. Mạng "beat" không đọc cả chuỗi 10-20 s mà đọc **từng nhịp tim một**: mỗi nhịp là một dạng sóng ngắn (vài trăm ms) của dịch chuyển ngực và của rung động (SCG envelope); hình dạng sóng và khoảng RR giữa các nhịp mang thông tin về huyết động (đây là lý do các bài PTT/BP dùng điểm đặc trưng như AO của SCG làm mốc thời gian; xem Zhu et al. ở mục 5). Muốn có "mỗi nhịp một token" phải trả lời lần lượt:

1. **Ở đâu trong không gian?** Ngực nằm ở range bin nào (ngực dịch chuyển thở mạnh nhất)? Bin nào có tín hiệu tim tốt nhất? -> chọn "beat chest" và "bin ứng viên tim" từ công suất băng tần.
2. **Khi nào?** Thời điểm của từng nhịp trong cửa sổ và chu kỳ trung bình `T` -> phân đoạn "P" bằng tự tương quan + envelope SCG.
3. **Cắt thế nào?** Mỗi nhịp thành một đoạn dài đúng 1 chu kỳ, chuẩn hóa về 64 mẫu để mạng xử lý mọi nhịp (nhanh/chậm) giống nhau.

Nếu bỏ bước này, mạng beat chỉ còn sóng 10-20 s liên tục mà không biết nhịp nằm ở đâu; nếu phát hiện nhịp sai (đỉnh giả do nhiễu cử động, hoặc chọn nhầm bội của chu kỳ) thì token chứa dạng sóng của "nửa nhịp" hoặc "hai nhịp" và mạng học nhiễu.

Ví dụ thật (cửa sổ đầu của reading 0, `tok10/0`): `T = 0.577 s`, 16 nhịp, 16 slot thật trong 24, 8 slot đệm toàn 0; các nhịp ở 0.64 s, 1.34 s, 1.76 s, ... 9.46 s (khoảng cách 0.70, 0.42, 0.67, 0.49, ... s). Với các cửa sổ kế tiếp `T` là 0.83, 0.83, 1.16, 0.80, 0.86 s (chu kỳ ước lượng thay đổi rất nhiều giữa các cửa sổ; trong file này không có tín hiệu tham chiếu để biết cái nào đúng, nên chưa kết luận). Trên 146 cửa sổ: `T` min / median / max = 0.412 / 0.820 / 1.235 s (median 73 nhịp/phút); số nhịp thật mỗi cửa sổ 10 s: min 7, trung bình 12.0, max 23.

## 3. Repo làm gì

### 3.1 Điều phối: cửa sổ, luồng và `compute_beat_tokens`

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

`step_11_beat_tokens` chỉ gọi `_token_pass` (L173-183): lấy `raw = _raw_readings(...)` (3 reading thô), rồi với mỗi độ dài cửa sổ (10 s -> khóa `tok10`, 20 s -> `tok20`) gọi `fe.compute_token_windows` với danh sách frame bắt đầu của từng reading. `compute_token_windows` chạy từng cửa sổ độc lập trên thread pool:

```python
# core/feature_extraction.py L462-467
    frames = window_s * FRAME_RATE_HZ
    jobs = [(go, a) for go in starts for a in starts[go]]

    def one(job):
        go, a = job
        return compute_beat_tokens(raw_readings[go][a:a + frames], invalid[a:a + frames], window_s)
```

(`num_threads=4` mặc định; kết quả không phụ thuộc số luồng vì các cửa sổ không chia sẻ trạng thái.) Hàm `one` gọi `compute_beat_tokens` cho một cửa sổ của một reading; các dict của cùng một reading được xếp chồng bằng `stack_token_windows` (L835) và thêm khóa `start`.

Các hằng số liên quan:

```python
# core/feature_extraction.py L135-140
SEARCH_FIRST_BIN, SEARCH_LAST_BIN = 4, 19                        # S = 4..19 (legacy beatsel_rb S0, S1)
N_SEARCH_BINS = SEARCH_LAST_BIN - SEARCH_FIRST_BIN + 1           # 16 (legacy NS_BIN)
SEARCH_OFFSET_IN_WINDOW = SEARCH_FIRST_BIN - FIRST_BIN           # 1: S starts one bin after the first window bin (legacy `off`)
BLOCK_BINS = 11                          # bins per token block (legacy NBLK)
N_BEAT_SAMPLES = 64                      # samples per beat token
BEAT_SLOTS = {10: 24, 20: 48, 30: 72}    # token slots K per window length in seconds (legacy final_v8._KD)
```

- Vùng tìm kiếm S = range bin tuyệt đối 4..19 (16 bin); cửa sổ chứa bin 3..20 (18 bin) nên S bắt đầu sau bin đầu 1 vị trí (`SEARCH_OFFSET_IN_WINDOW = 1`). Theo tài liệu 23 bước một bin = 4.683 cm, nên S phủ khoảng 19 cm .. 89 cm kể từ radar (bin x 4.683 cm; số lấy từ tài liệu, tôi không kiểm lại).
- `N_BEAT_SAMPLES = 64`: mỗi nhịp có 64 mẫu.
- `BEAT_SLOTS = {10: 24, 20: 48, 30: 72}`: số slot nhịp K. Lý do chọn 24/48: chu kỳ nhỏ nhất mà phép tìm chu kỳ cho phép là 0.4 s (xem `LAG_RANGE` ở dưới), nên một cửa sổ 10 s chứa tối đa khoảng 25 nhịp; 24 slot đủ cho hầu hết (suy luận, code không nói). Trên dữ liệu thật max là 23 nhịp trong 146 cửa sổ 10 s, không cửa sổ nào đầy 24.

```python
# core/feature_extraction.py L820-830
    ph, env = displacement_and_envelope(window, invalid)
    bpl = band_powers(window, invalid)
    s = slice(SEARCH_OFFSET_IN_WINDOW, SEARCH_OFFSET_IN_WINDOW + N_SEARCH_BINS)
    ph, env, bpl = ph[:, s], env[:, s], bpl[:, s]
    chest_index, chest_frac = beat_chest(bpl)
    beat_times, info = segment_beats(ph, env, segmentation_candidate_bins(bpl))
    period = info["T"]
    waves, mask, beat_time, rr, n_beats = beat_waves(ph, env, beat_times, period, BEAT_SLOTS[window_s])
    per = periodicity(ph, env, period)
    return dict(W=waves.astype(np.float16), m=mask, tk=beat_time / window_s, rr=rr, T=period, seg=[period, info["q"], n_beats],
                ci=chest_index, cf=chest_frac, per=per, bpl=bpl, cbins=(info["cbins"] + [-1] * 5)[:5])
```

Đây là phần thân của `compute_beat_tokens` (L805-830, docstring ở L806-819). Chuỗi xử lý:
1. L820-821: `ph, env = displacement_and_envelope(window, invalid)` và `bpl = band_powers(window, invalid)` (đúng các hàm của bước 10; shape `(3, 18, n/2)`, `(3, 18, n/2)`, `(3, 18, 4)`).
2. L822-823: cắt trục bin bằng `slice(1, 17)` -> chỉ giữ S (16 bin): `ph, env (3, 16, n/2)`, `bpl (3, 16, 4)`.
3. L824: `beat_chest(bpl)` -> chest.
4. L825-826: `segmentation_candidate_bins(bpl)` rồi `segment_beats(...)` -> `beat_times`, `info`, chu kỳ `T`.
5. L827: `beat_waves(...)` -> token.
6. L828-830: `periodicity` (chẩn đoán) và gói kết quả; `tk = beat_time / window_s`, `seg = [T, q, n_beats]`, `cbins` đệm bằng -1 đến 5 phần tử, `W` ép về float16 (cùng dtype với cache huấn luyện).

### 3.2 Beat chest: argmax công suất thở trung bình TX trên S

```python
# core/feature_extraction.py L657-663
    r = np.log10(np.mean(10.0 ** bpl_search[..., BREATHING_BAND].astype(np.float64), 0))        # (16,)
    j = int(np.argmax(r))
    offset = 0.0
    if 0 < j < len(r) - 1:
        den = r[j - 1] - 2 * r[j] + r[j + 1]
        offset = float(np.clip(0.5 * (r[j - 1] - r[j + 1]) / den, -0.5, 0.5)) if abs(den) > 1e-9 else 0.0
    return j, SEARCH_FIRST_BIN + j + offset
```

- `bpl_search` có shape `(3, 16, 4)`; `[..., BREATHING_BAND]` lấy băng 0 (0.1-0.6 Hz) -> `(3, 16)`.
- `10.0 ** ...` đổi log10 về công suất tuyến tính, `np.mean(..., 0)` trung bình 3 TX, rồi `np.log10` -> `r(b)`, shape `(16,)`.
- `j = argmax r`: bin có chuyển động thở mạnh nhất trong S là bin ngực, vì thở làm thành ngực dịch chuyển lớn nhất (suy luận vật lý).
- L659-662: nếu `j` không nằm ở rìa S thì tinh chỉnh dưới-bin bằng đỉnh parabol qua ba điểm `r[j-1], r[j], r[j+1]`: `offset = 0.5 * (r[j-1] - r[j+1]) / (r[j-1] - 2 r[j] + r[j+1])`, kẹp vào `[-0.5, 0.5]`.
- Trả về `(j, 4 + j + offset)`: `ci` (chỉ số trong S) và `cf` (bin tuyệt đối phân số).

Trên dữ liệu thật, `ci = 5` ở 145/146 cửa sổ (bin tuyệt đối 9, tức khoảng 42 cm = 9 x 4.683 cm) và `ci = 6` ở 1 cửa sổ; `cf` khoảng 9.2-9.3. **Quan trọng**: ở bước 11 chest chỉ được **lưu** (`ci`, `cf`); `W` giữ đủ cả 16 bin x 3 TX. Chest chỉ dùng sau đó để cắt khối 11 bin quanh ngực (bước 20/23, `beat_block_input`).

### 3.3 Bin ứng viên tim (rule "P") và chu kỳ T

```python
# core/feature_extraction.py L672-673
    q = np.log10(np.mean(10.0 ** bpl_search[..., CARDIAC_BAND].astype(np.float64), 0))
    return np.flatnonzero(q >= q.max() - threshold_log10)
```

`q(b) = log10( mean_TX( 10^bpl[..., cardiac band 0.8-3 Hz] ) )`; giữ các bin có `q >= max(q) - 1.0` (cách đỉnh không quá `10^1`, tức 10 dB trong công suất): "khoảng 3 bin" theo docstring. Đây là các **kênh ứng viên** để tìm chu kỳ; chúng khác chest (chest chọn theo công suất thở).

Tự tương quan chuẩn hóa (FFT, đệm 0 đến 2n):

```python
# core/feature_extraction.py L587-593
def _autocorrelation(x):
    """Normalised autocorrelation along the last axis (FFT, zero-padded to 2n): (rows, n) -> (rows, n), value 1 at lag 0."""
    x = x - x.mean(-1, keepdims=True)
    n = x.shape[-1]
    spectrum = np.fft.rfft(x, 2 * n)
    r = np.fft.irfft(spectrum * np.conj(spectrum), 2 * n)[:, :n]
    return r / (r[:, :1] + 1e-12)
```

Trừ trung bình từng hàng, `rfft` kích thước `2n`, nhân phổ với liên hợp của nó, `irfft`, giữ `n` độ trễ đầu và chia cho giá trị tại lag 0 -> `r(0) = 1`. (Đây là ước lượng tự tương quan "biased", dạng Wiener-Khinchin; đệm 0 để tránh tự tương quan vòng. Kiến thức chung.)

Chọn kênh tuần hoàn nhất và đường cong tự tương quan trung bình:

```python
# core/feature_extraction.py L676-680
def _top_mean_curve(x, n_top):
    """Mean autocorrelation curve of the `n_top` most periodic rows of x (periodicity = max autocorrelation in LAG_RANGE)."""
    r = _autocorrelation(x)
    q = r[:, LAG_RANGE[0]:LAG_RANGE[1]].max(1)
    return r[np.argsort(q)[::-1][:n_top]].mean(0)
```

"Độ tuần hoàn" của một hàng = tự tương quan lớn nhất trong khoảng lag cho phép `LAG_RANGE = (int(0.4 * 100), int(1.333 * 100) + 1) = (40, 134)` mẫu (0.4-1.333 s, tức 45-150 nhịp/phút; `core/feature_extraction.py` L156-157). Lấy `n_top` hàng có độ tuần hoàn lớn nhất rồi trung bình đường cong của chúng.

Chọn chu kỳ từ đường cong:

```python
# core/feature_extraction.py L686-695
    i = LAG_RANGE[0] + int(np.argmax(curve[LAG_RANGE[0]:LAG_RANGE[1]]))
    if 0 < i < len(curve) - 1:
        di = _parabolic_offset(curve[i - 1], curve[i], curve[i + 1], 1e-12)
    else:
        di = 0.0
    period = (i + float(np.clip(di, -0.5, 0.5))) / DISPLACEMENT_RATE_HZ
    half = int(round(i / 2))
    if half >= LAG_RANGE[0] and curve[half] >= subharmonic_guard * curve[i]:
        period = period / 2
    return period, float(curve[i])
```

- `i` = lag của cực đại trong `LAG_RANGE`; tinh chỉnh dưới-mẫu bằng parabol (`_parabolic_offset`, kẹp ±0.5); `period = (i + di) / 100` s.
- Chống hài hòa phụ (sub-harmonic guard): đường cong tự tương quan của tín hiệu tuần hoàn cũng có đỉnh ở `2T`, `3T`; nếu đỉnh cao nhất rơi vào `2T` thì chu kỳ đo được gấp đôi. Nên kiểm tra lag một nửa: nếu giá trị đường cong ở `i/2` (và `i/2 >= 40`) đạt ít nhất `subharmonic_guard x` đỉnh (guard = 0.5) thì chia chu kỳ cho 2. (Giải thích mục đích là suy luận; code chỉ có tên tham số.)

Phần thân `segment_beats` (L698-751) có 4 giai đoạn.

**Giai đoạn 1-3: view, chu kỳ, kênh tham chiếu.**

```python
# core/feature_extraction.py L712-726
    views = {"scg": sps.sosfiltfilt(_SOS_PERIOD_ENV, env[:, cb].reshape(-1, n), axis=-1),
             "card": sps.sosfiltfilt(_SOS_PERIOD_CARD, ph[:, cb].reshape(-1, n), axis=-1)}
    info, best = {}, {}
    for name, x in views.items():
        r = _autocorrelation(x)
        q = r[:, LAG_RANGE[0]:LAG_RANGE[1]].max(1)
        idx = np.argsort(q)[::-1][:n_top]
        best[name] = idx
        info[name + "_q"] = float(r[idx].mean(0)[LAG_RANGE[0]:LAG_RANGE[1]].max())
    env_harmonic = sps.sosfiltfilt(_SOS_PERIOD_HARMONIC, env[:, cb].reshape(-1, n), axis=-1)
    curve_env, curve_card = _top_mean_curve(env_harmonic, 10), _top_mean_curve(views["card"], 10)
    period, peak = _pick_period(curve_env, 0.5)
    if 60.0 / period < 100.0:
        period, peak = _pick_period(0.85 * curve_env + 0.15 * curve_card, 0.5)
    info.update(T=period, q=peak, view="scg" if info["scg_q"] >= info["card_q"] else "card")
```

- `views["scg"]`: băng 0.6-5 Hz (Butterworth bậc 2, 100 Hz) của `env` trên các kênh ứng viên; `views["card"]`: băng 0.9-3 Hz (bậc 3) của `ph`. Mỗi view có `3 x (số bin ứng viên)` hàng (TX-major).
- L715-720: với mỗi view tính tự tương quan, độ tuần hoàn `q`, lấy chỉ số 5 hàng tuần hoàn nhất (`n_top = 5`), `info["<view>_q"]` = giá trị lớn nhất (trong khoảng lag) của đường cong trung bình của 5 hàng đó: chất lượng view.
- L721-722: `env_harmonic` là băng 0.9-8 Hz của `env` (bậc 2); `curve_env` = đường cong trung bình của 10 hàng tuần hoàn nhất của `env_harmonic`, `curve_card` tương tự cho view "card".
- L723: `T` = đỉnh của `curve_env` (guard 0.5). L724-725: nếu `60 / T < 100` nhịp/phút thì chọn lại trên đường cong trộn `0.85 curve_env + 0.15 curve_card`. (Code không giải thích lý do của nhánh này; thấy là có ý đưa pha tim `ph` vào khi nhịp ước lượng chậm.)
- L726: `view = "scg"` nếu `scg_q >= card_q`, ngược lại "card".

**Giai đoạn 3 (tiếp): tín hiệu tham chiếu.**

```python
# core/feature_extraction.py L727-733
    x = views[info["view"]][best[info["view"]]]
    if info["view"] == "card":
        sign = np.sign((x * x[:1]).sum(1))
        sign[sign == 0] = 1
        x = x * sign[:, None]
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
    reference = x.mean(0)
```

Lấy 5 kênh tuần hoàn nhất của view đã chọn. Với view "card", các kênh có thể ngược dấu nhau (dịch chuyển ngực hướng vào hoặc ra tùy kênh/TX) (suy luận về nguyên nhân) nên đổi dấu theo tích vô hướng với kênh đầu tiên (`sign = sign(sum(x * x[0]))`, `0 -> 1`). Sau đó z-score từng kênh và lấy trung bình 5 kênh: `reference` là một dạng sóng "đại diện" cho cửa sổ (view "scg" là envelope, không âm, nên không cần đổi dấu).

**Giai đoạn 4: lược (comb) và định vị đỉnh.**

```python
# core/feature_extraction.py L734-751
    t = np.arange(n) / DISPLACEMENT_RATE_HZ
    best_phase, best_value = 0.0, -np.inf
    for phase in np.arange(0, period, 0.01):
        points = np.arange(phase, t[-1], period)
        value = np.interp(points, t, reference).mean()
        if value > best_value:
            best_phase, best_value = phase, value
    points = np.arange(best_phase, t[-1], period)
    half_width = int(0.2 * period * DISPLACEMENT_RATE_HZ)
    beat_times = []
    for p in points:
        c = int(round(p * DISPLACEMENT_RATE_HZ))
        a, b = max(0, c - half_width), min(n, c + half_width + 1)
        beat_times.append((a + int(np.argmax(reference[a:b]))) / DISPLACEMENT_RATE_HZ)
    beat_times = np.unique(np.array(beat_times))
    info["n"] = len(beat_times)
    info["cbins"] = [int(cb[i % len(cb)]) for i in best[info["view"]]]     # bins (index into S) of the 5 channels that drove the period
    return beat_times, info
```

- L735-740: duyệt `phase` trong `[0, T)` bước 0.01 s; điểm lược `phase + k T`; giá trị = trung bình của `reference` nội suy tại các điểm lược; chọn `phase` cho giá trị lớn nhất, tức là **pha lược mà đồng thời rơi vào nhiều đỉnh tham chiếu nhất**.
- L741-748: mỗi điểm lược được dời đến cực đại cục bộ của `reference` trong `±0.2 T` (`half_width = int(0.2 * T * 100)` mẫu). Mốc `np.unique` đảm bảo thời điểm duy nhất, đã sắp xếp. Đây là **thời điểm các nhịp** (`beat_times`, giây).
- L749-750: `info["n"]` = số nhịp, `info["cbins"]` = bin của 5 kênh tham chiếu (`i % len(cb)`, vì hàng được xếp TX-major).

Nghĩa là: chu kỳ `T` đến từ tự tương quan (toàn cục), còn thời điểm từng nhịp đến từ khớp lược với tín hiệu tham chiếu rồi cho phép từng nhịp lệch `±0.2 T` để theo biến thiên nhịp-nhịp.

### 3.4 Cắt và resample từng nhịp (`beat_waves`)

```python
# core/feature_extraction.py L778-786
    disp = sps.sosfiltfilt(_SOS_TOKEN_DISP, ph.reshape(-1, n), axis=-1)
    disp = disp / (disp.std(1) + 1e-9)[:, None]
    scg = sps.sosfiltfilt(_SOS_TOKEN_ENV, env.reshape(-1, n), axis=-1)
    scg = scg / (scg.std(1) + 1e-9)[:, None]
    both = np.stack([disp, scg], 1)                                            # (48, 2, n)
    t_end = (n - 1) / DISPLACEMENT_RATE_HZ
    segments = [(t_ - 0.3 * period, t_ + 0.7 * period, (t_ - beat_times[j - 1]) / period if j > 0 else 1.0, t_)
                for j, t_ in enumerate(beat_times)]
    segments = [g for g in segments if g[0] >= 0 and g[1] <= t_end]
```

- L778-779: `disp` = băng 0.7-20 Hz (bậc 3, 100 Hz) của `ph` (48 hàng = 3 TX x 16 bin), **chia cho độ lệch chuẩn của hàng đó trong cửa sổ** (`+1e-9`). L780-781: `scg` = băng 0.7-8 Hz (bậc 2) của `env`, chia tương tự. Vì chia SD, `W` **không còn tính bằng mm**: nó là sóng chuẩn hóa theo kênh (mất biên độ tuyệt đối giữa các kênh; giữ hình dạng).
- L782: `both` có shape `(48, 2, n)`: kênh, băng (0 = dịch chuyển, 1 = SCG envelope), thời gian.
- L784-786: mỗi nhịp `k` có đoạn `[t_k - 0.3 T, t_k + 0.7 T)` (độ dài đúng một chu kỳ; 30% trước và 70% sau mốc nhịp) và `rr_k = (t_k - t_{k-1}) / T` (chỉ nhịp đầu tiên của cả chuỗi `beat_times` có `rr = 1`). Nhịp có đoạn vượt ra ngoài cửa sổ bị bỏ, nhưng `rr` đã được tính trước khi bỏ, nên nếu nhịp đứng trước bị bỏ thì `rr` của nhịp đầu tiên còn lại tính theo nhịp bị bỏ đó (ví dụ thật: cửa sổ đầu của `tok10/0` có `rr[0] = 1.057`, không phải 1).

```python
# core/feature_extraction.py L787-799
    waves = np.zeros((n_slots, both.shape[0], 2, N_BEAT_SAMPLES), np.float32)
    mask = np.zeros(n_slots, bool)
    beat_time = np.zeros(n_slots, np.float32)
    rr = np.ones(n_slots, np.float32)
    for j, (a, b, r_, t_) in enumerate(segments[:n_slots]):
        grid = np.linspace(a, b, N_BEAT_SAMPLES, endpoint=False) * DISPLACEMENT_RATE_HZ
        i0 = np.clip(np.floor(grid).astype(int), 0, n - 2)
        f = (grid - i0).astype(np.float32)
        waves[j] = both[..., i0] * (1 - f) + both[..., i0 + 1] * f
        mask[j], beat_time[j], rr[j] = True, t_, r_
    if not mask.any():
        mask[0] = True
    return waves, mask, beat_time, rr, len(segments)
```

- Mảng đầu ra có K slot (`n_slots` = 24 hoặc 48) khởi tạo 0; `mask` False; `rr` = 1.
- Với mỗi nhịp (tối đa K), tạo lưới 64 điểm `np.linspace(a, b, 64, endpoint=False) * 100` (đơn vị mẫu), nội suy tuyến tính giữa hai mẫu lân cận `(1-f) both[i0] + f both[i0+1]`; đặt `mask[j]`, `beat_time[j]`, `rr[j]`.
- Nếu cửa sổ không có nhịp trọn vẹn nào, `mask[0] = True` (slot 0 đánh dấu "thật" nhưng toàn 0) để mạng không nhận mask rỗng.

Resample theo `T`: dù `T = 0.58 s` (58 mẫu gốc) hay `T = 1.2 s` (120 mẫu), nhịp luôn là 64 mẫu: trục thời gian của token là **pha tim** (0 đến 1 chu kỳ), không phải giây. Thông tin chu kỳ giữ lại trong `T`, `rr`, `tk`.

### 3.5 `per` (chẩn đoán)

```python
# core/feature_extraction.py L758-762
    lag = int(round(period * DISPLACEMENT_RATE_HZ))
    card = sps.sosfiltfilt(_SOS_PERIOD_CARD, ph.reshape(-1, n), axis=-1)
    scg = sps.sosfiltfilt(_SOS_PERIOD_ENV, env.reshape(-1, n), axis=-1)
    rc, re_ = _autocorrelation(card)[:, lag], _autocorrelation(scg)[:, lag]
    return np.stack([rc, re_], -1).reshape(N_TX, -1, 2).astype(np.float32)
```

Với mỗi (TX, bin trong S) tính tự tương quan chuẩn hóa tại lag `T` của băng 0.9-3 Hz của `ph` và băng 0.6-5 Hz của `env`; kết quả `(3, 16, 2)`. Cho biết kênh nào lặp lại tốt theo chu kỳ đã chọn. (Dữ liệu thật, cửa sổ đầu: giá trị tại TX0, bin 5 là `[0.142, -0.257]`.)

### 3.6 Bảng tên key (khớp mục 1)

`W` slot nhịp x kênh x băng x mẫu (float16); `m` mặt nạ; `tk = beat_time / window_s`; `rr`; `T`; `ci`, `cf` (chest); `seg = [T, q, số nhịp trọn vẹn]` với `q` = giá trị đỉnh đường cong tự tương quan (trên dữ liệu thật `q` từ 0.031 đến 0.238: tương quan chu kỳ yếu); `per`; `bpl`; `cbins` (padded -1); `start`.

## 4. Thuật toán gốc và tác dụng

- **Tự tương quan để tìm chu kỳ** (autocorrelation, Wiener-Khinchin): với tín hiệu gần tuần hoàn chu kỳ `T`, `r(lag)` đạt đỉnh tại `lag = T`; chọn đỉnh trong khoảng sinh lý 45-150 nhịp/phút. Ưu điểm so với đếm đỉnh trực tiếp: dùng cả cửa sổ, chống nhiễu đỉnh giả, không cần ngưỡng biên độ; ước lượng chu kỳ toàn cục ổn định hơn từng đỉnh đơn lẻ.
- **Trung bình các kênh tuần hoàn nhất**: 48 kênh (3 TX x 16 bin) đều có cùng nhịp tim nhưng SNR khác nhau; chọn 5 kênh tốt nhất rồi z-score và trung bình (đối với view "card" có căn dấu) làm nhiễu độc lập giảm và dạng sóng nhịp nổi lên (suy luận; ý tưởng "ensemble averaging").
- **Hilbert envelope + tìm đỉnh** (nhánh `scg`): xem bước 10 mục 2(e).
- **Lược (comb) cực đại khớp pha**: cho chu kỳ `T`, tìm pha để `T`-lưới đi qua nhiều đỉnh nhất; rồi dời từng điểm đến cực đại địa phương. Cho thời điểm nhịp nhất quán với `T`, đồng thời vẫn bám được biến thiên nhịp-nhịp trong `±0.2 T`.
- **Tham số**: `LAG_RANGE` 0.4-1.333 s; `n_top` = 5 (tham chiếu) và 10 (đường cong chu kỳ); guard 0.5; ngưỡng 100 nhịp/phút; trộn 0.85/0.15; bước pha 0.01 s; cửa sổ định vị `±0.2 T`; cắt `[-0.3 T, +0.7 T)`; 64 mẫu; K = 24/48.

## 5. Nguồn: đọc chỗ nào, bài nói gì

**Không có toàn văn** (nêu tên, không trích): Inan et al. 2015 (tổng quan BCG/SCG) và Alizadeh et al. 2019 (IEEE Access, trích đặc trưng từ radar): toàn văn không truy cập được trong môi trường này; các mô tả về SCG (rung động van tim) ở trên là kiến thức chung, chưa đối chiếu toàn văn.

### 5.1 Yu et al. 2026 (Frontiers in Physiology 16:1733573) (`2026_yu_scg_cardiac_beamforming_fmcw`)

Đọc: trang 1 (Abstract), trang 7-8 (mục 3.3 "SCG signal extraction": băng tần), trang 9 (mục 3.4 "AO point detection of SCG signal", Algorithm 1).

> "Initially, the Hilbert Transform (HT) is employed to calculate the upper and lower envelope signals of the SCG." [src:2026_yu_scg_cardiac_beamforming_fmcw p.9]

> "To extract precise inter-beat interval (IBI) sequences, a robust aortic valve opening (AO) point detection algorithm is developed." [src:2026_yu_scg_cardiac_beamforming_fmcw p.1]

Giải thích: bài lấy envelope Hilbert của SCG, dùng `findpeaks` (khoảng cách tối thiểu `0.6 fs`) để tìm đỉnh envelope rồi suy ra điểm AO và chuỗi IBI. Cùng bài toán với bước 11 (xác định thời điểm từng nhịp từ SCG), nhưng phương pháp khác: bài dựa trên đỉnh envelope + điều kiện khoảng cách + tìm cực trị trong đoạn giữa IM và IC; repo dựa trên chu kỳ từ tự tương quan, lược và `reference` trung bình nhiều kênh.

> "Commonly used methods, such as the BPF, typically set parameters of 0.1 Hz–0.5 Hz for the respiratory signal and 0.7 Hz–3 Hz for the heartbeat signal." [src:2026_yu_scg_cardiac_beamforming_fmcw p.7]

Giải thích: các băng thông thường cho thở và tim; so với `BAND_EDGES_HZ` của repo (thở 0.1-0.6 Hz; tim 0.8-3.0 Hz) là cùng cỡ, lệch nhỏ (0.8 so với 0.7 Hz).

### 5.2 Zhu et al. 2025 — PolyPulse (`2025_polypulse_multisite_ptt_zhu`)

Đọc: trang 5 (mốc thời gian AO/J-peak cho PTT), trang 25-26 (mục "Identifying periodic signals").

> "Next, we compute the autocorrelation function (ACF) of the phase signal in all range and angular bins to detect repeating patterns that reflect the periodic nature of the cardiac cycle" [src:2025_polypulse_multisite_ptt_zhu p.26]

> "We then sort the bins based on the magnitudes to identify the signal with the strongest periodicity." [src:2025_polypulse_multisite_ptt_zhu p.26]

Giải thích: đây là bài mở gần nhất với `_top_mean_curve`: tính ACF của pha ở mọi range/angle bin, lấy biên độ lớn nhất của các đỉnh ACF trong khoảng lag sinh lý của nhịp tim, xếp hạng bin theo đó. Repo làm điều tương tự trên 48 kênh (3 TX x 16 bin) với `LAG_RANGE` 0.4-1.333 s. Khác: PolyPulse sau đó xếp lại 40 bin tốt nhất theo công suất tín hiệu hoặc theo lag phổ biến nhất (histogram); repo lấy trung bình 5-10 kênh đầu thay vì chọn một.

> "To measure PTT we use the aortic valve opening (AO) in the SCG waveform and the J-peak in the BCG waveform as the starting time reference points" [src:2025_polypulse_multisite_ptt_zhu p.5]

Giải thích: nối bước này với mục tiêu huyết áp: các bài PTT dùng thời điểm đặc trưng trong mỗi nhịp SCG/BCG làm mốc; token nhịp của repo giữ cả hình dạng nhịp (64 mẫu) và khoảng RR để mạng tự học các đặc trưng như vậy, không phát hiện điểm AO tường minh (repo không có phần này).

### 5.3 Marnach et al. 2026 (`ars2026_envelope`)

Đọc: trang 6 (envelope và `findpeaks`).

> "Parameters such as minimum peak distance, fixed at 0.3 s, ensure a maximum detectable heart rate of 180 bpm" [src:ars2026_envelope p.6]

Giải thích: bài dùng khoảng cách đỉnh tối thiểu 0.3 s (tối đa 180 nhịp/phút); repo đặt cận lag 0.4 s (150 nhịp/phút) cho chu kỳ. Cùng ý: giới hạn sinh lý để không nhận nhầm đỉnh phụ làm nhịp.

> "Peaks in the envelope and ECG signals do not exactly coincide due to respiratory sinus arrhythmia, but the average peak distances match." [src:ars2026_envelope p.6]

Giải thích: bài lưu ý đỉnh envelope và đỉnh ECG không trùng khớp từng nhịp (do biến thiên nhịp theo hô hấp) nhưng khoảng cách trung bình thì khớp. Đây là lý do hợp lý cho việc repo cho phép mỗi nhịp lệch `±0.2 T` quanh lưới chu kỳ thay vì ép lưới đều tuyệt đối (suy luận; code không nêu lý do).

### 5.4 Pi-ViMo (Zhang et al.) (`2023_pi_vimo_zhang`)

Đọc: trang 6-7 (mục 2.2 "Multi-scattering Point Model for Human Chests", phần chọn range bin MSP, Algorithm 1), trang 11 (mục 3.2 "Heartbeat Model").

> "The number of MSP bins selected is not deterministic and is adaptive over different slow-time windows, individuals, sensing distances and angles." [src:2023_pi_vimo_zhang p.6]

Giải thích: Pi-ViMo cũng chọn các range bin theo từng cửa sổ thời gian dựa trên năng lượng trong băng thở và băng tim; số bin chọn thay đổi theo cửa sổ. Tương ứng với việc repo chọn chest (theo công suất thở) và bin ứng viên (theo công suất tim) riêng cho **từng cửa sổ** và dùng mọi bin trong S cho `W`.

> "The resulting heartbeat template has a fixed shape as illustrated in Figure 6b." [src:2023_pi_vimo_zhang p.11]

Giải thích: bài dùng một mẫu (template) nhịp tim tạo từ mô hình vật lý và so khớp tối ưu; repo **không** dùng mẫu cố định, mà tín hiệu `reference` là trung bình dữ liệu của chính cửa sổ.

## 6. Khác biệt giữa bài báo và repo

- Bài (Yu): AO bằng đỉnh envelope + quy tắc IM/IC; repo: chu kỳ tự tương quan + lược + tham chiếu trung bình, không xác định AO tường minh.
- Bài (PolyPulse): chọn **một** bin tốt nhất theo ACF và công suất; repo trung bình 5-10 kênh tuần hoàn nhất và giữ toàn bộ 48 kênh trong token.
- Bài (Pi-ViMo): template vật lý cố định; repo: tham chiếu theo dữ liệu.
- Băng tần: bài Yu dựng SCG trong 7.8-18.75 Hz (wavelet packet), SCG "below 25 Hz"; repo envelope 10-50 Hz cho `env`, 0.6-5 Hz cho view "scg", 0.7-8 Hz cho band 1 của token.
- Chuẩn hóa SD theo kênh trong cửa sổ: không có trong bài mở nào tôi đã đọc (chưa thấy đoạn tương ứng).

## 7. Chưa xác minh / lưu ý

- Không có tham chiếu ECG trong repo ở bước này, nên độ đúng của `T`, `beat_times` chưa được kiểm chứng tại đây: đoạn "Ví dụ thật" cho thấy `T` thay đổi lớn giữa các cửa sổ liên tiếp, và `q` (đỉnh tự tương quan) chỉ 0.03-0.24 (suy luận: tín hiệu radar rất yếu, dễ chọn sai chu kỳ ở một số cửa sổ).
- Lý do của nhánh `60 / T < 100`, hệ số 0.85/0.15, guard 0.5, `±0.2 T`, `[-0.3 T, 0.7 T)` không được code giải thích; mô tả trên chỉ là mục đích suy luận.
- `docs` ghi "Training reading 0: tok10 W (146, 24, 48, 2, 64)"; số này khớp với file npz đã kiểm tra.
- Các nhãn "SCG envelope" và "valve-vibration band" là tên trong code; chưa có bài mở nào xác nhận băng 10-50 Hz.
