# Bước 10 — beat-raw-windows (`step_10_beat_raw_windows`)
> Mức chắc chắn tổng thể: B (cùng bài toán và cùng chuỗi "arctangent demodulation + bù DC offset + unwrap + đổi sang mm" với các bài mở; cách tìm tâm cung bằng Taubin và nhánh Hilbert envelope 10-50 Hz là cách làm của repo)

## 1. Tóm tắt (vào → ra)

- **Đầu vào**: `grid512` (n, 12, 42) complex64 (đã qua bước 01) và `invalid` (n,) bool. Bên trong hàm lấy ra "reading" thô `(n, 12, 18)` complex64 (range bin tuyệt đối 3..20, 18 bin) bằng `_raw_readings` -> `pre.read_reading` (đã bù bộ lọc high-pass IF, chưa lấp frame lỗi), rồi cắt thành các cửa sổ 10 s (2000 frame) và 20 s (4000 frame) tại 200 frame/s.
- **Đầu ra** (mỗi reading `go` in {0, -1, +1}, mỗi độ dài cửa sổ): `raw10[go]`, `raw20[go]` = `{"ph": (nW, 3, 18, T/2) float32 (mm), "env": (nW, 3, 18, T/2) float32, "bpl": (nW, 3, 18, 4) float32, "start_s": (nW,)}` với T = số frame của cửa sổ (cửa sổ 10 s: T/2 = 1000 mẫu ở 100 Hz). 3 = 3 TX slot, 18 = range bin 3..20, 4 = số băng tần của `bpl`.
- **Lưu ở đâu**: KHÔNG lưu trong `data/features/<recording>.npz` (đã kiểm tra: các key cấp cao nhất của file `20261105_Bao_lan1.npz` chỉ là `invalid_frames, maps, n_frames, start_s, tok10, tok20`; không có `ph`, `env`, `raw10`). Trong bản research kết quả này là cache `raw10`, `raw20`.
- **Quan trọng**: mặc định bước 10 **không chạy riêng**. `run_preprocessing` bỏ qua nó (`NOT_BY_DEFAULT = (10,)`), vì bước 11 gọi lại đúng các hàm `displacement_and_envelope` và `band_powers` bên trong `compute_beat_tokens` và không nhận `ph`, `env`, `bpl` từ ngoài. Nói cách khác bước 10 chỉ là bản "chẩn đoán" (xem `ph`, `env` bằng mắt), còn việc tính thật xảy ra lại trong bước 11 (xem `docs/dev_notes/PREPROCESSING_23_STEPS.md`, mục 1 và "Stage D").

```python
# core/preprocessing_steps.py L68-68
NOT_BY_DEFAULT = (10,)                      # steps=None does not run step 10: step 11 repeats its work (see step_10 docstring)
```

Dòng trên là hằng số quyết định việc "không chạy mặc định". Dòng chọn bước nằm ở:

```python
# core/preprocessing_steps.py L660-660
    wanted = [n for n in range(1, 24) if include_raw_windows or n not in NOT_BY_DEFAULT] if steps is None else [number(s) for s in steps]
```

`steps=None` -> mọi bước 1..23 trừ những bước trong `NOT_BY_DEFAULT`, trừ khi `include_raw_windows=True`. Docstring của bước 10 nói rõ lý do (`core/preprocessing_steps.py` L368-369): "step 11 repeats this work".

## 2. Bài toán cần giải

Radar FMCW không đo trực tiếp "ngực dịch chuyển bao nhiêu mm". Sau range FFT (bước 01), mỗi range bin ở mỗi frame cho một **số phức** `z(t)`. Khi ngực ở đúng bin đó dịch chuyển một đoạn `x(t)`, đường đi khứ hồi đổi `2x`, nên **pha** của `z` quay một góc

    phi(t) = 4 * pi * x(t) / lambda        (lambda = bước sóng; công thức này là phương trình (11) của Yu et al., xem mục 5)

Nhịp tim làm ngực (và các mạch máu gần da) dịch cỡ 0.1 - 0.5 mm, nhỏ hơn rất nhiều so với bước sóng (4.82 mm), cho nên tín hiệu tim nằm trong những dao động pha rất nhỏ cạnh thành phần thở lớn hơn nhiều. Bước 10 biến "số phức theo thời gian" thành "dịch chuyển mm theo thời gian" (`ph`) và "độ mạnh rung động tần số cao theo thời gian" (`env`), là hai dạng sóng mà bước 11 cắt thành từng nhịp tim.

Có 5 việc con, mỗi việc trả lời một câu hỏi riêng; phần này giải thích kỹ từng việc vì đây là bước nặng nhất của giai đoạn beat.

### (a) Vì sao cung I/Q bị lệch tâm (clutter tĩnh) và vì sao phải tìm tâm

Ở một range bin, tín hiệu phức là tổng của hai phần:

    z(t) = C + A * exp( j * (phi0 + 4*pi*x(t)/lambda) )

- `C` là một **phasor không đổi** theo thời gian: phản xạ của vật tĩnh nằm cùng bin (tường, bàn, phần thân không cử động), rò rỉ TX -> RX trong chính chip, phần lọt qua bộ lọc IF. Bài của Ishrak et al. gọi đây là "dc offset caused by clutter, TX-RX leakage, and the nominal distance between the subject and the radar".
- Thành phần thứ hai là phản xạ từ ngực, một phasor có độ lớn `A` gần như không đổi và **pha quay theo dịch chuyển**. Khi ngực dịch, đầu mút của phasor này vẽ ra một **cung tròn** (hoặc nhiều vòng tròn nếu dịch lớn) trên mặt phẳng I/Q, tâm là `C`, bán kính `A`.

Hệ quả: tâm của cung tròn **không nằm ở gốc tọa độ** mà ở `C`. Nếu ta lấy `angle(z)` thẳng (arctangent quanh gốc), góc đo được là góc nhìn từ gốc, không phải góc quay quanh tâm cung. Khi `|C|` lớn hơn nhiều `A` (clutter mạnh hơn phản xạ ngực — thường gặp), góc nhìn từ gốc chỉ dao động rất ít, tức là **biên độ dịch chuyển bị nén lại và méo**. Ví dụ số (thí nghiệm tổng hợp của người viết tài liệu, không phải dữ liệu thật, chạy bằng chính `taubin_circle_centres` của repo): clutter `|C| = 4`, phản xạ ngực `A = 1`, ngực dịch hình sin biên độ 0.4 mm ở 0.25 Hz cộng 0.2 mm ở 1.2 Hz (cung rộng ~178 độ). Sai số RMS của dịch chuyển khôi phục là 0.0115 mm khi trừ tâm bằng Taubin, 0.255 mm khi chỉ trừ trung bình mẫu, và 0.259 mm khi không trừ gì (nghĩa là còn tệ hơn biên độ nhịp tim 0.2 mm). Với cung rất rộng (biên độ thở 2.0 mm, cung ~653 độ) trừ trung bình mẫu đỡ hơn (0.033 mm) nhưng không trừ gì vẫn sai 1.44 mm. (Các số này tự tính trong lúc viết tài liệu, nên coi là minh họa, không phải kết quả đánh giá của repo.)

Vì vậy phải **ước lượng tâm cung** rồi trừ đi trước khi lấy góc. Ishrak et al. nói đúng điều này: dc offset là khoảng cách giữa tâm cung và gốc, bù nó thì cung nằm quanh gốc và độ phân giải của tín hiệu tăng (trích ở mục 5). Mỗi (kênh, range bin) có clutter riêng và biên độ riêng nên repo fit **riêng từng cột** trong 12 x 18 = 216 cột.

### (b) Taubin fit là gì

Bài toán: cho các điểm phức `z_i = x_i + j y_i` (chính là các mẫu I/Q), tìm đường tròn đi gần chúng nhất; ta chỉ cần **tâm** của nó. "Fit đại số" (algebraic fit) nghĩa là thay vì tối thiểu hóa khoảng cách hình học tới đường tròn (phi tuyến, phải lặp), ta viết đường tròn dưới dạng đa thức `F(x,y) = A (x^2+y^2) + B x + C y + D = 0` và tối thiểu hóa tổng `F(x_i, y_i)^2` dưới một ràng buộc chuẩn hóa để tránh nghiệm tầm thường `A=B=C=D=0`. Cách chọn ràng buộc quyết định chất lượng:

- Kåsa (ràng buộc `A = 1`): giải một hệ tuyến tính, rất nhanh nhưng đã biết là **lệch (bias) về phía bán kính nhỏ** khi dữ liệu có nhiễu, nhất là khi các điểm chỉ phủ một cung ngắn.
- Taubin (1991): ràng buộc `mean(|grad F|^2) = 1`, tức là chuẩn hóa theo độ lớn gradient của `F` tại các điểm dữ liệu. Tổng `F^2 / |grad F|^2` xấp xỉ bình phương khoảng cách hình học bậc nhất, nên bias nhỏ hơn Kåsa và vẫn là bài toán trị riêng / SVD (không phải lặp). Đây là kiến thức chung, chưa đối chiếu toàn văn (bài Taubin 1991 không truy cập được trong môi trường này).

Repo cài đặt Taubin bằng SVD. Từ docstring và code (L567-584), ta có thể kiểm lại (suy luận từ code, không phải từ bài gốc): sau khi trừ trung bình `(u, v) = (x - xbar, y - ybar)` và đặt `zz = u^2 + v^2`, `zm = mean(zz)`, thì với dữ liệu đã căn tâm, ràng buộc Taubin trở thành `4 A^2 zm + B^2 + C^2 = 1`; đặt `A' = 2 sqrt(zm) A` ta được `A'^2 + B^2 + C^2 = 1`, nghĩa là tối thiểu hóa `|| [z0, u, v] * (A', B, C)^T ||^2` trên các vector đơn vị với `z0 = (zz - zm) / (2 sqrt(zm))`; nghiệm là vector kỳ dị phải ứng với giá trị kỳ dị nhỏ nhất của ma trận thiết kế `(n, 3)`. (Số hạng `D` đã được khử nhờ trừ `zm`.) Tâm là `(-B / (2A), -C / (2A))` cộng lại trung bình.

```python
# core/feature_extraction.py L567-584
def taubin_circle_centres(z):
    """Taubin algebraic circle fit of the I/Q arc, vectorised over columns (legacy `wb_features.taubin_batch`).

    z: (n, m) complex samples of m channels. Returns (m,) complex circle centres. The centre is the static (clutter) phasor;
    subtracting it makes the phase follow the moving reflector only.
    Maths: with u, v = centred x, y and zz = u^2 + v^2, the fit minimises |A (zz-zm)/(2 sqrt(zm)) + B u + C v|^2 over unit
    vectors (A, B, C); the minimiser is the smallest right-singular vector of the (n, 3) design matrix."""
    x, y = z.real.astype(np.float64), z.imag.astype(np.float64)
    xm, ym = x.mean(0), y.mean(0)
    u, v = x - xm, y - ym
    zz = u * u + v * v
    zm = zz.mean(0)
    z0 = (zz - zm) / (2 * np.sqrt(zm) + 1e-12)
    design = np.stack([z0, u, v], -1).transpose(1, 0, 2)           # (m, n, 3)
    _, _, vt = np.linalg.svd(design, full_matrices=False)
    a = vt[:, -1]                                                   # (m, 3)
    a0 = a[:, 0] / (2 * np.sqrt(zm) + 1e-12)
    return (-a[:, 1] / (2 * a0) + xm) + 1j * (-a[:, 2] / (2 * a0) + ym)
```

Giải thích từng dòng:
- L574-576: tách phần thực/ảo, trừ trung bình theo từng cột (`xm`, `ym`); `u, v` là tọa độ đã căn tâm. `z` có shape `(n, m)`: n mẫu thời gian, m cột (kênh x bin) — "vectorised over columns".
- L577-579: `zz = u^2+v^2`, `zm` là trung bình của nó, `z0` là cột "chuẩn hóa" (`+1e-12` chỉ để tránh chia 0).
- L580-582: xếp `[z0, u, v]` thành tensor `(m, n, 3)` rồi gọi `np.linalg.svd` một lần cho cả m cột; `vt[:, -1]` là vector kỳ dị nhỏ nhất `(A', B, C)`.
- L583-584: đổi `A'` về `A` rồi tính tâm, cộng lại `xm, ym`. Kết quả `(m,)` complex128: tâm cung của mỗi cột.

### (c) Arctangent demodulation + unwrap

Sau khi trừ tâm, `w(t) = z(t) - c` là một phasor quay quanh gốc theo `phi(t) = phi0 + 4 pi x(t)/lambda`. Góc `theta(t) = atan2(Im w, Re w)` nằm trong `(-pi, pi]`, nên mỗi khi phase vượt qua `+pi` nó nhảy xuống `-pi` ("wrapping"). Dịch chuyển thở có thể lớn hơn `lambda/4 = 1.2 mm` (đi qua nửa vòng), nên phải **unwrap**: cộng/trừ `2 pi` để chuỗi liên tục. Điều kiện để unwrap đúng là phase giữa hai frame liên tiếp đổi < `pi`, tức ngực di chuyển < `lambda/4 = 1.2 mm` trong 5 ms (ở 200 frame/s), tương đương vận tốc < 241 mm/s — luôn đúng với thở và nhịp tim, nhưng sai khi người cử động mạnh. Repo dùng `np.angle` (là `atan2`, bốn góc phần tư) rồi `np.unwrap`; công thức (3) của Ishrak et al. viết `arctan` của tỉ số `(VQ + BQ)/(VI + BI)`, cùng ý tưởng (trong thực hành người ta dùng `atan2` để khỏi mất góc phần tư; Itoh 1982 là bài gốc cho phase unwrapping, toàn văn không truy cập được, đây là kiến thức chung, chưa đối chiếu toàn văn).

### (d) Phase -> dịch chuyển bằng lambda/(4 pi)

Từ `phi = 4 pi x / lambda` suy ra `x = phi * lambda / (4 pi)`. Với radar 60 GHz của repo, `WAVELENGTH_MM = 4.8198` mm (ứng với tần số trung tâm 62.2 GHz) nên `MM_PER_RAD = 4.8198 / (4 pi) = 0.3835 mm / rad` (đã chạy: `0.3835474973571586`). Nghĩa là 1 rad pha = 0.38 mm dịch chuyển; một vòng đầy `2 pi` = 2.41 mm dịch (nửa bước sóng, vì đường đi khứ hồi). Nhịp tim ~ 0.1 mm tương ứng ~0.26 rad. Yu et al. làm phép tính tương tự cho 77 GHz (`lambda ~ 4 mm`): 0.1 mm -> 0.314 rad. (Ở 60 GHz, lambda hơi lớn hơn nên cùng một dịch chuyển cho góc nhỏ hơn một chút: 0.1 mm -> 4 pi * 0.1 / 4.8198 = 0.26 rad.)

### (e) Hilbert envelope để thấy xung SCG

Nhịp tim cơ học (SCG: seismocardiogram, rung động ngực do van tim mở/đóng và dòng máu) gồm các **xung rung ngắn** ở tần số cao hơn sóng chuyển động thở/tim chậm. Dạng sóng thô của những xung này dao động nhanh (dương/âm luân phiên), khó dùng trực tiếp để định vị thời điểm; **đường bao (envelope)** của nó là một đường trơn, có một đỉnh cho mỗi xung. Repo lấy dịch chuyển 200 Hz đã trừ trung bình, lọc băng thông 10-50 Hz, rồi tính **tín hiệu giải tích** bằng biến đổi Hilbert: `s_a(t) = s(t) + j H{s}(t)`, `env(t) = |s_a(t)| = sqrt(s^2 + H{s}^2)`; với tín hiệu băng hẹp `s = a(t) cos(...)`, `env ~ a(t)`. Sau đó lọc thông thấp 8 Hz để làm mượt và lấy mỗi mẫu thứ hai (-> 100 Hz).

## 3. Repo làm gì

### 3.1 Vòng lặp của bước 10

```python
# core/preprocessing_steps.py L371-389
    n = _n_frames(invalid, duration_s)
    raw = _raw_readings((grid512, None, None), COARSE_READINGS, n)
    out = {}
    for window_s in (10, 20):
        frames = window_s * fe.FRAME_RATE_HZ
        per_reading = {}
        for go in [g for g in _token_readings(duration_s, window_s) if g in COARSE_READINGS]:
            starts = _token_starts(n, duration_s, window_s, go)
            if not starts:
                continue
            ph, env, bpl = [], [], []
            for a in tqdm_progress(starts, desc=f"raw windows {window_s} s, reading {go}", unit="window", leave=False):
                window, bad = raw[go][a:a + frames], invalid[a:a + frames]
                p, e = fe.displacement_and_envelope(window, bad)
                ph.append(p), env.append(e), bpl.append(fe.band_powers(window, bad))
            per_reading[go] = {"ph": np.stack(ph), "env": np.stack(env), "bpl": np.stack(bpl), "start_s": np.array(starts) / fe.FRAME_RATE_HZ}
        if per_reading:
            out[f"raw{window_s}"] = per_reading
    return out
```

- L371: `n` = số frame cần xử lý (toàn bộ, hoặc `duration_s * 200`).
- L372: `raw = _raw_readings((grid512, None, None), COARSE_READINGS, n)`: trích 3 reading (0, -1, +1) từ lưới 512 điểm; mỗi reading `(n, 12, 18)` complex64, đã bù high-pass IF, **chưa** lấp frame lỗi.
- L374-377: lặp 2 độ dài cửa sổ (10 s và 20 s) và các reading được yêu cầu; `frames = window_s * 200`.
- L378-380: `_token_starts` cho các frame bắt đầu: ở chế độ huấn luyện (`duration_s=None`) reading 0 bước 2 s, reading khác bước 10 s; ở chế độ đo thì các cửa sổ không chồng lên nhau, bước 10 s (L139-143 của cùng file).
- L383-385: với mỗi cửa sổ gọi `fe.displacement_and_envelope(window, bad)` -> `(ph, env)` và `fe.band_powers(window, bad)` -> `bpl`.
- L386-388: xếp chồng theo trục cửa sổ; khóa `raw10` / `raw20`.

### 3.2 Lấp frame lỗi

```python
# core/feature_extraction.py L551-564
def fill_invalid_frames(x, invalid):
    """Linear interpolation over the invalid frames (axis 0), real and imaginary part separately (legacy `signal.fill_invalid`).

    x: (n_frames, ...) complex; invalid: (n_frames,) bool. Returns x itself when nothing is invalid, otherwise a filled copy.
    An invalid frame at the start / end of the array takes the nearest valid value (np.interp clamps)."""
    if not invalid.any():
        return x
    x = x.copy()
    t = np.arange(len(x))
    good = ~invalid
    flat = x.reshape(len(x), -1)
    for j in range(flat.shape[1]):
        flat[invalid, j] = np.interp(t[invalid], t[good], flat[good, j].real) + 1j * np.interp(t[invalid], t[good], flat[good, j].imag)
    return flat.reshape(x.shape)
```

Frame lỗi (`invalid`, ví dụ mất frame do truyền nhận) được nội suy tuyến tính theo thời gian, **phần thực và phần ảo riêng**, cho từng cột. `np.interp` kẹp giá trị ở hai đầu (frame lỗi ở đầu/cuối lấy giá trị hợp lệ gần nhất). Nếu không có frame lỗi thì trả về chính mảng (không sao chép).

### 3.3 Từ số phức đến `ph` và `env`

```python
# core/feature_extraction.py L605-627
def displacement_and_envelope(window, invalid):
    """Displacement `ph` and envelope `env` of one window.

    window: (n_frames, 12, nb) complex, 200 frames/s, UNFILLED reading. invalid: (n_frames,) bool.
    Returns ph, env: each (3 TX, nb, n_frames / 2) float32 at 100 samples/s. `ph` in mm.
    Steps: fill invalid frames; Taubin centre per (channel, bin) fitted on every 4th frame; unwrapped phase of (z - centre) times
    lambda / (4 pi); mean over the 4 RX of each TX; mean removed; ph = zero-phase 0.5-45 Hz band then FIR decimation by 2;
    env = |Hilbert| of the 10-50 Hz band of the 200-Hz displacement, 8 Hz low-pass, every 2nd sample."""
    n = len(window)
    z = fill_invalid_frames(window, invalid).astype(np.complex128)
    nb = z.shape[2]
    flat = z.reshape(n, -1)                                         # (n, 12 * nb)
    centre = taubin_circle_centres(flat[::4])
    phase = np.unwrap(np.angle(flat - centre[None]), axis=0) * MM_PER_RAD
    ph = phase.reshape(n, N_TX, N_RX, nb).mean(2)                   # (n, 3, nb): mean of the 4 RX per TX
    ph -= ph.mean(0)
    env = np.abs(sps.hilbert(sps.sosfiltfilt(_SOS_ENV_BAND, ph, axis=0), axis=0))
    env = sps.sosfiltfilt(_SOS_ENV_LOWPASS, env, axis=0)[::2]

    def band_and_decimate(x):
        return sps.decimate(sps.sosfiltfilt(_SOS_DISPLACEMENT, x, axis=0), 2, ftype="fir", axis=0)

    return [np.moveaxis(a, 0, -1).astype(np.float32) for a in (band_and_decimate(ph), env)]
```

Từng bước (xem các dòng):

1. **L614** `z = fill_invalid_frames(window, invalid).astype(np.complex128)`: lấp frame lỗi, nâng lên độ chính xác kép (`complex128`) vì unwrap tích lũy sai số.
2. **L615-617** `flat = z.reshape(n, -1)` có shape `(n, 12*nb)` (cửa sổ 10 s: `(2000, 216)`). `centre = taubin_circle_centres(flat[::4])`: fit tâm cung cho từng cột trong 216 cột, **chỉ trên mỗi frame thứ 4** (500 điểm thay vì 2000, tức 50 điểm/s) để nhanh hơn 4 lần; chỉ cần phủ đủ cung, không cần tần số lấy mẫu cao (suy luận; mã không giải thích lý do chọn 4).
3. **L618** `np.unwrap(np.angle(flat - centre[None]), axis=0) * MM_PER_RAD`: trừ tâm, lấy góc, unwrap theo thời gian (`axis=0`), nhân `lambda/(4 pi)` -> mm. Tâm cố định cho cả cửa sổ (khác với "dynamic" center-tracking của Ishrak et al., xem mục 6).
4. **L619** `.reshape(n, N_TX, N_RX, nb).mean(2)`: thứ tự 12 kênh ảo là (TX slot x 4 + RX) nên reshape ra `(n, 3, 4, nb)` rồi **trung bình 4 RX của mỗi TX** -> `(n, 3, nb)`. Trung bình hóa nhiễu độc lập của 4 RX giảm nhiễu khoảng `sqrt(4) = 2` lần (suy luận, giả sử nhiễu độc lập); đồng thời chuyển động ngực giống nhau ở 4 RX nên tín hiệu được giữ nguyên.
5. **L620** `ph -= ph.mean(0)`: trừ trung bình thời gian (bỏ dịch chuyển hằng số tùy ý do unwrap).
6. **L621-622** nhánh envelope: `sosfiltfilt(_SOS_ENV_BAND, ph)` (băng 10-50 Hz, Butterworth bậc 4, zero-phase, 200 Hz) -> `sps.hilbert` -> `np.abs` -> `sosfiltfilt(_SOS_ENV_LOWPASS, env)` (low-pass 8 Hz bậc 3) -> `[::2]` còn 100 Hz.
7. **L624-625, L627** nhánh dịch chuyển: `sosfiltfilt(_SOS_DISPLACEMENT)` (băng 0.5-45 Hz bậc 3) rồi `sps.decimate(..., 2, ftype="fir")` (lọc chống chồng phổ FIR rồi bỏ mỗi mẫu thứ hai) -> 100 Hz. Cuối cùng `np.moveaxis(a, 0, -1)` đưa trục thời gian ra cuối: `(3, nb, n/2)`, ép `float32`.

Các bộ lọc (hằng số):

```python
# core/feature_extraction.py L147-149
_SOS_DISPLACEMENT = sps.butter(3, [0.5, 45.0], "bp", fs=FRAME_RATE_HZ, output="sos")   # 200 Hz displacement -> ph
_SOS_ENV_BAND = sps.butter(4, [10.0, 50.0], "bp", fs=FRAME_RATE_HZ, output="sos")      # 200 Hz, valve-vibration band
_SOS_ENV_LOWPASS = sps.butter(3, 8.0, "lp", fs=FRAME_RATE_HZ, output="sos")            # 200 Hz, envelope smoothing
```

`sosfiltfilt` là lọc **zero-phase** (lọc xuôi rồi ngược), nên không làm lệch thời điểm của xung, điều quan trọng vì bước 11 đo thời điểm từng nhịp. Cũng vì vậy bậc hiệu dụng gấp đôi. Chú ý: băng 0.5-45 Hz của `ph` đã cắt phần lớn dải thở (thở 0.1-0.6 Hz); thông tin thở dùng cho chọn chest bin không đến từ `ph` mà từ `bpl` (mục sau).

### 3.4 `bpl`: log10 công suất của 4 băng

```python
# core/feature_extraction.py L633-645
def band_powers(window, invalid):
    """log10 band powers of the dynamic complex profile, per (TX, bin).

    window: (n_frames, 12, nb) complex UNFILLED; invalid (n_frames,) bool. Returns `bpl` (3, nb, 4) float32 (bands BAND_EDGES_HZ).
    P(f) = |FFT(z - mean_t z)|^2 / n over the whole window (complex64 arithmetic as the legacy code); mean over the FFT bins of
    each band; the 4 RX of each TX averaged in linear power; log10(. + 1e-20)."""
    z = fill_invalid_frames(window, invalid).astype(np.complex64)
    n = len(z)
    power = np.abs(np.fft.fft(z - z.mean(0), axis=0)) ** 2 / n
    freq = np.abs(np.fft.fftfreq(n, 1 / FRAME_RATE_HZ))
    out = np.stack([power[(freq >= lo) & (freq <= hi)].mean(0) for lo, hi in BAND_EDGES_HZ], -1)   # (12, nb, 4)
    out = out.reshape(N_TX, N_RX, out.shape[1], 4).mean(1)                                          # (3, nb, 4)
    return np.log10(out + 1e-20).astype(np.float32)
```

- `BAND_EDGES_HZ = [(0.1, 0.6), (0.8, 3.0), (3.0, 10.0), (10.0, 50.0)]` (L143): băng thở, băng tim, băng trung, băng cao.
- L639-641: `z - z.mean(0)` bỏ thành phần DC của số phức (đây KHÔNG dùng Taubin; công suất phổ của phức dùng cả hai phía tần số, nên L642 lấy `|freq|`), FFT theo thời gian, `P = |FFT|^2 / n`.
- L643: trung bình `P` trong từng băng (tần số đối xứng nên cả hai dấu đều vào).
- L644: 12 kênh -> trung bình **tuyến tính** 4 RX mỗi TX -> `(3, nb, 4)`; L645: `log10(. + 1e-20)`.

`bpl` là đầu vào của việc chọn chest bin và bin ứng viên tim ở bước 11.

## 4. Thuật toán gốc và tác dụng

| thành phần | tên chuẩn | để làm gì | tham số trong repo |
|---|---|---|---|
| tìm tâm cung | Taubin algebraic circle fit (SVD) | ước lượng clutter phức `C` | fit trên frame `::4`, mỗi cột riêng |
| góc | arctangent (atan2) demodulation | pha của phản xạ ngực | `np.angle` |
| unwrap | phase unwrapping (Itoh) | chuỗi pha liên tục | `np.unwrap`, ngưỡng pi mặc định của NumPy |
| pha -> mm | `x = phi * lambda / (4 pi)` | đơn vị vật lý | `WAVELENGTH_MM = 4.8198`, `MM_PER_RAD = 0.3835` |
| gộp RX | trung bình 4 RX/TX | giảm nhiễu | `.mean(2)` |
| dịch chuyển | Butterworth bậc 3, 0.5-45 Hz, zero-phase, decimate 2 | `ph` ở 100 Hz | `_SOS_DISPLACEMENT` |
| envelope | Hilbert + low-pass | đường bao rung động | băng 10-50 Hz bậc 4, low-pass 8 Hz bậc 3 |
| band power | phổ công suất phức | chọn bin | 4 băng, `log10` |

Cái nhận được so với cách đơn giản hơn (chỉ `angle(z)` hoặc chỉ biên độ `|z|`): biên độ `|z|` bị nhiễu và không tỉ lệ tuyến tính với dịch chuyển; `angle(z)` mà không trừ tâm cho dịch chuyển bị nén/méo khi clutter mạnh (ví dụ số ở mục 2a); không unwrap thì dịch chuyển thở bị cắt ở ±1.2 mm; không có envelope thì thời điểm xung SCG khó xác định ổn định.

## 5. Nguồn: đọc chỗ nào, bài nói gì

**Nguồn không có toàn văn** (nêu tên, không trích): Taubin 1991 (circle fit), Park & Lubecke 2007 (arctangent demodulation và DC offset), Itoh 1982 (phase unwrapping), Inan 2015 (BCG/SCG review), Alizadeh 2019 (IEEE Access): toàn văn không truy cập được trong môi trường này; mô tả ở trên là kiến thức chung, chưa đối chiếu toàn văn. Riêng Park được bài Ishrak mô tả lại (trích bên dưới).

### 5.1 Ishrak, Sameera, Boric-Lubecke, Lubecke — Dynamic Arctangent Center-Tracking Method for Respiratory Displacement Monitoring of Subjects in Arbitrary Positions (`ishrak_dynamic_arctangent`)

Nơi đăng (đọc từ chân trang 1 của bản trích): 2023 45th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC), DOI 10.1109/EMBC40787.2023.10340361. Đọc: trang 1 (Abstract, Introduction), trang 2 (mục II.A "Arctangent Demodulation", Hình 2), trang 3 (thuật toán).

> "Arctangent demodulation is an effective means of quantifying continuous displacement using a quadrature Doppler radar, yet it depends on accurate identification of dc offset" [src:ishrak_dynamic_arctangent p.1]

Giải thích: arctangent demodulation cho dịch chuyển liên tục, nhưng độ chính xác phụ thuộc vào việc xác định đúng DC offset, tức là chính vấn đề (a). Bước 10 xử lý vấn đề này bằng cách ước lượng tâm cung và trừ đi.

> "This is due to the dc offset caused by clutter, TX-RX leakage, and the nominal distance between the subject and the radar." [src:ishrak_dynamic_arctangent p.1]

Giải thích: đây là nguồn gốc của clutter phasor `C` (mục 2a): vật tĩnh, rò rỉ TX-RX, và khoảng cách danh định tới đối tượng. Bài viết cho radar liên tục 2.4 GHz (mục IV của bài: signal generator 2.4 GHz); FMCW 60 GHz của repo cùng bản chất hình học I/Q (cung quanh một tâm không phải gốc) nhưng không phải cùng phần cứng.

> "The dc offset in the I vs Q graph is represented by the distance between the center of the arc formed by respiratory motion and the origin of the graph." [src:ishrak_dynamic_arctangent p.2]

> "By compensation of the dc offset, the arc is centered around the origin and the resolution and fidelity of the signal with respect to the original motion are improved." [src:ishrak_dynamic_arctangent p.2]

Giải thích: hai câu này tả đúng hình học trong mục 2a và lý do phải trừ tâm: sau khi trừ, cung nằm quanh gốc và `angle` là góc quay quanh đúng tâm.

> "It is essential to unwrap the demodulated arctangent to determine the actual change in nominal distance." [src:ishrak_dynamic_arctangent p.2]

Giải thích: nối với `np.unwrap` ở L618. Bài nói unwrap cần khi dịch chuyển lớn hơn một phần bước sóng (cung quấn quanh tâm).

> "where the center of the quadrature I vs Q arc is determined in the first 3 seconds of monitoring for a sedentary subject [3]." [src:ishrak_dynamic_arctangent p.2]

Giải thích: bài mô tả phương pháp "center tracking" của Park et al. (tâm cung xác định trong 3 s đầu rồi dùng mãi); đây là tiền thân của việc fit tâm của repo. Repo fit tâm trên **cả cửa sổ 10 s / 20 s** (không phải 3 s đầu), một lần cho mỗi cửa sổ. Phương pháp "dynamic" của chính bài này (phát hiện đối tượng cử động, hiệu chỉnh lại DC offset, cửa sổ trượt 5 s) repo **không** làm: tâm cố định trong cửa sổ và các frame lỗi chỉ được nội suy.

### 5.2 Singh et al. 2023 — Remote Estimation of Blood Pressure Using Millimeter-Wave FMCW Radar, Sensors 23, 6517 (`2023_singh_bp_mmwave_fmcw_sensors`)

Đọc: trang 6, đoạn ngay sau Hình 2 ("The phase information obtained from the range profile was subject to DC noise").

> "As a high DC component could have negatively influenced the phase accuracy required to obtain a small displacement, this noise was removed by compensating for the error." [src:2023_singh_bp_mmwave_fmcw_sensors p.6]

> "The phase unwrapping was performed on the phase vector to remove a discontinuity [12]." [src:2023_singh_bp_mmwave_fmcw_sensors p.6]

Giải thích: bài dùng radar FMCW để đo dịch chuyển da/ngực (PTT ngực - cổ tay) bằng chuỗi "bù DC -> arctangent demodulation -> unwrap". Khác repo ở cách bù DC: bài dùng phương pháp "least square" để dịch dữ liệu (câu ngay trước hai đoạn trích trên viết rằng phương pháp bình phương tối thiểu "least square" được chọn để tìm độ dịch của các điểm dữ liệu), còn repo dùng Taubin; và bài chỉ lấy bin có biên độ lớn nhất mỗi frame, repo giữ mọi bin 3..20 của 12 kênh. Phần chi tiết của "least square" trong bài chỉ nói qua và nhắc tài liệu [12,13]; tôi không đọc kỹ hơn.

### 5.3 Yu et al. 2026 — Non-contact seismocardiogram measurement and HRV analysis using cardiac beamforming with FMCW radar, Frontiers in Physiology 16:1733573 (`2026_yu_scg_cardiac_beamforming_fmcw`)

Đọc: trang 6 (mục 3.1 "FMCW millimeter wave radar signal", phương trình (9)-(11)), trang 8 (băng tần SCG), trang 9 (mục 3.4 "AO point detection of SCG signal", Algorithm 1: Hilbert envelope).

> "resulting in a phase shift of 0.314 radians for a chest displacement of 0.1 mm induced by the heartbeat." [src:2026_yu_scg_cardiac_beamforming_fmcw p.6]

Giải thích: phương trình (11) của bài, `delta phi = 4 pi / lambda * delta R`, và ví dụ 77 GHz (`lambda ~ 4 mm`) cho thấy chuyển động tim 0.1 mm cho 0.314 rad. Đây là cùng quan hệ `lambda / (4 pi)` mà bước 10 dùng, với `lambda = 4.8198 mm`.

> "reports that the primary frequency range of the SCG signal is below 25 Hz." [src:2026_yu_scg_cardiac_beamforming_fmcw p.8]

Giải thích: bài (dẫn một tài liệu khác) nói băng SCG chủ yếu dưới 25 Hz; bài tự chọn dải 7.8125-18.750 Hz để dựng lại SCG. Repo lấy đường bao ở 10-50 Hz (rộng hơn, lên đến 50 Hz). Việc 10-50 Hz "là rung động van tim" chỉ là **chú thích trong code** (`_SOS_ENV_BAND`, "valve-vibration band"), tôi không tìm thấy đoạn trong bài mở nói trực tiếp rằng băng 10-50 Hz là chuẩn.

> "Initially, the Hilbert Transform (HT) is employed to calculate the upper and lower envelope signals of the SCG." [src:2026_yu_scg_cardiac_beamforming_fmcw p.9]

Giải thích: bài dùng biến đổi Hilbert để lấy envelope của SCG rồi `findpeaks` để tìm điểm mở van động mạch chủ (AO). Cùng công cụ với nhánh `env` của repo; khác: bài lấy envelope trên và dưới của SCG đã dựng lại bằng wavelet packet (7.8-18.75 Hz), còn repo lấy `|Hilbert|` của băng 10-50 Hz của dịch chuyển.

### 5.4 Marnach, Lücken, Diewald — Comprehensive signal processing approaches for non-contact heartbeat detection using 24 GHz FMCW radar, Adv. Radio Sci. 23, 127-138 (2026) (`ars2026_envelope`)

Đọc: trang 5 (tiền xử lý, phase motion, unwrap), trang 6 (đường bao Hilbert, so với ECG).

> "To remove potential electronic offsets from the received signals, the signals are detrended." [src:ars2026_envelope p.5]

> "Before peak detection, the phase must be unwrapped." [src:ars2026_envelope p.5]

> "Peaks in the envelope and ECG signals do not exactly coincide due to respiratory sinus arrhythmia, but the average peak distances match." [src:ars2026_envelope p.6]

Giải thích: bài này cũng dùng pha của bin FFT, unwrap và đường bao (hàm `envelope` của MATLAB, `|H{phi}|` tức là độ lớn tín hiệu giải tích) của pha đã loại thở để đếm nhịp tim. Điểm đáng nhớ cho bước 10/11: đỉnh envelope và đỉnh ECG không trùng chính xác (do respiratory sinus arrhythmia) nhưng khoảng cách trung bình khớp; repo cũng chỉ dùng envelope để định thời điểm tương đối giữa các nhịp, không cho là trùng thời điểm ECG. Bài này **không** fit tâm cung; chỉ "detrend" để bỏ offset.

### 5.5 Pi-ViMo (Zhang et al.) (`2023_pi_vimo_zhang`), PolyPulse (Zhu et al.) (`2025_polypulse_multisite_ptt_zhu`)

> "Since amplitudes generally suffer more distortion (noise) than phases, phase information is commonly used in displacement estimation." [src:2023_pi_vimo_zhang p.4]

> "we unwrap the phase signal and remove mean along slow time." [src:2023_pi_vimo_zhang p.9]

> "For each bin, we calculate the magnitudes and unwrapped phases" [src:2025_polypulse_multisite_ptt_zhu p.27]

Giải thích: Pi-ViMo (mục 2.1 "RF Fundamentals and Preprocessing" cho câu về pha, mục 2.3 "Coherent Combining" cho câu về unwrap) cũng lấy pha rồi unwrap và trừ trung bình theo thời gian chậm để ra dịch chuyển thành ngực, đúng như L618-620 của repo (unwrap, nhân hệ số, trừ trung bình). Lý do chọn pha thay vì biên độ nằm ở câu trích đầu. PolyPulse đưa "magnitudes and unwrapped phases" của các bin lân cận vào mạng nơ-ron: tương tự việc repo giữ `ph` và `env` làm hai "băng" trong token ở bước 11.

## 6. Khác biệt giữa bài báo và repo

- Tâm cung: bài Park/Ishrak xác định một lần ở 3 s đầu hoặc cập nhật động khi đối tượng đổi vị trí; repo fit một tâm cho **mỗi cửa sổ** 10/20 s, cho mỗi (kênh, bin), không phát hiện chuyển động, không cập nhật trong cửa sổ.
- Singh dùng "least square" để bù DC; repo dùng Taubin (SVD).
- Phase -> mm: cùng công thức; bài Yu dùng 77 GHz (`lambda ~ 4 mm`), repo 60 GHz (`4.8198 mm`).
- Envelope: Yu và Marnach lấy envelope của SCG/pha đã lọc băng tim; repo lấy `|Hilbert|` của dịch chuyển lọc 10-50 Hz rồi low-pass 8 Hz. Đây là lựa chọn của repo, không thấy trong bài mở nào đúng 10-50 Hz.
- Gộp 4 RX bằng trung bình pha **sau khi** unwrap từng RX (không kết hợp theo trọng số như Pi-ViMo mục 2.3).

## 7. Chưa xác minh / lưu ý

- Chưa đối chiếu toàn văn: Taubin 1991, Park & Lubecke 2007, Itoh 1982, Inan 2015, Alizadeh 2019. Phần giải thích Taubin vs Kåsa và unwrap là kiến thức chung.
- Thí nghiệm tổng hợp ở mục 2a do người viết tài liệu tự chạy bằng `taubin_circle_centres`; trong hai trường hợp thử, fit kiểu Kåsa (bình phương tối thiểu có ràng buộc `A = 1`) cho kết quả gần như bằng Taubin (tâm sai 0.012 so với 0.004 với cung 178 độ; 0.0049 cho cả hai với cung 653 độ), nên tôi không khẳng định hơn kém về số liệu cho dữ liệu này; lý do chọn Taubin trong repo không được ghi trong code.
- Lý do chọn fit mỗi 4 frame, băng 10-50 Hz và low-pass 8 Hz không được giải thích trong code; chỉ có chú thích "valve-vibration band".
- Không có số thật của `ph`, `env` trong `data/features` để in: bước này không lưu. Shape `(nW, 3, 18, T/2)` lấy từ docstring và đối chiếu với code; shape của token ở bước 11 (W) lấy từ file npz thật.
