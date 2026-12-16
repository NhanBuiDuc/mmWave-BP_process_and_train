# Bước 06 — bsm-stream (beat-synchronous morphology)
> Mức chắc chắn tổng thể: B (cùng bài toán với "tìm chu kỳ tim bằng tự tương quan rồi xem dạng sóng một nhịp" của PolyPulse và các bài SCG; cách gấp theo 40 ô pha và cách chuẩn hoá là thiết kế của repo; không có bài mở nào mô tả đúng quy trình này)

## 1. Tóm tắt (vào → ra)

| mục | giá trị |
|---|---|
| đầu vào | `grid512 (n, 12, 42) complex64` (bước 01), `invalid (n,) bool`, `m40 {go: (nW, 12, 18, 40) float32}` của bước 05 (chỉ để lấy bin ngực) |
| bên trong | mỗi cửa sổ 10 s: `window (2000, 12, 18) complex128` (đã điền frame lỗi) |
| đầu ra | `bsm (nW, 3, 18, 40) float32` cho các reading 0, -1, +1; kèm `start_s` |
| lưu ở đâu | `maps/<go>/bsm` trong `data/features/<recording>.npz`. File thật `20261105_Bao_lan1.npz`: `maps/0/bsm (146, 3, 18, 40) float32`, `maps/-1/bsm (30, 3, 18, 40)`, `maps/1/bsm (30, 3, 18, 40)`; các reading mịn (±3, ±4, ±5) cũng có `bsm (30, 3, 18, 40)` (tính ở bước 15). Đo 20 s thì nW = 2: `(2, 3, 18, 40)`. |

Ba kênh của trục "3": kênh 0 = dạng sóng đã gấp, chia RMS (có 40 giá trị khác nhau theo pha); kênh 1 = `log10 RMS` và kênh 2 = "độ tuần hoàn" (cả hai là MỘT số cho mỗi range bin, lặp lại 40 lần để vừa hình `(18, 40)`). Mình kiểm tra trên file thật: `np.allclose(b[:,1], b[:,1,:,:1])` và tương tự với kênh 2 đều đúng.

Trục "40" ở bước này là 40 ô pha của một nhịp tim (không phải 40 ô tần số như `m40`), cho nên cùng hình `(18, 40)` nhưng ý nghĩa trục cuối khác. Điều này quan trọng với mạng: nó đọc `bsm` như một luồng phụ xếp cùng `m40`.

## 2. Bài toán cần giải

Bản đồ phổ `m40` (bước 05) cho biết có bao nhiêu năng lượng ở mỗi tần số, nhưng mất thông tin pha giữa các thành phần hài của nhịp tim. Hình dạng của một nhịp (nhanh lên đột ngột, đỉnh, rơi xuống, các sóng phản xạ) nằm chính trong quan hệ pha đó. Một cách lấy lại hình dạng nhịp là lấy tín hiệu chuyển động ngực rồi "chồng" nhiều nhịp lên nhau.

Khó khăn: trong 10 s chỉ có khoảng 8 đến 17 nhịp (nhịp tim 50 đến 100 lần/phút), tín hiệu tim nhỏ (0.1 đến 0.5 mm, Yu 2026) so với thở (3 đến 12 mm), và nhiễu radar lớn. Một nhịp đơn lẻ thấy rất kém. Gấp nhiều nhịp theo cùng một "pha tim" rồi lấy trung bình (ensemble average) làm nhiễu không đồng bộ triệt tiêu, còn thành phần lặp lại theo nhịp thì giữ lại. Muốn gấp được phải biết chu kỳ T0 của nhịp, và phải ước lượng nó từ chính tín hiệu radar.

Ví dụ số: nếu T0 = 0.85 s, một cửa sổ 10 s chứa 10 / 0.85 = 11.8 nhịp. Chia mỗi nhịp thành 40 ô pha thì mỗi ô dài 0.85 / 40 = 21 ms (khoảng 4.25 mẫu ở 200 Hz) và nhận khoảng 50 mẫu (2000 mẫu chia 40 ô) từ khoảng 12 nhịp khác nhau. Nếu nhiễu độc lập giữa các nhịp, trung bình 12 nhịp giảm độ lệch chuẩn nhiễu khoảng căn(12) = 3.5 lần (kiến thức chung về trung bình mẫu độc lập, chưa đo trên dữ liệu thật).

Nếu bỏ bước này: mạng DBP chỉ còn `m40` (phổ công suất), `xr`, `xra` (coherence), `hf`. Mạng vẫn chạy được nhưng không thấy hình dạng sóng một nhịp theo từng range bin. Bước 06 là luồng đầu tiên trong `DBP_STREAMS` của cả ba mạng DBP (`recipes.py` dòng 63).

## 3. Repo làm gì

**3.1 Hàm bao: `step_06_bsm_stream`.** Nó không tính lại phổ. Nó lấy `m40` của bước 05 (để biết bin ngực), điền frame lỗi, rồi gọi hàm tính `bsm` cho từng cửa sổ 2000 frame.

```python
# core/preprocessing_steps.py L303-320
def step_06_bsm_stream(grid512, invalid, m40, duration_s=None):
    """Step 06 bsm-stream: beat-synchronous morphology stream "bsm" of the readings 0, -1, +1.

    Maths: d_b(t) = power-weighted small-angle phase change over the 12 channels, band-passed 0.7-20 Hz; beat period T0 from the autocorrelation
    of the 0.7-3 Hz band over the bins chest+1 .. chest+9; every bin folded at T0 into 40 phase cells -> (folded waveform / RMS, log10 RMS, periodicity).
    INPUTS   grid512 (n, 12, 42) complex64, invalid (n,) bool, m40 {go: (nW, 12, 18, 40) float32} from step 05 (gives the chest bin).
             No recomputation of the maps: only the bsm of each window is computed.
    OUTPUTS  maps[go]["bsm"] (nW, 3, 18, 40) float32; start_s[go]
    Calls    feature_extraction.beat_synchronous_morphology.   Research cache: runs_5min/feat/cache2."""
    n = _n_frames(invalid, duration_s)
    filled = _filled_readings((grid512, None, None), invalid, COARSE_READINGS, n)
    maps, start_s = {}, {}
    for go in tqdm_progress(COARSE_READINGS, desc="bsm readings", unit="reading", leave=False):
        starts = _map_starts(n, duration_s, go)
        windows = [filled[go][a:a + fe.WINDOW_FRAMES].astype(np.complex128) for a in starts]
        maps[go] = {"bsm": np.stack([fe.beat_synchronous_morphology(w, m40[go][i]) for i, w in enumerate(windows)])}
        start_s[go] = np.array(starts) / fe.FRAME_RATE_HZ
    return {"maps": maps, "start_s": start_s}
```

Giải thích: dòng 312 lấy `n` frame dùng; dòng 313 tạo reading đã điền frame lỗi cho ba reading thô (0, -1, 1) từ lưới 512; dòng 316-317 cắt các cửa sổ `fe.WINDOW_FRAMES = 2000` frame (10 s) tại các `starts` (đo 10/20/30 s: bước 10 s; huấn luyện: bước 2 s cho reading 0, 10 s cho các reading còn lại); dòng 318 gọi `fe.beat_synchronous_morphology(w, m40[go][i])` cho từng cửa sổ, ghép thành `(nW, 3, 18, 40)`.

**3.2 Bước đầu: tín hiệu thay đổi pha nhỏ `d_b(t)` của 12 kênh gộp lại.** Hàm lõi là `beat_synchronous_morphology` (`feature_extraction.py` dòng 258-301). Phần đầu:

```python
# core/feature_extraction.py L270-280
    s = window.mean(0, keepdims=True)
    d = np.imag(((window - s) * np.conj(s)).sum(1)) / ((np.abs(s) ** 2).sum(1) + 1e-30)         # (2000, 18)
    d = sps.sosfiltfilt(_SOS_BSM_BAND, d, axis=0)
    chest_bin = int(detect_chest(m40[None], WINDOW_BINS)[0][0])
    jb = np.clip(np.arange(chest_bin + 1, chest_bin + 10) - WINDOW_BINS[0], 0, len(WINDOW_BINS) - 1)
    h = sps.sosfiltfilt(_SOS_BSM_HEART, d[:, jb], axis=0)
    h = h - h.mean(0)
    n = len(h)
    spectrum = np.fft.rfft(h, 2 * n, axis=0)
    acf = np.fft.irfft(np.abs(spectrum) ** 2, axis=0)[:n]
    acf = (acf / (acf[:1] + 1e-30)).mean(1)
```

Giải thích từng dòng:
- Dòng 270: `s` = trung bình thời gian của cửa sổ, hình `(1, 12, 18)` = "phasor tĩnh" của mỗi kênh và bin.
- Dòng 271: `d = Im[ Σ_c (z_c - s_c) conj(s_c) ] / Σ_c |s_c|²`, cho mỗi bin. Công thức: nếu z_c = |s_c| e^(j(φ_c + δ_c)) với δ_c nhỏ thì Im[(z_c - s_c) conj(s_c)] ≈ |s_c|² δ_c, nên `d` là trung bình có trọng số `|s_c|²` của độ lệch pha δ_c qua 12 kênh. Kênh có tín hiệu mạnh được tính nhiều hơn; pha riêng của từng kênh (do đường đi, TX/RX khác nhau) bị triệt tiêu nhờ nhân với `conj(s_c)`. Đơn vị của `d` là radian. Đây là phép giải điều chế pha tín hiệu nhỏ, cùng ý với `pm` ở bước 05 (xem `step_05_selection_maps.md`, mục 4d), nhưng chia cho `|s|²` (ra radian) thay vì `|s|` (ra đơn vị biên độ).
- Dòng 272: lọc thông dải Butterworth bậc 4, 0.7 đến 20 Hz (`_SOS_BSM_BAND`, dòng 112), `sosfiltfilt` nên không lệch pha (lọc 2 chiều). Việc này bỏ thở (dưới 0.7 Hz) và trôi chậm, bỏ nhiễu cao hơn 20 Hz.
- Dòng 273: bin ngực lấy lại bằng `detect_chest` từ `m40` (cùng hàm của bước 05, xem mục 4c ở file đó).
- Dòng 274: `jb` = các cột của bin `chest+1 ... chest+9` (9 bin phía xa radar sau bin ngực), kẹp vào 0..17. Ở dữ liệu thật ngực là bin 8 hoặc 9, nên `chest+9 ≤ 18 ≤ 20`: không cần kẹp (mình đếm: 0/146 cửa sổ có `chest+9 > 20`).
- Dòng 275-276: lọc thêm dải 0.7 đến 3 Hz (`_SOS_BSM_HEART`, dòng 113) trên 9 bin đó, bỏ trung bình. 0.7 đến 3 Hz = 42 đến 180 nhịp/phút.

Code không giải thích vì sao chọn offset +1 đến +9 sau bin ngực (chưa xác minh; mình không đoán lý do vật lý).

**3.3 Tìm chu kỳ T0 bằng tự tương quan.**

```python
# core/feature_extraction.py L277-287
    n = len(h)
    spectrum = np.fft.rfft(h, 2 * n, axis=0)
    acf = np.fft.irfft(np.abs(spectrum) ** 2, axis=0)[:n]
    acf = (acf / (acf[:1] + 1e-30)).mean(1)
    lo, hi = int(0.33 * FRAME_RATE_HZ), int(1.5 * FRAME_RATE_HZ)
    k = lo + int(np.argmax(acf[lo:hi + 1]))
    if lo < k < hi:
        a, b0, c = acf[k - 1], acf[k], acf[k + 1]
        den = a - 2 * b0 + c
        k = k + (0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0)
    period = k / FRAME_RATE_HZ
```

Giải thích:
- Dòng 278-279: tự tương quan qua FFT (Wiener-Khinchin): `acf = IFFT(|FFT(h, 2n)|²)[:n]`. Đệm không đến `2n` để tự tương quan là tuyến tính, không vòng. Cho mỗi trong 9 bin.
- Dòng 280: chuẩn hoá bằng `acf[0]` (để giá trị lag 0 = 1) rồi lấy trung bình qua 9 bin: ra một đường cong tự tương quan duy nhất `acf (2000,)`. Trung bình qua nhiều bin làm đỉnh thật (chung giữa các bin) nổi lên so với nhiễu riêng từng bin.
- Dòng 281: miền tìm lag: `lo = int(0.33*200) = 66`, `hi = int(1.5*200) = 300` mẫu, tức chu kỳ 0.33 đến 1.5 s = 40 đến 182 nhịp/phút.
- Dòng 282: `k` = lag có `acf` lớn nhất trong miền đó.
- Dòng 283-286: nội suy parabol quanh đỉnh để lấy lag không nguyên: `k += 0.5 (a - c) / (a - 2 b0 + c)` với `a, b0, c` = acf tại k-1, k, k+1. Độ phân giải mẫu là 5 ms; nội suy cho T0 chính xác dưới mẫu.
- Dòng 287: `period = k / 200` giây.

Lưu ý: miền lag 0.33 đến 1.5 s ở đây KHÁC `LAG_RANGE` (0.4 đến 1.333 s, 100 Hz) dùng cho phân đoạn nhịp của bước 11 (`feature_extraction.py` dòng 157). Hai bước tính chu kỳ bằng hai cách khác nhau.

**3.4 Gấp theo chu kỳ vào 40 ô pha.**

```python
# core/feature_extraction.py L288-298
    t = np.arange(n) / FRAME_RATE_HZ
    phase_cell = np.floor(((t % period) / period) * N_PHASE_CELLS).astype(int).clip(0, N_PHASE_CELLS - 1)
    count = np.bincount(phase_cell, minlength=N_PHASE_CELLS).astype(float)
    folded = np.stack([np.bincount(phase_cell, weights=d[:, j], minlength=N_PHASE_CELLS) for j in range(d.shape[1])], 1) \
        / np.maximum(count, 1)[:, None]
    folded = folded - folded.mean(0, keepdims=True)                                            # (40, 18)
    rms = np.sqrt((folded ** 2).mean(0)) + 1e-12
    reference = (folded[:, jb] / rms[jb]).mean(1)
    shift = int(np.round(-np.angle(np.fft.fft(reference)[1]) / (2 * np.pi) * N_PHASE_CELLS)) % N_PHASE_CELLS
    folded = np.roll(folded, shift, axis=0)
    periodicity = (folded ** 2).mean(0) / (d.var(0) + 1e-30)
```

Giải thích:
- Dòng 288-289: `t % period / period` ∈ [0, 1) là pha trong chu kỳ của mỗi mẫu; nhân 40, lấy phần nguyên: chỉ số ô pha 0..39. Pha 0 = lúc bắt đầu cửa sổ (t = 0), KHÔNG phải một mốc sinh lý (không dùng điểm R của ECG).
- Dòng 290-293: trung bình `d` theo từng ô pha cho mỗi range bin (`bincount` có trọng số chia số mẫu từng ô), được ma trận `folded (40, 18)`; trừ trung bình theo pha.
- Dòng 294: `rms` = RMS của dạng sóng đã gấp, cho từng bin.
- Dòng 295: `reference` = trung bình của các dạng sóng đã chia RMS qua 9 bin `chest+1..+9`.
- Dòng 296-297: tính pha của hài bậc 1 của `reference` bằng FFT 40 điểm, rồi quay vòng `np.roll` `folded` theo `shift` ô. Docstring (dòng 266-267) nói mục đích là "the first harmonic of the reference ... has phase 0", nghĩa là mọi cửa sổ được căn về cùng một pha, để các cửa sổ khác nhau so sánh được (xem lưu ý ở mục 7: dấu của `shift` có vẻ ngược).
- Dòng 298: "độ tuần hoàn" = phương sai của dạng sóng đã gấp chia phương sai của `d` (toàn cửa sổ), mỗi bin. Gần 1: gần như toàn bộ biến thiên của bin là lặp theo T0; gần 0: biến thiên không lặp theo chu kỳ.

**3.5 Đóng gói ba kênh.**

```python
# core/feature_extraction.py L299-301
    out = np.stack([(folded / rms).T, np.repeat(np.log10(rms)[:, None], N_PHASE_CELLS, 1),
                    np.repeat(np.clip(periodicity, 0, 1)[:, None], N_PHASE_CELLS, 1)])
    return out.astype(np.float32)
```

Giải thích: kênh 0 = `(folded / rms).T` (hình `(18, 40)`, mỗi bin có RMS bằng 1, chỉ còn dạng sóng); kênh 1 = `log10(rms)` lặp 40 lần (biên độ tuyệt đối của dạng sóng, thang log); kênh 2 = `clip(periodicity, 0, 1)` lặp 40 lần. Việc tách "dạng" (kênh 0) khỏi "độ lớn" (kênh 1) giúp mạng không bị lấn át bởi bin có biên độ lớn.

**3.6 Số thật trên một bản ghi** (file `20261105_Bao_lan1.npz`, reading 0, 146 cửa sổ):
- Kênh 0 có RMS bằng 1.000 theo từng bin (mình tính lại RMS trung bình trên toàn mảng).
- Độ tuần hoàn (kênh 2) ở các bin `chest+1..+9`: trung bình 0.122, trung vị 0.103, phân vị 10%/90% = 0.043/0.225. Giá trị nhỏ nhất/lớn nhất trên mọi bin và cửa sổ: 0.0043/0.504. Tức trong dữ liệu này chỉ khoảng một phần mười phương sai của `d` là lặp theo T0 (kết luận trực tiếp từ số trên).
- Trung bình theo bin của `log10 RMS` (kênh 1) trải từ -2.47 (bin tuyệt đối 3) đến -0.85 (bin 9), cực đại gần bin ngực (bin 8 hoặc 9 với bản ghi này).

**3.7 Thử trên mô phỏng (toy, KHÔNG phải dữ liệu thật).** Mình dựng một cửa sổ tổng hợp `(2000, 12, 18)`: thở hình sin 0.25 Hz, nhịp tim có hai hài với chu kỳ thật T cho trước, biên độ tim 0.15 mm có trọng số Gauss quanh bin ngực, nhiễu phức. Chạy lại đúng các dòng tìm chu kỳ ở trên (script ở thư mục tạm, không nằm trong repo):

| chu kỳ thật | biên độ thở | T0 ước lượng |
|---|---|---|
| 0.85 s | 0 mm | 0.865 s |
| 1.10 s | 0 mm | 1.100 s |
| 0.60 s | 0 mm | 1.207 s (gấp đôi) |
| 0.85 s | 0.1 mm | 0.835 s |
| 0.85 s | 0.3 mm | 0.860 s |
| 0.85 s | 1.0 mm | 1.089 s (sai) |
| 0.85 s | 3.0 mm | 1.130 s (sai) |

Đọc bảng: (i) khi thở nhỏ, ACF tìm đúng chu kỳ trong khoảng 2%. (ii) T = 0.6 s (100 nhịp/phút) bị ước lượng thành 2T vì miền tìm 0.33 đến 1.5 s chứa cả 0.6 và 1.2 và đỉnh ở 1.2 s cao hơn (nhập nhằng điều hoà phụ, sub-harmonic). (iii) Khi thở mạnh (từ 1 mm), phép xấp xỉ pha nhỏ của `d` bị phá và T0 sai (suy luận về nguyên nhân: thành phần thở bị méo phi tuyến rơi vào dải 0.7-3 Hz; mình chưa xác minh trên dữ liệu thật). Đây là mô hình đơn giản (một hình sin thở, không có rung lắc cơ thể); kết quả chỉ cho biết giới hạn của thuật toán, không đo độ chính xác trên người thật.

## 4. Thuật toán gốc và tác dụng

**Tên:** gấp theo chu kỳ (periodic folding) / trung bình đồng bộ theo nhịp (synchronous or ensemble averaging), kết hợp ước lượng chu kỳ bằng hàm tự tương quan (ACF).

**Ý tưởng:** (1) Chọn một dải tần có tín hiệu tim (0.7 đến 3 Hz) và tìm lag có tự tương quan lớn nhất trong miền sinh lý: đó là chu kỳ T0. (2) Chia pha của chu kỳ thành các ô; mỗi mẫu được xếp vào ô theo `(t mod T0) / T0`; trung bình trong ô cho dạng sóng một nhịp "điển hình". (3) Chuẩn hoá biên độ và căn pha để so sánh được giữa các bin và các cửa sổ.

**Tham số quan trọng trong repo:**
- Dải trước khi gấp: 0.7 đến 20 Hz (dòng 112); dải tìm chu kỳ: 0.7 đến 3 Hz (dòng 113).
- Miền lag: 0.33 đến 1.5 s; nội suy parabol.
- 9 bin `chest+1 .. chest+9` cho ACF và cho tham chiếu căn pha.
- 40 ô pha (`N_PHASE_CELLS`, dòng 111).

**Cho ta điều gì mà cách đơn giản hơn không cho:** phổ công suất `m40` không giữ pha giữa các hài; gấp theo T0 giữ lại hình dạng sóng một nhịp. So với việc chỉ đọc nhịp tim (một số), bước này cho 40 số mô tả hình dạng cho từng range bin; so với token theo từng nhịp của bước 11 (mỗi nhịp một dạng sóng, 24 hoặc 48 khe), bước 06 trung bình toàn cửa sổ nên ít nhiễu hơn nhưng mất biến thiên nhịp-đến-nhịp.

## 5. Nguồn: đọc chỗ nào, bài nói gì

**5.1 PolyPulse (Zhu et al.), `2025_polypulse_multisite_ptt_zhu`.** Đọc: trang 25-26 (đoạn "Identifying periodic signals"; số trang theo dấu `=====PAGE n=====` của bản text trích từ PDF). Đây là bài mở gần nhất với bước tìm chu kỳ bằng ACF.

> "we apply a bandpass filter on the phase signals to remove breathing and body motion artifacts" [src:2025_polypulse_multisite_ptt_zhu p.25]

Giải thích: bài lọc thông dải tín hiệu pha để bỏ thở và chuyển động cơ thể trước khi tìm tuần hoàn (dải tuỳ vị trí đo: 0.5 đến 10 Hz ở tim và cổ). Repo làm cùng việc: lọc 0.7 đến 20 Hz rồi 0.7 đến 3 Hz trước khi tính ACF.

> "Next, we compute the autocorrelation function (ACF) of the phase signal in all range and angular bins to detect repeating patterns that reflect the periodic nature of the cardiac cycle" [src:2025_polypulse_multisite_ptt_zhu p.26]

Giải thích: cùng ý: dùng ACF của pha để phát hiện mẫu lặp của chu kỳ tim, tính cho mọi range bin. Khác biệt: PolyPulse dùng ACF để CHỌN bin (bin có ACF mạnh nhất), còn repo dùng ACF trung bình qua 9 bin ở sau bin ngực để lấy T0 rồi mới gấp.

> "with time lags correspond to the typical frequency range of the heart rhythm, i.e. lagi/ fs is in the range of 0.7-3 Hz (48-180 bpm)" [src:2025_polypulse_multisite_ptt_zhu p.26]

Giải thích: PolyPulse giới hạn lag của ACF ở 0.7 đến 3 Hz (48 đến 180 nhịp/phút). Dải 0.7 đến 3 Hz của repo (dòng 113) trùng với dải này; miền lag của repo (0.33 đến 1.5 s, tức 40 đến 182 nhịp/phút) gần như tương đương.

> "We then sort the bins based on the magnitudes to identify the signal with the strongest periodicity." [src:2025_polypulse_multisite_ptt_zhu p.26]

Giải thích: "độ tuần hoàn" (strongest periodicity) là tiêu chí chọn bin trong PolyPulse. Kênh 2 của `bsm` (phần phương sai lặp theo T0) là một thước đo tuần hoàn cùng tinh thần, nhưng định nghĩa khác (tỉ lệ phương sai sau khi gấp, không phải đỉnh ACF) (suy luận về tinh thần tương đồng).

**5.2 Marnach et al. 2026 (`ars2026_envelope`)**, Adv. Radio Sci. 23, 127-138, "Comprehensive signal processing approaches for non-contact heartbeat detection using 24 GHz FMCW radar". Đọc: trang 6 (mục 4.1, hình 11).

> "remaining phase deviation exhibits periodicity corresponding to the heartbeat." [src:ars2026_envelope p.6]

Giải thích: sau khi loại thở khỏi pha, phần còn lại tuần hoàn theo nhịp tim. Đây là tiền đề của bước 06: trong tín hiệu đã lọc có thành phần lặp theo T0 để gấp.

**5.3 Yu et al. 2026 (`2026_yu_scg_cardiac_beamforming_fmcw`)**, "Non-contact seismocardiogram measurement and HRV analysis using cardiac beamforming with FMCW radar", Front. Physiol. 16:1733573, DOI 10.3389/fphys.2025.1733573. Đọc: trang 2-3 (đặt vấn đề), trang 6 (công thức 10-11).

> "respiration typically induces a displacement of approximately 3-12 mm, whereas the displacement due to cardiac activity" [src:2026_yu_scg_cardiac_beamforming_fmcw p.2]

> "is only about 0.1-0.5 mm. As a result, the heartbeat signal is easily masked by the respiratory signal and ambient noise." [src:2026_yu_scg_cardiac_beamforming_fmcw p.3]

Giải thích: cho biết vì sao phải lọc bỏ thở và gom nhiều nhịp: chuyển động tim chỉ bằng vài phần trăm chuyển động thở. Kết hợp với `MM_PER_RAD = λ/(4π) = 0.3835 mm/rad` của repo (`feature_extraction.py` dòng 131-132), chuyển động tim 0.1 đến 0.5 mm tương ứng 0.26 đến 1.3 rad, còn thở 3 đến 12 mm tương ứng 7.8 đến 31 rad: thở vượt xa miền pha nhỏ (mình tính từ công thức pha = 4π·dịch chuyển/λ với λ = 4.8198 mm).

> "resulting in a phase shift of 0.314 radians for a chest displacement of 0.1 mm induced by the heartbeat." [src:2026_yu_scg_cardiac_beamforming_fmcw p.6]

Giải thích: Yu tính ở 77 GHz (λ xấp xỉ 4 mm): 4π·0.1/4 = 0.314 rad. Repo ở khoảng 62 GHz (λ = 4.8198 mm) cho 0.26 rad với cùng 0.1 mm. Cùng công thức Δφ = 4πΔR/λ.

**5.4 Inan et al. 2015 (review BCG/SCG)**: toàn văn không truy cập được trong môi trường này. Kỹ thuật "trung bình đồng bộ theo nhịp để xem dạng sóng BCG/SCG" là kỹ thuật chuẩn trong tài liệu BCG/SCG (kiến thức chung, chưa đối chiếu toàn văn). Không có đoạn trích.

**5.5 Không tìm thấy đoạn trong các bài mở nói trực tiếp về** (a) gấp một cửa sổ 10 s theo T0 vào 40 ô pha, (b) căn pha bằng hài bậc 1, (c) tách kênh biên độ log RMS và độ tuần hoàn thành kênh riêng. Đây là thiết kế riêng của repo (bậc C cho các chi tiết này).

## 6. Khác biệt giữa bài báo và repo

| vấn đề | bài mở gần nhất | repo |
|---|---|---|
| mục đích ACF | PolyPulse: chọn range bin có tuần hoàn mạnh nhất | lấy chu kỳ T0 từ ACF trung bình qua 9 bin sau bin ngực, rồi gấp |
| dải lọc | PolyPulse: 0.5-10 Hz (tim, cổ), 0.7-4 Hz (đầu) | 0.7-20 Hz rồi 0.7-3 Hz |
| tín hiệu | PolyPulse: pha (đã bỏ thở bằng lọc) | `d`: độ lệch pha nhỏ có trọng số `|s|²` qua 12 kênh (không unwrap, không circle fit) |
| dùng T0 | PolyPulse: tìm bin/lag | gấp 40 ô pha, ra 3 kênh cho mạng |
| tín hiệu không phải sin | các bài SCG mô tả hình dạng nhịp | repo không phân đoạn từng nhịp ở bước này (bước 11 làm việc đó) |

## 7. Chưa xác minh / lưu ý

1. **Dấu của phép căn pha có vẻ ngược (lỗi cần tác giả xác nhận).** Docstring (dòng 266-267) nói sau `np.roll` hài bậc 1 của `reference` có pha 0. Dòng 296 dùng `shift = round(-angle / (2π) * 40)`. Với `np.fft.fft`, quay vòng tiến `s` ô làm pha hài bậc 1 giảm `2π s / 40`, nên muốn đưa pha về 0 phải dùng `+angle` (nếu dùng `-angle` thì pha sau cùng thành khoảng 2θ). Kiểm tra bằng số: với tín hiệu mẫu `cos(2πn/40 + θ) + 0.3 cos(4πn/40 + 1)`, θ = 0.5, 1.0, 2.0, -2.0, dấu hiện tại cho pha sau quay 0.97, 1.94, -2.24, 2.24 (xấp xỉ 2θ); dấu `+angle` cho 0.03, 0.06, -0.04, 0.04. Trên file thật, mình tính pha hài bậc 1 của `reference` từ `bsm` đã lưu: trị tuyệt đối trung bình 1.53 rad, lớn nhất 3.14 rad (nếu căn đúng thì phải gần 0); trên các cửa sổ mô phỏng với pha tim khác nhau, pha cũng không cố định. Tức dạng sóng kênh 0 có thể chưa được căn pha giữa các cửa sổ như tác giả mô tả. Mạng đã được huấn luyện với đúng dữ liệu này nên đầu ra triển khai nhất quán với huấn luyện; mình chỉ ghi lại điều lệch khỏi docstring, KHÔNG sửa code.
2. **Phép xấp xỉ pha nhỏ.** `d` dùng `Im[(z-s) conj(s)]/|s|²` coi `z - s` nhỏ so với `s` (s là trung bình 10 s). Với thở mm, độ lệch pha lên đến hàng chục rad nên xấp xỉ không đúng cho thành phần thở; bước lọc 0.7 Hz cắt thở nhưng không cắt phần méo phi tuyến (xem mô phỏng 3.7, suy luận). Code không kiểm tra điều kiện này.
3. **Chu kỳ gấp đôi** khi nhịp nhanh (mô phỏng: 100 nhịp/phút ra 2T). Chưa biết tần suất việc này trên dữ liệu thật vì T0 không được lưu trong file đặc trưng.
4. Pha 0 của ô pha là lúc bắt đầu cửa sổ, không phải mốc sinh lý; đối với một nhịp, các hài vẫn giữ quan hệ pha tương đối nhưng điểm bắt đầu tuỳ ý (trừ khi sửa căn pha ở mục 1).
5. T0 không lưu: chỉ có hình dạng, độ lớn, độ tuần hoàn; RR không được xuất ở đây.
6. Các số mô phỏng ở 3.7 do mình tạo, không đại diện cho dữ liệu người thật; mọi số "dữ liệu thật" ở trên đến từ file `20261105_Bao_lan1.npz` (một người, một lần đo).
