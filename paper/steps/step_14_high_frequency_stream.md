# Bước 14 — high-frequency-stream (stream `hf`)
> Mức chắc chắn tổng thể: C (phần "công suất phổ multitaper theo ô tần số" là kỹ thuật chuẩn của bước 05; riêng việc **chỉ lấy dải 50–100 Hz** làm một stream đầu vào cho mạng thì tôi không tìm thấy bài nào trong số đã đọc làm hoặc đề xuất điều đó; đây là thiết kế của repo)

## 1. Tóm tắt (vào → ra)
- **Vào**: `all_maps` của bước 05 (cùng một lượt `WindowMapComputer.compute`), hoặc `grid512` + `invalid` (khi đó lặp cả lượt). Bên trong: phần động `zd = z - s` của cửa sổ 10 s, shape `(B, 2000, 12, 18)` complex128; công suất multitaper `power` shape `(B, 800, 12, 18)` (800 bin FFT của đoạn 4 s).
- **Ra**: `hf`, shape `(nW, 12, 18, 40)` float32: log10 của công suất phổ (PSD) trong 40 ô tần số log trải trên **50–100 Hz**, cho từng kênh (12) và range bin (18). Không có NaN (đã kiểm tra).
- **Lưu ở**: `data/features/20261105_Bao_lan1.npz`, key `maps/<go>/hf`. Reading 0: `(146, 12, 18, 40)` float32; các reading khác `(30, 12, 18, 40)`.
- **Ai dùng**: `dbp-multistream-cnn` và `dbp-subbin-augmented-cnn` (recipes.py L106, L108). `dbp_extra_streams` ghép nó theo trục kênh cùng `bsm` và `xr` (hoặc `xr_rx`).

## 2. Bài toán cần giải
Mọi bản đồ khác của pipeline (m40, bsm, xr, xra) chỉ nhìn tới 50 Hz. Tần số lấy mẫu chậm (frame rate) là 200 Hz nên Nyquist = 100 Hz; dải 50–100 Hz là nửa trên của phổ mà repo có, tức nơi **không có** chuyển động cơ học của lồng ngực mà bài toán huyết áp quan tâm (hô hấp 0.1–0.6 Hz, tim 0.7–3 Hz; các dải band power của bộ chọn bin dừng ở 50 Hz, `MAP_BAND_EDGES_HZ`, feature_extraction.py L101).

Vậy `hf` đo cái gì? Tôi không tìm thấy đoạn nào trong repo hay trong bài báo giải thích. Các giả thuyết hợp lý, **tất cả là suy luận**:
1. **Sàn nhiễu theo từng kênh và từng range bin.** Phổ ở tần số cao nơi không có tín hiệu sinh lý chủ yếu là nhiễu nhiệt, nhiễu pha và lượng tử. Nó cho mạng một mức tham chiếu để biết tín hiệu 0.7–3 Hz mạnh hơn nền bao nhiêu (SNR tương đối).
2. **Rung cơ học / chuyển động nhanh của cơ thể hoặc môi trường.** Công suất bất thường ở 50–100 Hz có thể báo cửa sổ bị nhiễu bởi vật rung (quạt, thiết bị), hay cử động đột ngột.
3. **Độ mạnh phản xạ của bin.** Vì `zd` không được chuẩn hoá theo `|s|`, công suất nhiễu theo bin mang theo độ lớn tín hiệu phản xạ (bin gần radar và bin có thân người có công suất lớn hơn).

Dữ liệu thật (một recording, reading 0, 146 cửa sổ) ủng hộ điểm 3 và phần nào điểm 1:
- Trung bình `hf` (log10 PSD) theo range bin tuyệt đối 3..20: -0.57, -0.84, -1.08, -1.38, -1.42, -1.32, -0.94, -1.20, -1.57, -1.72, -1.87, -1.97, -2.03, -2.04, -2.05, -2.10, -2.14, -2.14. Tức giảm theo khoảng cách (chênh 1.6 bậc mười giữa bin 3 và bin 20), với một đỉnh nhô ở bin tuyệt đối 9 (-0.94), cũng là bin ngực của 144/146 cửa sổ.
- Trung bình theo ô tần số gần như phẳng: từ -1.43 (ô 0, 50 Hz) xuống -1.70 (ô 39, ~100 Hz), tức chênh ~0.27 bậc mười trên một quãng tám. Có một ô nhô ra: ô 35 (91.7–93.3 Hz) cao hơn trung bình của hai ô láng giềng 0.14 bậc mười; tôi không biết nguyên nhân (suy luận: một vạch nhiễu cố định; chưa kiểm tra).

Điều quan trọng cần nói thẳng: trong recording này, `hf` ở bin ngực tương quan **0.91** giữa các cửa sổ với trung bình `m40` ở 5 ô cao nhất (ô 35..39, ~23–50 Hz) cũng tại bin ngực, và chỉ 0.50 với các ô hô hấp (ô 0..11). Nghĩa là phần lớn biến thiên của `hf` giữa các cửa sổ là một mức công suất rộng băng dùng chung với phần cao của `m40`, không phải thông tin hoàn toàn độc lập. Cùng bin ngực, `m40` ô 39 trung bình -0.57 còn `hf` ô 0 trung bình -0.70: hai dải liền nhau gần như nối tiếp về mức. Mức đóng góp thêm của `hf` cho dự đoán huyết áp tôi không đo được.

Nếu bỏ bước này: mạng mất một "kênh nhiễu" ở dải trên 50 Hz; các mạng không dùng `hf` (`dbp-learned-bin-selector-cnn`) vẫn chạy bình thường, nên đây là đặc trưng tuỳ chọn.

## 3. Repo làm gì

### 3.1 Hằng số: 40 ô trên 50–100 Hz và ma trận ô

```python
# core/feature_extraction.py L93-95
CELL_EDGES_HZ = np.geomspace(0.1, 50.0, N_CELLS + 1)                 # legacy maps.CELLS
HF_CELL_EDGES_HZ = np.geomspace(50.0, 100.0 + 1e-6, N_CELLS + 1)     # high-frequency cells 50-100 Hz (Nyquist = 100 Hz)
CELL_CENTRES_HZ = np.sqrt(CELL_EDGES_HZ[:-1] * CELL_EDGES_HZ[1:])    # geometric centres, used to define the bands below
```

`HF_CELL_EDGES_HZ` chia 50–100 Hz thành 40 ô cách đều theo log (mỗi ô rộng tỉ lệ 2^(1/40) = 1.7%). Cận trên `100 + 1e-6` để bin Nyquist vào ô cuối: với 800 điểm FFT ở 200 Hz, `fftfreq` trả bin cuối ở -100 Hz, nhưng `cell_matrix` lấy `|f|` nên thành 100 Hz, mà ô cuối là nửa mở `[a, b)`; do đó cần cộng `1e-6`.

```python
# core/feature_extraction.py L184-195
def cell_matrix(freqs, edges):
    """(n_cells, n_freqs) averaging matrix over |f|: cell i = mean of the FFT bins with |f| in [edge_i, edge_{i+1}) (positive and
    negative frequencies folded). A cell without any bin takes the bin nearest to its centre."""
    fa = np.abs(freqs)
    matrix = np.zeros((len(edges) - 1, len(freqs)))
    for i in range(len(edges) - 1):
        member = (fa >= edges[i]) & (fa < edges[i + 1])
        if not member.any():
            member = np.zeros_like(fa, bool)
            member[np.argmin(np.abs(fa - 0.5 * (edges[i] + edges[i + 1])))] = True
        matrix[i] = member / member.sum()
    return matrix
```

`cell_matrix` gộp tần số dương và âm (lấy `|f|`) vì `zd` là **phức**, nên phổ của nó không đối xứng; gộp hai phía là trung bình công suất hai phía. Với độ phân giải 0.25 Hz: mỗi ô `hf` có 8 bin (ô 0), 10 bin (ô 20) hoặc 13 bin (ô 39) (kể cả hai phía), nên khác với `xr` ở bước 08: mọi ô đều có bin thật, không ô nào phải mượn bin gần nhất, và không có hiện tượng nhiều ô trùng một bin. Đã kiểm tra: số bin FFT mỗi ô của `CELLS_HF` từ 6 đến 14 (kể cả hai phía).

```python
# core/feature_extraction.py L212-217
_FREQ_DBP = np.fft.fftfreq(DBP_SEGMENT_FRAMES, 1 / FRAME_RATE_HZ)      # (800,) 0.25 Hz resolution
_FREQ_SBP = np.fft.fftfreq(WINDOW_FRAMES, 1 / FRAME_RATE_HZ)           # (2000,) 0.1 Hz resolution
CELLS_DBP = cell_matrix(_FREQ_DBP, CELL_EDGES_HZ)                      # (40, 800) m40
CELLS_DBP_POSITIVE = positive_cell_matrix(_FREQ_DBP, CELL_EDGES_HZ)    # (40, 800) coherencies
CELLS_HF = cell_matrix(_FREQ_DBP, HF_CELL_EDGES_HZ)                    # (40, 800) hf
CELLS_SBP = cell_matrix(_FREQ_SBP, CELL_EDGES_HZ)                      # (40, 2000) sbp_c40
```

### 3.2 Phổ multitaper của `zd` và hai dải cắt từ cùng `power`

```python
# core/feature_extraction.py L370-378
        z = torch.as_tensor(windows, device=self.device).to(torch.complex128)                  # (B, 2000, 12, nb)
        s = z.mean(1, keepdim=True)                                                             # (B, 1, 12, nb)
        zd = z - s
        spectra = self._segment_spectra(zd, DBP_SEGMENT_FRAMES, DBP_SEGMENT_HOP, self.dbp_tapers)   # (B, 12, 800, 12, nb)
        power = (spectra.abs() ** 2).mean(1)                                                    # (B, 800, 12, nb)
        del spectra
        m40 = torch.log10(torch.einsum("cf,nfib->nibc", self.cells_dbp, power) + 1e-12).to(torch.float32).cpu().numpy()
        out = dict(m40=m40, hf=torch.log10(torch.einsum("cf,nfib->nibc", self.cells_hf, power) + 1e-12)
                   .to(torch.float32).cpu().numpy())
```

- `s` = trung bình thời gian của cửa sổ (phần tĩnh); `zd = z - s`: phần động (phức).
- `_segment_spectra` (L329-341): với mỗi trong 3 taper DPSS (800 điểm, NW = 2) và mỗi trong 4 đoạn 4 s (hop 2 s), trừ trung bình đoạn, nhân taper, FFT, nhân `1/sqrt(fs * sum w^2)` để `|X|^2` là mật độ công suất (PSD). Có 3 x 4 = 12 phổ.
- `power`: trung bình 12 phổ `|X|^2`. Giữ trục 800 tần số, 12 kênh, 18 bin.
- `m40` dùng `CELLS_DBP` (0.1–50 Hz), `hf` dùng `CELLS_HF` (50–100 Hz) **trên cùng `power`**. Nghĩa là `hf` gần như miễn phí và dùng *đúng* phổ như `m40`, chỉ khác dải ô. `+1e-12` tránh log(0). Đầu ra là log10 của PSD, đơn vị tuỳ ý (ADC đã nhân hệ số bù IF).
- Khác với `xr`, `xra`: `hf` tính trên `zd` (phức, cả biên độ lẫn pha), không phải `pm` (chỉ phần pha), và giữ từng kênh riêng (12 kênh), không cộng kênh.

Công thức text:

    P_c,b(f) = mean_{12 phổ} |FFT(taper * (zd_seg - mean))|^2 / (fs * sum w^2)
    hf[c, b, k] = log10( mean_{|f| trong ô k của 50-100 Hz} P_c,b(f)  +  1e-12 ),   k = 0..39

### 3.3 Bước 14 chỉ chọn key

```python
# core/preprocessing_steps.py L436-438
    if all_maps is None:
        all_maps = _map_pass((grid512, None, None), invalid, duration_s, COARSE_READINGS, device)
    return _pick_maps(all_maps, invalid, duration_s, COARSE_READINGS, ("hf",))
```

Docstring (L432): "The common-motion maps pcr, xrp, ... of the research builder are not deployed."

## 4. Thuật toán gốc và tác dụng
**Ước lượng phổ công suất multitaper (Thomson)**, như bước 05, nhưng đọc dải 50–100 Hz. Ý tưởng: dùng K cửa sổ DPSS trực giao tối ưu về rò phổ trên cùng một đoạn để có K ước lượng gần độc lập của phổ, trung bình lại để giảm phương sai mà vẫn giữ rò phổ thấp. Tham số: đoạn 800 frame (4 s), hop 400, 4 đoạn mỗi cửa sổ 10 s, K = 3, NW = 2 (nửa băng thông 0.5 Hz), 12 phổ được trung bình, 40 ô log trên 50–100 Hz (L94).

Tác dụng so với cách đơn giản (ví dụ phương sai toàn tín hiệu sau lọc thông cao 50 Hz): cho **hình dạng phổ** trong dải đó (40 điểm) thay vì một con số, nên mạng có thể phân biệt nền phẳng (nhiễu trắng) với vạch (một nguồn rung cố định, như ô 35 ở trên).

## 5. Nguồn: đọc chỗ nào, bài nói gì
**Nói thẳng: không tìm thấy bài nào trong số đã đọc dùng hay đề xuất công suất phổ 50–100 Hz của tín hiệu radar làm đặc trưng.** Dưới đây chỉ là những đoạn gần với bài toán nền (nhiễu tần số cao và chuyển động nhỏ làm hỏng phép đo), không phải chứng minh cho `hf`.

### 5.1 Thomson 1982 (KEY `thomson1982`, toàn văn có)
Đọc: phần tóm tắt (trang 1), cho phần ước lượng multitaper (xem bước 05). Đoạn đáng trích:

> "In addition to the basic estimation procedure, we show its applicability to estimating coherence and polyspectra." [src:thomson1982 p.1]

Giải thích: Đây chỉ là câu nói về phạm vi bài, không liên quan trực tiếp tới 50–100 Hz; tôi đưa vào để chỉ rõ rằng thuật toán gốc của `hf` (phổ multitaper) là cùng một kỹ thuật đã dùng cho `xr`, và rằng bài của Thomson không bàn đến dải tần cụ thể nào của radar. Phần chi tiết về chọn taper và NW thuộc phạm vi bước 05; ở đây không lặp lại.

### 5.2 Pi-ViMo (KEY `2023_pi_vimo_zhang`, toàn văn có)
Đọc: Section 1 (trang 2) và Section 2.3.1 (trang 8).

> "Even conscious or unconscious small movements such as body sway, head turning, leg shaking during sitting or standing (called micro-level random body movements (micro-RBM)) can introduce large noise in displacement measurements" [src:2023_pi_vimo_zhang p.2]

Giải thích: bài nói rằng chuyển động nhỏ ngẫu nhiên của cơ thể là nguồn nhiễu lớn cho phép đo dịch chuyển. Chúng có thể có thành phần tần số cao trong tín hiệu radar; `hf` là một cách (suy luận) để mạng nhận ra các cửa sổ như vậy. Bài **không** nói chúng nằm ở 50–100 Hz.

> "The authors in [19] investigated the maximum phase coherence in a selected band (MPCB) by removing prior the drift and high-frequency noise." [src:2023_pi_vimo_zhang p.8]

Giải thích: trong nghiên cứu chuyển động ngực mà Pi-ViMo trích, tiền xử lý **loại bỏ** nhiễu tần số cao (và trôi). Cách làm phổ biến là coi dải cao là nhiễu cần bỏ. Repo thì làm ngược lại với dải 50–100 Hz: giữ nó làm một đặc trưng. Đây là khác biệt cần ghi nhận (mục 6).

> "Leg shaking, though at a high frequency, generates chest displacement patterns different from cardiac activities, and can be suppressed by template matching." [src:2023_pi_vimo_zhang p.18]

Giải thích: Pi-ViMo thấy rung chân (tần số cao) tạo ra dao động ngực khác nhịp tim, và dùng template matching để loại. Nó không nêu số Hz và không dùng phổ dải cao làm đặc trưng.

### 5.3 Yu et al. 2026 (KEY `2026_yu_scg_cardiac_beamforming_fmcw`)
Đọc: phần mở đầu (trang 2–3).

> "As a result, the heartbeat signal is easily masked by the respiratory signal and ambient noise." [src:2026_yu_scg_cardiac_beamforming_fmcw p.3]

Giải thích: bài nói tín hiệu tim bị che bởi hô hấp và nhiễu môi trường (displacement tim 0.1–0.5 mm theo bài). Nhiễu nền là bài toán thật; `hf` có thể giúp mạng ước lượng mức nhiễu nền (suy luận), nhưng bài không đo nhiễu bằng phổ 50–100 Hz.

### 5.4 Nguồn không đọc được / không liên quan
- ars2026_envelope: đã đọc, bài dùng envelope Hilbert của tín hiệu pha ở một bin; không có công suất dải 50–100 Hz.
- `ti_iwr6843_ds` có các thông số nhiễu pha (ở lệch 1 kHz–1 MHz) và noise figure; chúng tính theo độ lệch tần số trong **fast-time** (trong chirp), không phải tần số slow-time 50–100 Hz của `hf`, nên tôi không dùng làm căn cứ.
- Carter-Knapp-Nuttall 1973, Choi 2021: không liên quan bước này.

## 6. Khác biệt giữa bài báo và repo
- Các bài đã đọc **loại** nhiễu tần số cao khỏi tín hiệu; repo **giữ** nó như một kênh vào (50–100 Hz) cho mạng.
- Không bài nào nói tới giới hạn 100 Hz (Nyquist ở frame rate 200 Hz); đây là hệ quả của cấu hình radar của repo.
- Khác `m40` ở chỗ chỉ khác dải ô (cùng `power`); khác `xr`/`xra` ở chỗ không cộng kênh và dùng `zd` phức.

## 7. Chưa xác minh / lưu ý
- Mục đích thiết kế của `hf` không có trong code hay tài liệu đọc được; mọi giải thích ở mục 2 là suy luận.
- Mức đóng góp độc lập của `hf`: trong một recording, tương quan 0.91 với phần cao của `m40` tại bin ngực cho thấy nhiều thông tin trùng lặp; chưa có thí nghiệm bỏ `hf` ra khỏi mạng trong tay.
- Ô 35 (91.7–93.3 Hz) nhô lên 0.14 bậc mười ở recording này; chưa biết có lặp lại ở các recording khác không.
- Các con số lấy từ `20261105_Bao_lan1`, reading 0.
- Độ phân giải FFT 0.25 Hz và nửa băng thông taper 0.5 Hz (NW = 2, đoạn 4 s) cùng cỡ với độ rộng một ô `hf` (0.87 Hz ở ô đầu đến 1.72 Hz ở ô cuối); vì vậy các ô kề nhau liên quan với nhau do rò taper (suy luận từ NW = 2).
