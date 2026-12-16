# Bước 05 — selection-maps (m40, chest, sbp_c40)
> Mức chắc chắn tổng thể: B. Phân rã theo thành phần: multitaper/DPSS = A (dùng đúng kỹ thuật của Thomson 1982, nhưng bỏ phần trọng số thích nghi); 40 ô tần số log = B (ý tưởng "chia tần số theo log", bài gốc Brown 1991 không truy cập được); chọn bin ngực bằng công suất băng thở = B (cùng bài toán chọn range bin trong Pi-ViMo, tiêu chí khác); phase modulation `pm` = B (tuyến tính hoá của giải điều chế arctangent, nhưng tâm tham chiếu và đơn vị khác); Hadamard 4x4 trên 4 RX = C (chỉ giống về toán học với mã Hadamard của TI/Hamidi, mục đích khác).

Đây là bước nặng nhất của tiền xử lý: ba mảng của nó (`m40`, `chest`, `sbp_c40`) là đầu vào chính của gần như toàn bộ các mạng bản đồ (map network) và là nơi sinh ra bin ngực mà nhiều bước sau dùng (06, 08, 09, 13, 20, 23). File này giải thích riêng từng phần (a) multitaper/DPSS, (b) 40 ô log, (c) chọn bin ngực, (d) phase modulation, (e) Hadamard trên RX.

## 1. Tóm tắt (vào → ra)

| mục | giá trị |
|---|---|
| đầu vào | `grid512 (n, 12, 42) complex64` (bước 01), `invalid (n,) bool`, `duration_s` (None = bố cục huấn luyện) |
| bên trong | reading đã điền frame lỗi `(n, 12, 18) complex64` (18 bin tuyệt đối 3..20, đã nhân bù high-pass IF); từng cửa sổ 10 s: `z (B, 2000, 12, 18) complex128` |
| đầu ra | `m40 (nW, 12, 18, 40) float32`; `chest (nW,) int64`; `sbp_c40 (nW, 12, 18, 40) float32` (chỉ ở các reading có bản đồ SBP); `start_s (nW,) float64`; kèm `all_maps` (kết quả đầy đủ của một lượt tính, cho bước 08, 09, 13, 14) |
| reading | 0, -1, +1 (lưới 512). Reading mịn ±3, ±4, ±5 dùng cùng hàm ở bước 15 |
| lưu ở đâu | `maps/<go>/m40`, `maps/<go>/chest`, `maps/<go>/sbp_c40` trong `data/features/<recording>.npz` |

Số thật từ file `data/features/20261105_Bao_lan1.npz` (mình in bằng `python -I`):

| key | shape | dtype |
|---|---|---|
| `maps/0/m40` | (146, 12, 18, 40) | float32 |
| `maps/0/chest` | (146,) | int64 |
| `maps/0/sbp_c40` | (146, 12, 18, 40) | float32 |
| `maps/-1/m40`, `maps/1/m40` | (30, 12, 18, 40) | float32 |
| `maps/-1/sbp_c40`, `maps/1/sbp_c40` | (30, 12, 18, 40) | float32 |
| `maps/3/m40` (reading mịn) | (30, 12, 18, 40) | float32; không có `sbp_c40` trong file huấn luyện này |

146 cửa sổ của reading 0 là bước 2 s trên 5 phút; 30 cửa sổ của reading khác là bước 10 s. Trong file này không có NaN ở `m40` hay `sbp_c40`; `m40` nằm trong [-2.52, 5.75] (tức khoảng 8.3 bậc độ lớn công suất), `sbp_c40` trong [-2.93, 5.79]. Giá trị `chest` của reading 0: bin 9 ở 144 cửa sổ, bin 8 ở 2 cửa sổ. Một bin rộng 4.683 cm nên bin 9 ứng với khoảng 42 cm tính từ radar (9 x 4.683 = 42.1 cm).

Các trục của `m40`: (cửa sổ, 12 kênh ảo = 3 khe TX x 4 RX theo thứ tự `khe TX x 4 + RX`, 18 range bin tuyệt đối 3..20, 40 ô tần số). Thứ tự khe TX là TX1, TX3, TX2 (docstring đầu `feature_extraction.py`).

Mô hình luồng dữ liệu:

```
grid512 (n,12,42) --chọn cột bin 3..20, bù high-pass, điền frame lỗi--> z (n,12,18)
   --cắt cửa sổ 2000 frame--> z (2000,12,18)
        s  = mean_t z                       (phasor tĩnh)
        zd = z - s                          (phần động)
        pm = Im[zd conj(s)] / |s|           (phần điều chế pha)
   m40     = log10( 40 ô( phổ multitaper 4 s, K=3, NW=2 của zd ) )
   chest   = argmax_{bin 6..16}( công suất 0.1-0.6 Hz của m40 )
   sbp_c40 = log10( 40 ô( phổ multitaper 10 s, K=5, NW=3 của Hadamard_RX(pm) ) )
```

## 2. Bài toán cần giải

Radar IWR6843AOP phát chirp, mỗi frame cho một ảnh khoảng cách (range FFT); sau bước 01 ta có, cho mỗi một trong 12 kênh ảo và mỗi range bin, một chuỗi số phức `z(t)` lấy mẫu 200 lần/giây. Trong chuỗi đó có:
- một phần tĩnh (tường, ghế, thành phần đứng yên của cơ thể, rò rỉ TX-RX): gần như hằng số phức;
- thở: chuyển động ngực vài mm, tần số khoảng 0.1 đến 0.6 Hz;
- tim: chuyển động cỡ 0.1 đến 0.5 mm, tần số cơ bản 0.8 đến 3 Hz cùng các hài; sóng SCG (seismocardiogram) và rung van có thể lên hàng chục Hz;
- nhiễu nhiệt và chuyển động cơ thể.

Mạng nơ-ron cần một đầu vào có kích thước cố định, mang thông tin về "cơ thể đang rung với những tần số nào, ở khoảng cách nào, trên kênh nào" mà không phụ thuộc thời điểm bắt đầu cửa sổ. Phổ công suất đáp ứng đúng nhu cầu đó: nó bỏ pha tuyệt đối (ngẫu nhiên giữa các lần đo) nhưng giữ năng lượng theo tần số. Vì vậy bước 05 biến `(2000, 12, 18)` số phức thành `(12, 18, 40)` số thực: 40 ô tần số cho mỗi kênh và mỗi bin.

Bước này phải giải cùng lúc bốn việc:
1. Ước lượng phổ từ một đoạn NGẮN (4 s hoặc 10 s) có khoảng động rất lớn (công suất thở lớn hơn công suất ở 46 Hz hơn 10^5 lần trong dữ liệu thật, xem bảng ở mục 4b) mà không để thở "rò" sang các tần số khác, và có phương sai thấp.
2. Nén hàng trăm hoặc hàng nghìn bin FFT thành 40 số sao cho mọi dải sinh lý đều được đại diện.
3. Tìm bin ngực (range bin chứa thành ngực) vì sao ngực mới mang tín hiệu huyết áp; các bin xa hơn hay gần hơn chủ yếu là nhiễu hoặc tường.
4. Dựng một bản đồ thứ hai (`sbp_c40`) tập trung vào thành phần điều chế pha, có độ phân giải tần số cao hơn, tận dụng 4 RX của mỗi TX.

Nếu bỏ bước này, mạng không còn phổ nào để đọc; nếu giữ phổ nhưng dùng một cửa sổ đơn giản, phổ sẽ nhiễu (độ lệch chuẩn của log phổ khoảng 0.56 thay vì 0.16 trong mô phỏng ở mục 4a) và có rò rỉ.

## 3. Repo làm gì

**3.1 Hàm bao `step_05_selection_maps`.** Nó chạy MỘT lượt tính cho cả họ bản đồ rồi chỉ trả về ba khoá.

```python
# core/preprocessing_steps.py L283-300
def step_05_selection_maps(grid512, invalid, duration_s=None, device="cpu"):
    """Step 05 selection-maps: DBP map m40, chest bin and SBP map sbp_c40 of the readings 0, -1, +1.

    Maths: s = window mean, zd = z - s.  m40 = log10 of 40 log-frequency cells (0.1-50 Hz) of the multitaper power (4-s segments, DPSS K=3, NW=2)
    of zd.  sbp_c40: same cells for the phase-modulation part Im[zd conj(s)] / |s|, Hadamard over the 4 RX, one 10-s segment, 5 tapers.
    chest = argmax over bins 6..16 of the 0.1-0.6 Hz power of m40.
    INPUTS   grid512 (n, 12, 42) complex64 (step 01), invalid (n,) bool, duration_s (None = training layout), device ("cpu" is the reference).
    OUTPUTS  maps[go]["m40"]     (nW, 12, 18, 40) float32     go in 0, -1, 1
             maps[go]["chest"]   (nW,) int  absolute chest bin
             maps[go]["sbp_c40"] (nW, 12, 18, 40) float32     only for the readings of `_sbp_readings(duration_s)`
             start_s[go]         (nW,) float64 seconds
             all_maps[go]        the complete result of the pass (m40, hf, xr, xra, xr_rx, xra_rx, bsm, chest, sbp_c40): the steps
                                 08, 09, 13, 14 take their keys from it instead of repeating the pass (step 06 needs only m40).
    Calls    feature_extraction.compute_window_maps (-> WindowMapComputer.compute).   Research cache: runs_5min/rsel/cache/maps."""
    all_maps = _map_pass((grid512, None, None), invalid, duration_s, COARSE_READINGS, device)
    out = _pick_maps(all_maps, invalid, duration_s, COARSE_READINGS, ("m40", "chest", "sbp_c40"))
    out["all_maps"] = all_maps
    return out
```

Giải thích: dòng 297 gọi `_map_pass(...)` với `COARSE_READINGS = (0, -1, 1)`; dòng 298 chọn ba khoá `m40, chest, sbp_c40`; dòng 299 đính kèm toàn bộ `all_maps` (còn có `hf, xr, xra, xr_rx, xra_rx, bsm`), để các bước 08, 09, 13, 14 lấy từ đó mà không tính lại phổ. Docstring dòng 286-288 là bản tóm tắt công thức.

`_map_pass` điền frame lỗi, cắt cửa sổ, quyết định reading nào có SBP map:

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

Giải thích: dòng 159 tạo reading đã điền (nội suy tuyến tính qua frame lỗi); dòng 160 tính các điểm bắt đầu cửa sổ (đo: 0, 10, 20 s; huấn luyện: bước 2 s cho reading 0 và 10 s cho reading khác); dòng 161 chọn các reading có `sbp_c40` (huấn luyện: 0, -1, +1; đo 10 s: 5 reading, đo 20/30 s: 3 reading, theo `deployed_needs`); dòng 162 gọi `fe.compute_window_maps`, trong đó lớp `WindowMapComputer` tính theo lô 9 cửa sổ bằng float64.

**3.2 Hằng số: ô tần số, taper, ma trận Hadamard.**

```python
# core/feature_extraction.py L93-95
CELL_EDGES_HZ = np.geomspace(0.1, 50.0, N_CELLS + 1)                 # legacy maps.CELLS
HF_CELL_EDGES_HZ = np.geomspace(50.0, 100.0 + 1e-6, N_CELLS + 1)     # high-frequency cells 50-100 Hz (Nyquist = 100 Hz)
CELL_CENTRES_HZ = np.sqrt(CELL_EDGES_HZ[:-1] * CELL_EDGES_HZ[1:])    # geometric centres, used to define the bands below
```

Giải thích: 41 biên `geomspace(0.1, 50, 41)` tạo 40 ô, mỗi ô rộng hơn ô trước một tỉ lệ cố định `(50/0.1)^(1/40) = 1.168` (ô đầu 0.100 đến 0.117 Hz; ô cuối 42.8 đến 50.0 Hz). `CELL_CENTRES_HZ` là tâm hình học của từng ô, dùng để quyết định ô nào thuộc băng nào (ví dụ băng thở).

```python
# core/feature_extraction.py L97-100
CHEST_GATE_BINS = (6, 16)                            # the chest must lie in absolute bins 6..16 (0.28-0.75 m)
SEARCH_REGION_BINS = (4, 20)                         # crop is clamped into absolute bins 4..20 ("far limit" = bin 20)

BREATHING_BAND_HZ = (0.1, 0.6)
```

```python
# core/feature_extraction.py L103-108
DBP_SEGMENT_FRAMES, DBP_SEGMENT_HOP = 800, 400       # 4-s segments, 2-s hop -> 4 segments in a 10-s window
DBP_TAPERS = sps.windows.dpss(800, 2.0, 3)           # (3, 800) DPSS tapers, NW = 2
SBP_TAPERS = sps.windows.dpss(2000, 3.0, 5)          # (5, 2000) DPSS tapers, NW = 3

# 4 x 4 Hadamard matrix (/ 2) over the 4 RX of one TX, rows (1,1,1,1), (1,-1,1,-1), (1,1,-1,-1), (1,-1,-1,1)
HADAMARD_RX = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], np.float32) / 2
```

Giải thích: `DBP_TAPERS = dpss(800, 2.0, 3)` là 3 cửa sổ DPSS dài 800 mẫu (4 s) với tích thời gian x băng thông NW = 2; `SBP_TAPERS = dpss(2000, 3.0, 5)` là 5 cửa sổ dài 2000 mẫu (10 s) với NW = 3. `HADAMARD_RX` là ma trận Hadamard 4x4 chia 2, dùng cho SBP. Mình in ra: `DBP_TAPERS` hình `(3, 800)`, `SBP_TAPERS` hình `(5, 2000)`, cả hai float64; tổng bình phương mỗi taper bằng 1.0 (chuẩn hoá năng lượng); `HADAMARD_RX @ HADAMARD_RX.T` đúng bằng ma trận đơn vị 4x4.

**3.3 Phổ multitaper cho từng đoạn.**

```python
# core/feature_extraction.py L329-341
    def _segment_spectra(self, x, segment_frames, hop, tapers):
        """x (B, T, ...) real or complex -> (B, K * n_seg, segment_frames, ...) tapered FFTs of the mean-removed segments.
        Taper-major order (all segments of taper 0, then taper 1, ...). Scaled by 1 / sqrt(fs * sum w^2) so that |X|^2 is a PSD."""
        starts = range(0, x.shape[1] - segment_frames + 1, hop)
        out = []
        for w in tapers:
            scale = 1.0 / torch.sqrt(FRAME_RATE_HZ * (w ** 2).sum())
            w_view = w.view(1, -1, *([1] * (x.ndim - 2)))
            for a in starts:
                seg = x[:, a:a + segment_frames]
                seg = seg - seg.mean(1, keepdim=True)
                out.append(torch.fft.fft(seg * w_view, dim=1) * scale)
        return torch.stack(out, 1)
```

Giải thích: với mỗi taper `w` và mỗi đoạn bắt đầu tại `a` (`starts = 0, hop, 2 hop, ...`), hàm (i) cắt đoạn `seg`, (ii) trừ trung bình của đoạn, (iii) nhân với taper, (iv) FFT theo thời gian, (v) nhân hệ số `1/sqrt(fs Σw²)` để `|X|²` là mật độ phổ công suất (PSD, đơn vị công suất/Hz). Đầu ra xếp chồng trên trục thứ hai: `K x số đoạn` phổ độc lập (gần độc lập, xem 4a). Với DBP: 3 taper x 4 đoạn (đoạn dài 800 mẫu, bước 400 mẫu = 2 s, đoạn bắt đầu tại 0, 400, 800, 1200) = 12 phổ. Với SBP: 5 taper x 1 đoạn (dài 2000, bước 2000) = 5 phổ.

**3.4 Ma trận ô tần số: FFT bin thành 40 ô.**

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

Giải thích: hàng `i` của ma trận là phép TRUNG BÌNH các bin FFT có |f| thuộc `[edge_i, edge_{i+1})` (tần số dương và âm gộp vào nhau vì lấy |f|). Nếu ô không chứa bin FFT nào (xảy ra ở ô thấp vì độ phân giải FFT thô, dòng 191-193), ô lấy bin gần tâm ô nhất. Hậu quả của dòng 191-193 xem bảng ở 4b và lưu ý 1 ở mục 7.

**3.5 Tính `m40` (DBP map).** Trong `WindowMapComputer.compute`:

```python
# core/feature_extraction.py L370-379
        z = torch.as_tensor(windows, device=self.device).to(torch.complex128)                  # (B, 2000, 12, nb)
        s = z.mean(1, keepdim=True)                                                             # (B, 1, 12, nb)
        zd = z - s
        spectra = self._segment_spectra(zd, DBP_SEGMENT_FRAMES, DBP_SEGMENT_HOP, self.dbp_tapers)   # (B, 12, 800, 12, nb)
        power = (spectra.abs() ** 2).mean(1)                                                    # (B, 800, 12, nb)
        del spectra
        m40 = torch.log10(torch.einsum("cf,nfib->nibc", self.cells_dbp, power) + 1e-12).to(torch.float32).cpu().numpy()
        out = dict(m40=m40, hf=torch.log10(torch.einsum("cf,nfib->nibc", self.cells_hf, power) + 1e-12)
                   .to(torch.float32).cpu().numpy())
        chest_bin, _ = detect_chest(m40, WINDOW_BINS)
```

Giải thích:
- Dòng 371: `s` = trung bình thời gian trên 2000 frame của từng (kênh, bin): phasor tĩnh.
- Dòng 372: `zd = z - s`: phần động (số phức).
- Dòng 373-374: phổ multitaper 4 s của `zd`, rồi trung bình công suất qua 12 phổ (3 taper x 4 đoạn): `P(f) = (1/12) Σ |FFT(w_k · (zd_seg - mean))|² / (fs Σ w_k²)`. Đây là ước lượng phổ multitaper (Thomson) kèm trung bình Welch (đoạn chồng 50%), nhưng với trọng số bằng nhau (không phải trọng số thích nghi, xem 4a).
- Dòng 376: nhân ma trận ô `cells_dbp (40, 800)` với `power (B, 800, 12, 18)`, rồi `log10(... + 1e-12)`. Tức `m40 = log10( trung bình tuyến tính của PSD trong ô + 1e-12 )`: trung bình tuyến tính trước, log sau. Hằng `1e-12` chỉ chặn log(0); giá trị nhỏ nhất thật là 10^-2.52, lớn hơn 1e-12 rất nhiều nên không ảnh hưởng.
- Dòng 379: `chest_bin` phát hiện trên `m40` (xem 4c).

**3.6 Tính bin ngực.**

```python
# core/feature_extraction.py L228-231
def band_log_power(maps, band_hz):
    """log10 of the channel-mean, cell-mean LINEAR power of a band. maps (n, 12, R, 40) log10 power -> (n, R) float64."""
    return np.log10(np.mean(10.0 ** maps[..., band_cells(*band_hz)].astype(np.float64), axis=(1, 3)) + 1e-30)

```

```python
# core/feature_extraction.py L240-252
    bins = np.asarray(bins)
    r = band_log_power(maps, BREATHING_BAND_HZ)
    allowed = (bins >= gate[0]) & (bins <= gate[1])
    j = np.argmax(np.where(allowed[None], r, -np.inf), 1)
    centre = bins[j].astype(float)
    rows = np.arange(len(j))
    left = r[rows, np.clip(j - 1, 0, len(bins) - 1)]
    peak = r[rows, j]
    right = r[rows, np.clip(j + 1, 0, len(bins) - 1)]
    den = left - 2 * peak + right
    ok = np.abs(den) > 1e-9
    d = np.where(ok, 0.5 * (left - right) / np.where(ok, den, 1.0), 0.0)
    return bins[j].astype(int), centre + np.clip(d, -0.5, 0.5)
```

Giải thích: `band_log_power` lấy `10 ** m40` (về công suất tuyến tính), trung bình qua 12 kênh và các ô có tâm trong 0.1 đến 0.6 Hz (ô 0 đến 11, mình kiểm tra: tâm ô 11 là 0.597 Hz), rồi `log10`: đó là `r(b)` cho 18 bin. `detect_chest` (dòng 240-252) chỉ cho phép bin trong `CHEST_GATE_BINS = (6, 16)` (dòng 242-243: `argmax` trên các bin được phép), lấy `argmax`, rồi nội suy parabol qua 3 điểm `r(j-1), r(j), r(j+1)` để có bin phân số (dòng 246-252; độ lệch kẹp trong ±0.5). Giá trị lưu ở khoá `chest` là bin nguyên (`bins[j]`); bin phân số `chest_frac` dùng sau, trong `map_inputs.py` (kênh vị trí).

**3.7 Tính `sbp_c40` (SBP map).**

```python
# core/feature_extraction.py L381-381
        pm = (zd * torch.conj(s) / (s.abs() + 1e-12)).imag                                      # (B, 2000, 12, nb) real
```

```python
# core/feature_extraction.py L411-421
        # SBP map: Hadamard over the 4 RX of each TX, ONE 10-s segment, 5 DPSS tapers
        if sbp_mask is not None and np.any(sbp_mask):
            chosen = torch.as_tensor(np.nonzero(sbp_mask)[0], device=self.device)
            p = pm[chosen]                                                                      # (b, 2000, 12, nb)
            nb = p.shape[-1]
            p = torch.einsum("kr,xntrb->xntkb", self.hadamard, p.reshape(len(chosen), p.shape[1], 3, 4, nb)).reshape(p.shape)
            sbp_power = (self._segment_spectra(p, WINDOW_FRAMES, WINDOW_FRAMES, self.sbp_tapers).abs() ** 2).mean(1)   # (b, 2000, 12, nb)
            sbp = np.full((B, N_CHANNELS, nb, N_CELLS), np.nan, np.float32)
            sbp[np.nonzero(sbp_mask)[0]] = torch.log10(torch.einsum("cf,nfib->nibc", self.cells_sbp, sbp_power) + 1e-12) \
                .to(torch.float32).cpu().numpy()
            out["sbp_c40"] = sbp
```

Giải thích:
- Dòng 381: `pm = Im[ zd · conj(s) / (|s| + 1e-12) ]`, phần điều chế pha (xem 4d). Hình `(B, 2000, 12, 18)` thực.
- Dòng 414-416: chỉ các cửa sổ thuộc reading có SBP map (`sbp_mask`); `p.reshape(b, 2000, 3, 4, nb)` tách 12 kênh thành `(3 TX, 4 RX)`; `einsum("kr,xntrb->xntkb")` nhân `HADAMARD_RX (4x4)` lên trục RX trong MIỀN THỜI GIAN, rồi `reshape` về `(b, 2000, 12, nb)`. Kênh `c = TX x 4 + k` bây giờ là tổ hợp Hadamard thứ `k` của 4 RX của TX đó.
- Dòng 417: `_segment_spectra(p, 2000, 2000, sbp_tapers)`: MỘT đoạn 10 s, 5 taper, rồi trung bình công suất.
- Dòng 419-420: ma trận ô `cells_sbp (40, 2000)` (độ phân giải 0.1 Hz) rồi `log10(... + 1e-12)`.
- Ở các cửa sổ không có SBP map, giá trị là NaN (dòng 418: `np.full(..., np.nan)`), sau đó `compute_window_maps` bỏ khoá này cho reading không cần (dòng 448 của hàm đó: `if key != "sbp_c40" or go in sbp_set`).

Số thật: trên file mẫu, bin ngực phát hiện từ `sbp_c40` (cách mà mạng SBP dùng, xem `map_inputs.sbp_map_input`) trùng với `chest` lưu (phát hiện từ `m40`) ở 136/146 cửa sổ (93.2%); 9 cửa sổ lệch +1 bin, 1 cửa sổ lệch -1 bin (mình tính bằng `detect_chest(sbp_c40)` so với `maps/0/chest`).

## 4. Thuật toán gốc và tác dụng (từng phần)

### 4a. Vì sao multitaper / DPSS

**Bài toán.** Ta có đoạn chuỗi hữu hạn N mẫu của một quá trình dừng. Ước lượng phổ trực tiếp: cắt đoạn, nhân cửa sổ `D`, FFT, lấy bình phương (periodogram). Hai bệnh kinh điển: (1) rò rỉ phổ (spectral leakage): cắt đột ngột thành hàm chữ nhật làm năng lượng của một thành phần mạnh (thở) rò sang các tần số xa, che các thành phần yếu (tim, rung van); (2) phương sai: periodogram của một đoạn ngắn có độ lệch chuẩn bằng chính giá trị phổ (phân phối chi bình phương 2 bậc tự do), và nó KHÔNG giảm khi tăng N (kiến thức chung). Thường người ta xử lý bằng hai bước độc lập: chọn cửa sổ để giảm rò rỉ, rồi làm trơn/trung bình để giảm phương sai. Mỗi bước có giá: cửa sổ làm mất thông tin ở hai đầu đoạn, làm trơn làm mất độ phân giải.

**Ý tưởng của Thomson (1982).** Dùng NHIỀU cửa sổ trực giao với nhau, là các dãy DPSS (discrete prolate spheroidal sequences, Slepian 1978). Với độ dài N và nửa băng thông W cho trước, DPSS thứ 0 là dãy có phần năng lượng tập trung lớn nhất trong băng `(f - W, f + W)`; DPSS thứ k là dãy trực giao với các dãy trước đó, cũng tập trung nhất có thể. Mỗi cửa sổ cho một "eigenspectrum" riêng; các eigenspectrum gần như không tương quan nhau, nên trung bình chúng giảm phương sai mà không cần làm trơn thêm; và vì các cửa sổ bậc cao nhìn vào hai đầu đoạn, chúng lấy lại thông tin mà cửa sổ bậc 0 bỏ qua. Thomson còn đề xuất trọng số thích nghi cho từng eigenspectrum và từng tần số.

**Tham số trong repo và ý nghĩa.**
- DBP: đoạn N = 800 mẫu (4 s ở 200 Hz), NW = 2, K = 3. Nửa băng thông `W = NW / (N / fs) = 2 / 4 s = 0.5 Hz`, tức độ phân giải làm trơn khoảng 1.0 Hz toàn băng; khoảng cách bin FFT là 1 / 4 s = 0.25 Hz.
- SBP: đoạn N = 2000 mẫu (10 s), NW = 3, K = 5. `W = 3 / 10 s = 0.3 Hz` (băng 0.6 Hz); bin FFT cách 0.1 Hz.
- Số taper K = 2NW - 1 ở cả hai. Hệ số tập trung năng lượng (eigenvalue) mình lấy từ `scipy.signal.windows.dpss(..., return_ratios=True)`: DBP (800, NW = 2): 0.99994, 0.99756, 0.95939 và taper thứ tư (nếu dùng K = 4) chỉ 0.72175; SBP (2000, NW = 3): 0.9999999, 0.99999, 0.99971, 0.99491, 0.94614 và taper thứ sáu 0.70781. Tức repo dừng đúng ở taper cuối còn có hơn 94% năng lượng trong băng; taper tiếp theo sẽ rò 28 đến 29% năng lượng ra ngoài băng.
- DBP dùng thêm trung bình Welch: 4 đoạn gối nhau 50%.

**Điều nó cho mà cách đơn giản hơn không cho.** Mình thử trên nhiễu trắng phức (400 lần thử, `std` của `log10` PSD tại MỘT bin FFT; script trong thư mục tạm, KHÔNG nằm trong repo; mô phỏng nhiễu trắng, không phải dữ liệu thật):

| ước lượng | độ lệch chuẩn của log10 PSD | số bậc tự do tương đương |
|---|---|---|
| periodogram 4 s, cửa sổ Hann, 1 đoạn | 0.557 (lý thuyết chi bình phương 2 bậc: 0.557) | 2 |
| Welch, Hann, 4 đoạn gối 50% | 0.235 | khoảng 6.8 |
| DPSS 3 taper, 1 đoạn 4 s | 0.272 | khoảng 5.1 |
| m40 của repo (3 taper x 4 đoạn gối 50%) | 0.160 | khoảng 14.7 (danh nghĩa 24) |
| SBP: 5 taper, 1 đoạn 10 s, tín hiệu thực | 0.204 (lý thuyết 10 bậc: 0.194) | khoảng 10 |
| SBP: Hann 10 s, 1 đoạn | 0.554 | 2 |

(Bậc tự do tương đương tính từ `std(log10 P) ≈ 0.4343 sqrt(2 / ν)`, chỉ đúng gần đúng cho ν lớn.) Vậy ở cùng độ phân giải cỡ 1 Hz, `m40` có độ lệch chuẩn log nhỏ hơn Welch/Hann khoảng 32% (0.160 so với 0.235) trong điều kiện nhiễu trắng. Bậc tự do thực (14.7) thấp hơn danh nghĩa (24) vì các đoạn gối nhau 50% tương quan nhau.

**Một điểm DPSS KHÔNG tốt hơn, mình đo được.** Với một đường tần số mạnh (giả lập thở, 0.33 Hz, không rơi vào bin FFT) trong đoạn 4 s, độ rò (dB so với đỉnh) tại 2, 5, 10, 20, 40 Hz là:

| cửa sổ | 2 Hz | 5 Hz | 10 Hz | 20 Hz | 40 Hz |
|---|---|---|---|---|---|
| chữ nhật | -26.4 | -35.3 | -41.6 | -47.7 | -53.3 |
| Hann | -60.0 | -86.7 | -105.3 | -123.4 | -141.5 |
| DPSS k=0 | -55.9 | -65.0 | -71.8 | -78.2 | -84.1 |
| DPSS k=1 | -76.9 | -56.6 | -61.0 | -66.3 | -71.6 |
| DPSS k=2 | -27.7 | -37.6 | -44.1 | -50.3 | -56.1 |
| trung bình 3 taper (repo, 1 đoạn) | -30.1 | -39.9 | -46.5 | -52.7 | -58.4 |

Tức taper bậc 2 (eigenvalue 0.959) rò xa gần như bằng cửa sổ chữ nhật, và vì trung bình có trọng số bằng nhau nên nó chi phối rò rỉ xa của `m40`. Cửa sổ Hann ở xa còn tốt hơn nhiều. Đây chính là điều Thomson xử lý bằng trọng số thích nghi (bậc cao bị hạ trọng số ở nơi phổ nhỏ, xem 5.1), mà repo KHÔNG làm. DPSS có lợi thế khác: dải trong băng tập trung và hiệu suất phương sai (mục 5.1), nhưng với khoảng động lớn của dữ liệu này (thở so với 46 Hz cách nhau khoảng 5 bậc độ lớn công suất trong trung bình theo ô ở mục 4b) rò rỉ xa của taper bậc 2 có thể không nhỏ so với phổ thật ở các ô cao nhất (suy luận; chưa kiểm chứng bằng dữ liệu thô, vì file đặc trưng không có chuỗi thô).

### 4b. Vì sao 40 ô tần số log

**Bài toán.** Phổ FFT của đoạn 4 s có 800 bin (0.25 Hz/bin), của đoạn 10 s có 2000 bin (0.1 Hz/bin). Mạng cần một trục tần số có độ dài cố định, ít nhiễu, và dành độ phân giải ở nơi thông tin nằm.

**Ý tưởng.** Chia 0.1 đến 50 Hz thành 40 ô có độ rộng tương đối không đổi: ô sau rộng hơn ô trước 16.8% (`0.1 x 1.168^k`). Độ rộng ô tỉ lệ với tần số, tức hệ số phẩm chất `Q = f / Δf` xấp xỉ không đổi, đó là ý tưởng của băng lọc constant-Q (Brown 1991; toàn văn không truy cập được trong môi trường này, kiến thức chung, chưa đối chiếu toàn văn). Mỗi ô lấy TRUNG BÌNH tuyến tính công suất các bin FFT trong ô, rồi mới lấy `log10`.

**Vì sao hợp lý cho tín hiệu này (lập luận của mình, một phần suy luận):**
1. Các hiện tượng sinh lý trải trên nhiều bậc tần số: thở 0.1 đến 0.6 Hz, nhịp tim cơ bản 0.8 đến 3 Hz, rung cơ học 3 đến 50 Hz (repo cũng định nghĩa bốn băng `MAP_BAND_EDGES_HZ = (0.1, 0.6), (0.8, 3.0), (3.0, 10.0), (10.0, 50.0)`, dòng 101). Với 40 ô log, 12 ô (tâm 0.108 đến 0.597 Hz) rơi vào băng thở, 9 ô (ô 13 đến 21) vào 0.8 đến 3 Hz, 8 ô vào 3 đến 10 Hz và 10 ô vào 10 đến 50 Hz (mình đếm theo `CELL_CENTRES_HZ`). Với 40 ô tuyến tính đều nhau (mỗi ô khoảng 1.25 Hz), băng thở nằm gọn trong ô đầu tiên và băng tim chỉ chiếm khoảng 2 ô.
2. Độ rộng ô tỉ lệ tần số cũng hợp với cấu trúc hài: hài bậc k của nhịp tim nằm ở `k f0` nên cách nhau theo tỉ lệ, không theo hiệu số (kiến thức chung).
3. Trung bình nhiều bin ở tần số cao làm giảm phương sai đúng chỗ nó lớn nhất. Ví dụ đoạn 4 s: ô 39 (42.8 đến 50 Hz) trung bình 56 bin FFT, ô 30 (10.6 đến 12.4 Hz) trung bình 14 bin, ô 20 (2.24 đến 2.61 Hz) 4 bin.
4. Cùng một trục 40 ô dùng cho DBP (800 bin) và SBP (2000 bin): hai bản đồ có cùng hình `(12, 18, 40)` dù khác độ dài đoạn và độ phân giải; các mạng dùng chung kiến trúc đầu vào.
5. `log10` nén khoảng động và làm phương sai gần như không phụ thuộc mức phổ: với phân phối chi bình phương, độ lệch chuẩn của `log` chỉ phụ thuộc số bậc tự do, không phụ thuộc giá trị trung bình (kiến thức chung, chưa kiểm chứng riêng cho dữ liệu này).

**Số thật (bin ngực, cửa sổ đầu của file mẫu, trung bình 12 kênh, `log10` công suất):**

| ô | tâm (Hz) | `m40` tại bin ngực (bin 9) | `m40` tại bin 14 (xa ngực 5 bin) |
|---|---|---|---|
| 0 | 0.108 | 5.03 | 2.64 |
| 5 | 0.235 | 4.90 | 2.54 |
| 11 | 0.597 | 4.98 | 2.61 |
| 17 | 1.516 | 4.38 | 1.96 |
| 20 | 2.42 | 4.01 | 1.59 |
| 25 | 5.255 | 3.25 | 0.99 |
| 30 | 11.4 | 2.01 | 0.12 |
| 35 | 24.851 | 0.30 | -0.82 |
| 39 | 46.3 | -0.31 | -1.68 |

Công suất giảm khoảng 5.3 bậc từ 0.1 Hz xuống 46 Hz tại bin ngực, và bin ngực cao hơn bin 14 khoảng 2.3 đến 2.4 bậc ở băng thở (khoảng 23 dB): bước 4c dựa vào độ chênh đó.

**Số ô thật sự có bin FFT bên trong (kiểm tra bằng `CELLS_DBP`, `CELLS_SBP`):**

| ô | [cận dưới, cận trên) Hz | DBP (0.25 Hz/bin): số bin FFT | SBP (0.1 Hz/bin): số bin FFT |
|---|---|---|---|
| 0 | 0.100 đến 0.117 | 0 thật, lấy bin f = 0 | 2 (+-0.1 Hz) |
| 1 | 0.117 đến 0.136 | 0 thật, lấy bin 0.25 Hz | 0 thật, lấy bin 0.1 Hz |
| 5 | 0.217 đến 0.254 | 2 (+-0.25 Hz) | 0 thật, lấy bin 0.2 Hz |
| 8 | 0.347 đến 0.405 | 0 thật, lấy bin 0.5 Hz | 2 (+-0.4 Hz) |
| 11 | 0.552 đến 0.645 | 0 thật, lấy bin 0.5 Hz | 2 (+-0.6 Hz) |
| 20 | 2.236 đến 2.612 | 4 | 8 |
| 30 | 10.574 đến 12.351 | 14 | 36 |
| 39 | 42.805 đến 50.0 | 56 | 142 |

Với DBP, 12 trong 40 ô không có bin FFT nào và phải lấy bin gần nhất (các ô 0 đến 4, 6 đến 9, 11, 13, 15); chỉ có 33 tập bin FFT khác nhau cho 40 ô. Cụ thể ở băng thở: ô 0 là bin 0 Hz, ô 1 đến 7 đều lấy bin 0.25 Hz, ô 8 đến 11 đều lấy bin 0.5 Hz. Dữ liệu thật phản ánh đúng điều này: ở bin ngực, `m40` của các ô 1 đến 4 bằng nhau (4.90) và ô 8, 9 bằng nhau (4.98) (xem bảng trên và lưu ý 1 ở mục 7).

### 4c. Chọn bin ngực

**Bài toán.** Thành ngực trải trên nhiều range bin (Pi-ViMo: ở cự ly 0.3 m, thành ngực chiếm khoảng 3 range bin, mục 5.3); chỉ một số bin mang chuyển động thở và tim; các bin khác là tường, ghế, hoặc cánh tay. Muốn biết "ngực ở bin nào" để cắt vùng quan tâm (crop) và làm điểm tham chiếu cho nhiều luồng khác.

**Cách repo làm.** Lấy công suất tuyến tính của phần động trong băng 0.1 đến 0.6 Hz, trung bình qua 12 kênh và các ô thuộc băng, lấy `log10`, được một số `r(b)` cho mỗi bin; ngực là bin có `r(b)` lớn nhất trong khoảng cho phép 6 đến 16 (bin 6 ứng với 28.1 cm, bin 16 ứng với 74.9 cm; chú thích dòng 97 của code ghi 0.28 đến 0.75 m). Một nội suy parabol (3 điểm) cho vị trí phân số. Lý do vật lý: thở là chuyển động lớn nhất, đều đặn nhất của thân người trong băng 0.1 đến 0.6 Hz; bin nào dao động nhiều nhất ở tần số thở nhiều khả năng chứa thành ngực. Giới hạn: (i) cánh tay, vai, ghế xoay hoặc quạt cũng có thể có công suất thấp tần; (ii) bin ngực không nhất thiết là bin cho tín hiệu tim tốt nhất; (iii) `m40` chỉ có độ phân giải 0.25 Hz nên băng thở thật ra chỉ có các bin 0, 0.25, 0.5 Hz (bảng 4b), khoảng 3 giá trị độc lập chứ không phải 12.

**Dùng ở đâu sau đó.** `chest` là điểm tham chiếu của `bsm` (bước 06), của `xr` (bước 08, coherence với bin ngực), và điểm neo của khối 33 kênh (bước 20). Với mạng bản đồ, `map_inputs.select_crop_bins` cắt K bin ngay sau ngực (từ `chest + 1`, K = 9 cho SBP, K = 5 cho DBP, kẹp vào bin 4..20) và thêm hai kênh vị trí tính từ `chest_frac`. Mạng SBP phát hiện lại bin ngực trên chính `sbp_c40` (xem 3.7), mạng DBP dùng `m40`.

### 4d. Phase modulation: giải điều chế phase tín hiệu nhỏ

**Bài toán gốc.** Chuyển động ngực `x(t)` làm quãng đường đi-về của sóng radar đổi `2 x(t)`, nên pha của tín hiệu nhận đổi `δ(t) = 4π x(t) / λ`. Ở 62.2 GHz repo dùng `λ = 4.8198 mm`, tức mỗi radian pha tương ứng `λ/(4π) = 0.3835 mm` (hằng `MM_PER_RAD`, `feature_extraction.py` dòng 131-132). Vậy tim (0.1 đến 0.5 mm) cho `δ` khoảng 0.26 đến 1.3 rad, thở (3 đến 12 mm) cho khoảng 7.8 đến 31 rad (số của Yu 2026 cho chuyển động; phép đổi sang rad là của mình). Muốn đo dịch chuyển phải lấy pha từ tín hiệu I/Q (phức). Giải điều chế arctangent lấy `φ = arctan(Q / I)` sau khi bù DC offset (tâm cung tròn I/Q), rồi gỡ (unwrap) pha; nó đúng cho cả dịch chuyển lớn.

**Cách repo làm ở bước này.** Không dùng arctangent. Lấy phasor tĩnh `s = mean(z)` làm tham chiếu và chiếu phần động `zd = z - s` lên hướng vuông góc với `s`:

```
pm = Im[ zd * conj(s) ] / |s|
```

Suy ra từ mô hình `z = A e^{j(φ0 + δ)}`, `s ≈ A e^{jφ0}` khi `δ` nhỏ:
`zd = A e^{jφ0} (e^{jδ} - 1) ≈ A e^{jφ0} (jδ - δ²/2)`,
`zd conj(s) / |s| ≈ A (jδ - δ²/2)`,
nên phần ảo `pm ≈ A δ` (bậc 1) còn phần thực `≈ -A δ²/2` (bậc 2, đây là phần "biên độ" của `zd`). Nếu cả biên độ cũng dao động, `A → A0 + a(t)` thì `zd conj(s)/|s| ≈ a + j A0 δ`: phần ảo vẫn là `A0 δ`, phần thực chứa `a`. Vậy `pm` giữ điều chế pha, loại điều chế biên độ ở bậc 1. Đó là lý do chọn phần ảo, với tín hiệu radar AM-PM (Pi-ViMo, mục 5.3) nơi biên độ hay méo hơn pha.

Quan hệ với arctangent: góc của `z` so với `s` là `arg(z conj(s)) = atan2( Im[zd conj(s)], |s|² + Re[zd conj(s)] )`, nên `pm / |s| = Im[zd conj(s)] / |s|²` là xấp xỉ bậc 1 của góc đó (`tan δ ≈ δ`). Hệ quả đơn vị: `pm` có đơn vị biên độ ADC nhân radian (`A δ`), KHÔNG phải radian; muốn ra radian phải chia thêm cho `|s|`. Bước 06 (`bsm`) chia cho `Σ|s|²` nên ra radian; `pm` ở bước này thì không (ghi chú trong `paper/README.md` viết `/|s|²` là nhầm so với dòng 381 của code, code chia cho `|s|`).

**Khác arctangent ở đâu.** (i) Không gỡ pha: chỉ đúng khi `|zd| << |s|` trong cửa sổ. (ii) Tâm tham chiếu là trung bình `s`, không phải tâm cung tròn I/Q (đó là việc của "center tracking"/bù DC offset trong Park 2007 và Ishrak 2023, hoặc của circle fit Taubin ở bước 10). Khi `s` có thành phần clutter tĩnh `C` mạnh hơn echo ngực `B`, `s ≈ C` và `pm ≈ B δ cos(θ0 - φ_C)`, với `θ0` pha echo ngực và `φ_C` pha clutter: khi hai phasor vuông góc thì `pm` gần 0. Đó là hiện tượng điểm "null" mà Ishrak mô tả cho kênh I hoặc Q riêng lẻ (mục 5.2). Đây là suy luận của mình từ công thức, chưa kiểm chứng trên dữ liệu; code không kiểm tra điều kiện này.

**Vì sao `m40` dùng `zd` đầy đủ còn `sbp_c40` dùng `pm` (suy luận).** `|zd|²` gồm cả điều chế pha lẫn biên độ lẫn chuyển động ngang; nó không có điểm null, nên hợp để phát hiện ngực. `sbp_c40` chỉ giữ phần điều chế pha, gần với "chuyển động hướng dọc theo tia radar" mà huyết áp (qua sóng mạch/SCG) tác động. Code không nêu lý do; không thể xác minh ý định.

### 4e. Hadamard 4x4 trên 4 RX

**Bài toán.** Mỗi TX có 4 RX; mỗi RX cho một chuỗi `pm` riêng (cùng chuyển động ngực nhưng nhiễu nhiệt độc lập). Cộng chúng đồng pha làm tín hiệu chung cộng tuyến tính (biên độ x4, công suất x16) trong khi nhiễu độc lập chỉ cộng công suất (x4): SNR công suất tăng 4 lần (6 dB). Nhưng nếu chỉ lấy tổng, ta bỏ thông tin về khác biệt giữa các RX (hướng tới, nhiễu cục bộ, chuyển động không chung).

**Cách repo làm.** `H/2` với `H` là ma trận Hadamard 4x4 (hàng `(1,1,1,1), (1,-1,1,-1), (1,1,-1,-1), (1,-1,-1,1)`). Hàng 0 là tổng `(x1+x2+x3+x4)/2` (thành phần chung); các hàng 1 đến 3 là các tổ hợp sai khác. Vì `(H/2)(H/2)^T = I` (mình kiểm tra bằng số), phép biến đổi là trực giao: bảo toàn tổng công suất, khả nghịch (không mất thông tin) và nhiễu trắng độc lập giữa các RX vẫn trắng và độc lập sau biến đổi. Thí dụ số: nếu cả 4 RX nhận cùng tín hiệu `a = 1` thì đầu ra là `(2, 0, 0, 0)`: toàn bộ năng lượng gom vào hàng 0 (công suất `4 = 4 x 1`), nhiễu vẫn mức `σ²` ở mỗi hàng. Phép biến đổi áp dụng cho `pm` THEO THỜI GIAN trước FFT, nên là tổ hợp kết hợp (coherent): `|FFT(Σ ± x_r)|²` chứa cả số hạng chéo giữa các RX, khác với việc cộng công suất của từng RX (kết hợp không đồng pha). Kênh đầu ra thứ `k` của TX nằm tại chỉ số `TX x 4 + k` (dòng 416).

**Điều nó cho.** Giữ 12 kênh đầu ra để mạng tự chọn dùng hàng "chung" (SNR cao) hay hàng "sai khác". Dữ liệu thật: trên file mẫu, ở bin ngực, công suất trung bình (trung bình tuyến tính qua ô trong băng, qua 146 cửa sổ và 3 TX; ghi `log10`) theo hàng Hadamard `k = 0, 1, 2, 3` là: băng thở 4.86, 4.46, 4.52, 4.27; băng tim 0.8 đến 3 Hz 4.18, 3.77, 3.82, 3.53; 3 đến 10 Hz 2.82, 2.52, 2.35, 2.28; 10 đến 50 Hz 1.58, 1.21, 0.94, 1.07. Hàng 0 lớn nhất ở mọi băng, hơn các hàng khác khoảng 0.4 đến 0.65 bậc (2.5 đến 4.5 lần công suất). Điều này phù hợp với một thành phần chung giữa các RX (suy luận; chưa thể chứng minh vì file không lưu `pm` từng RX để so sánh).

**Tương tự toán học, KHÔNG phải cùng kỹ thuật.** Mã Hadamard ±1 trong MIMO BPM (TI SWRA554A, Hamidi và Safavi-Naeini 2020) dùng ở PHÁT: các TX đồng thời phát với dấu `±1` khác nhau và máy thu giải mã để tách từng TX, với lợi ích SNR `10 log10 N_TX`. Ở repo, ma trận chỉ được áp lên 4 RX của MỘT TX đã tách sẵn, sau khi thu, như một phép quay trực giao. Đúng là cùng phép toán `S1 = (Sa + Sb)/2, S2 = (Sa - Sb)/2` (tổng/hiệu chia 2), nhưng không có mã hoá, giải mã, hay tách nguồn nào ở đây. Yu 2026 làm điều tổng quát hơn: tổng có trọng số qua các ăng-ten với trọng số Capon thích nghi (xem 5.5); Hadamard là bộ trọng số CỐ ĐỊNH, trực giao.

## 5. Nguồn: đọc chỗ nào, bài nói gì

### 5.1 Thomson 1982 (`thomson1982`): multitaper, DPSS, trọng số thích nghi, coherence

Thomson, D. J. (1982), "Spectrum Estimation and Harmonic Analysis", Proc. IEEE 70(9), 1055-1096. Số trang dưới đây theo dấu `=====PAGE n=====` của bản text (trang PDF n; trang tạp chí = n + 1054).

Đọc: mục I (Introduction, trang 1-2), mục II-B "Discrete Prolate Spheroidal Wave Functions and Sequences" (trang 5-6), mục III "Eigenestimates" (trang 6-7), mục V "Adaptive Weighting" (trang 11), mục XIV "Estimation of Coherence and Polyspectra" (trang 33).

Vì sao cần nhiều cửa sổ (bài toán):

> "Conversely, when a data window is used, bias is reduced but so is the variance efficiency." [src:thomson1982 p.2]

Giải thích: dùng cửa sổ dữ liệu (như Hann) giảm sai lệch (rò rỉ), nhưng giảm hiệu suất phương sai vì phần dữ liệu ở hai đầu bị nhân gần 0. Đây là "thế lưỡng nan" Thomson muốn giải bằng nhiều cửa sổ.

> "Consequently, the periodogram is a poor choice as a starting point for any serious data analysis technique." [src:thomson1982 p.4]

Giải thích: Thomson kết luận periodogram đơn lẻ không nên là điểm xuất phát; nối với việc `m40` không dùng periodogram một cửa sổ.

Vì sao DPSS:

> "the most successful approaches have been eigenfunction expansions combined with a least squares error criterion" [src:thomson1982 p.5]

Giải thích: Thomson chọn khai triển theo hàm riêng (eigenfunction) của nhân Dirichlet, tức các hàm prolate spheroidal, nghiệm cục bộ trong khoảng `(f - W, f + W)`; DPSS là cơ sở "vừa khít" với bài toán ước lượng phổ cục bộ của một đoạn hữu hạn.

> "windows of this type, i.e., having zeros in the domain of interest, are not new but were proposed by Lord Rayleigh in 1879" [src:thomson1982 p.6]

Giải thích: ngoài DPSS bậc 0 (dương, giống cửa sổ thường), các bậc cao có điểm không (cắt trục 0) trong đoạn; trong code, `DBP_TAPERS[1]` và `[2]` có dạng đó. Ý kiến của Thomson: không phải mới, nhưng đặt chúng trong một khung nhất quán.

> "and so are easily computed for moderate values of N" [src:thomson1982 p.6]

Giải thích: DPSS thoả một phương trình trị riêng ma trận Toeplitz, tính dễ với N cỡ 800 đến 2000 (repo gọi `scipy.signal.windows.dpss`, mình không kiểm chứng thuật toán bên trong SciPy).

Vì sao trung bình nhiều eigenspectrum:

> "the different eigencoefficients are almost uncorrelated for locally reasonably white spectra" [src:thomson1982 p.7]

Giải thích: nhờ trực giao, các hệ số của các taper khác nhau gần như không tương quan, nên trung bình công suất của K taper giảm phương sai gần như theo K (tương ứng ~2K bậc tự do). Mô phỏng ở 4a: 12 phổ cho `std(log)` 0.160 (bậc tự do tương đương 14.7 vì các đoạn gối nhau).

> "This stability is achieved without the decrease in resolution associated with convolutional smoothers." [src:thomson1982 p.7]

Giải thích: ổn định (phương sai thấp) mà không phải làm trơn tần số, tức không tăng độ rộng băng như làm trơn kiểu thường: lý do chọn multitaper thay vì periodogram rồi làm trơn.

> "This is because the information missed by So(f) alone is largely recovered by the other eigencoefficients." [src:thomson1982 p.7]

Giải thích: taper bậc 0 (như cửa sổ thường) bỏ phần dữ liệu ở hai đầu; các bậc cao lấy lại phần đó. Nối với việc repo dùng K = 3 và K = 5 thay vì chỉ taper 0.

Trọng số thích nghi (phần repo KHÔNG dùng):

> "in regions where the spectrum is small, the higher order estimates will be less reliable than the lower order eigenspectra and must be downweighted" [src:thomson1982 p.11]

Giải thích: trong mục V Thomson hạ trọng số các eigenspectrum bậc cao ở nơi phổ nhỏ, vì rò rỉ từ nơi phổ lớn làm chúng sai lệch. Trong `m40` (dòng 374) trọng số bằng nhau: `(spectra.abs() ** 2).mean(1)`. Bảng rò rỉ ở 4a cho thấy hệ quả (taper bậc 2). Đây là khác biệt lớn nhất giữa repo và bài.

Coherence bằng multitaper (dùng ở bước 08, 09, cùng phổ này):

> "the different eigencoefficients of each series are nearly uncorrelated from each other" [src:thomson1982 p.33]

Giải thích: mục XIV mở rộng cho nhiều chuỗi: coherence ước lượng từ tích chéo của các eigencoefficient. Bước 08 và 09 dùng chính các phổ taper ở bước 05 (`_segment_spectra` của `pm`) để tính coherence bin-với-bin-ngực. Không đi sâu ở đây.

Slepian 1978 (định nghĩa DPSS): toàn văn không truy cập được trong môi trường này (kiến thức chung, chưa đối chiếu toàn văn): DPSS là nghiệm của bài toán tối đa hoá phần năng lượng của dãy N mẫu nằm trong băng `[-W, W]`; Thomson (trang 5) tóm tắt kết quả cần dùng.

### 5.2 Ishrak et al., EMBC 2023 (`ishrak_dynamic_arctangent`)

Ishrak, Sameera, Boric-Lubecke, Lubecke, "Dynamic Arctangent Center-Tracking Method for Respiratory Displacement Monitoring of Subjects in Arbitrary Positions", 2023 45th Annual International Conference of the IEEE EMBC (DOI 10.1109/EMBC40787.2023.10340361, ghi ở chân trang 1). Đọc: mục I (trang 1), mục II "Theoretical Background" và II-A "Arctangent Demodulation" (trang 2).

> "The reflected wave is phase modulated depending on the displacement of the target surface associated with the periodic cardiopulmonary motion of the chest surface." [src:ishrak_dynamic_arctangent p.2]

Giải thích: nêu nguyên lý: sóng phản xạ bị điều chế pha theo dịch chuyển bề mặt ngực. Đây là cơ sở của việc lấy phần điều chế pha `pm` làm tín hiệu (4d).

> "The arctangent demodulation method addresses the issues of nominal subject position limitations and small angle limitations." [src:ishrak_dynamic_arctangent p.1]

Giải thích: phép arctangent khắc phục hai giới hạn: phụ thuộc vị trí danh nghĩa (null point) và giới hạn góc nhỏ. Ngược lại, `pm` của repo là phép xấp xỉ góc nhỏ và có phụ thuộc vị trí qua `cos(θ0 - φ_C)`; nó chịu đúng hai giới hạn này.

> "By compensation of the dc offset, the arc is centered around the origin and the resolution and fidelity of the signal with respect to the original motion are improved." [src:ishrak_dynamic_arctangent p.2]

Giải thích: bài nhấn mạnh phải bù DC offset (đưa tâm cung tròn về gốc) trước khi lấy pha. Repo không bù ở bước 05 (dùng trung bình `s` làm tham chiếu). Bước 10 dùng circle fit Taubin cho việc này (xem file `step_10_*.md`).

> "the center of the quadrature I vs Q arc is determined in the first 3 seconds of monitoring for a sedentary subject" [src:ishrak_dynamic_arctangent p.2]

Giải thích: Ishrak mô tả lại phương pháp bù DC offset "center tracking" của Park (Park 2007; bài gốc trả phí, toàn văn không truy cập được, nên mình chỉ dựa vào mô tả của Ishrak): tâm cung tròn I/Q được xác định trong 3 giây đầu của người ngồi yên rồi dùng để giải điều chế. Repo không có bước tìm tâm này trong bước 05.

> "Thus, having two orthonormal outputs using a quadrature receiver ensures that one channel will be at the optimum position while the other is in the null position." [src:ishrak_dynamic_arctangent p.2]

Giải thích: bài mô tả điểm "null" và điểm tối ưu của một kênh I hoặc Q đơn lẻ: tuỳ khoảng cách danh nghĩa, tín hiệu của một trục có thể gần như biến mất. Phép chiếu `pm` lên phương vuông góc với `s` là một phép đo theo MỘT trục như vậy, nên chịu cùng kiểu điểm null (suy luận, xem 4d).

> "Other diversity techniques for combining quadrature channels such as equal ratio combining and maximal ratio combining also suffer from degrading SNR with increasing distance between the target and the radar" [src:ishrak_dynamic_arctangent p.1]

Giải thích: bài nêu việc kết hợp các kênh để chống điểm null (equal-ratio, maximal-ratio) cũng giảm hiệu quả khi xa. Hadamard trên RX là một cách kết hợp kênh cố định (equal-ratio ở hàng 0); điểm tương đồng chỉ ở ý "kết hợp nhiều kênh", Ishrak nói về cặp I/Q chứ không phải 4 RX (suy luận về mức độ liên quan).

Park 2007, Droitcour 2004, Li-Lin 2008 (arctangent, bù DC offset, complex demodulation): toàn văn không truy cập được trong môi trường này; kiến thức chung, chưa đối chiếu toàn văn.

### 5.3 Pi-ViMo (`2023_pi_vimo_zhang`): chọn range bin chứa thành ngực, mô hình AM-PM

Zhang et al., "Pi-ViMo: Physiology-Inspired Robust Vital Sign Monitoring using mmWave Radars", bản preprint ghi ngày 27/3/2023 (đầu trang của bản text). Đọc: phần dẫn nhập (trang 2), mục 2.1 mô hình tín hiệu (trang 4), mục 2.2.1 hình học (trang 4-5), mục 2.2.3 "MSP selection" (trang 6).

> "To estimate chest-wall displacements, one needs to identify one or a few range bins that contain the most informative signals, also called range bin selection." [src:2023_pi_vimo_zhang p.2]

Giải thích: cùng bài toán với `detect_chest`: xác định range bin chứa tín hiệu sống.

> "the human chest-wall spans roughly three range bins and six angle-bins in a range-angle radar map" [src:2023_pi_vimo_zhang p.5]

Giải thích: ở khoảng cách gần (bài xét radar cách người 0.3 m, thành ngực trải 0.124 m theo khoảng cách, độ phân giải khoảng cách giả định 0.0435 m) thành ngực chiếm nhiều range bin. Vì thế repo cắt cả một dải bin sau ngực (K = 5 hoặc 9) thay vì một bin.

> "the received IF signal behaves as an amplitude-modulated-phase-modulated (AM-PM) signal modulated by chest-wall movements." [src:2023_pi_vimo_zhang p.4]

Giải thích: tín hiệu thu là điều chế đồng thời biên độ và pha; bài nói tiếp rằng biên độ chịu méo nhiều hơn pha nên phần pha được dùng để ước lượng dịch chuyển. Khớp với việc `pm` lấy phần pha.

> "in-band energy is calculated by accumulating frequency responses within a band of [0.1, 0.8]Hz for respiration" [src:2023_pi_vimo_zhang p.6]

Giải thích: Pi-ViMo cũng dùng năng lượng trong băng thở (0.1 đến 0.8 Hz; repo 0.1 đến 0.6 Hz) để quyết định bin có tín hiệu sống. Khác biệt: Pi-ViMo so với năng lượng ngoài băng (tỉ số) và đặt ngưỡng 5, chọn nhiều bin ứng viên bằng CFAR; repo lấy một bin, `argmax` công suất trong băng, không chuẩn hoá bằng năng lượng ngoài băng.

### 5.4 Singh 2023 (`2023_singh_bp_mmwave_fmcw_sensors`) và Marnach 2026 (`ars2026_envelope`): chọn bin theo biên độ và phase thành dịch chuyển

Singh, You, Jeong, Koo, Kim, "Remote Estimation of Blood Pressure Using Millimeter-Wave Frequency-Modulated Continuous-Wave Radar", Sensors 2023, 23, 6517. Đọc: mục phương pháp đo, trang 5 (hình 2).

> "Even though the identified range bin is constant (Figure 2b) as the human subject was stationary, the phase of the signal varied due to the small displacement of human skin." [src:2023_singh_bp_mmwave_fmcw_sensors p.5]

Giải thích: bin nằm yên theo khoảng cách nhưng pha dao động theo dịch chuyển da vài phần mm: thông tin nằm ở pha, không ở biên độ. Nối với 4d.

> "complex data of the maximum magnitude in the range profile per frame were used to obtain phase information using arctangent demodulation, which provided the displacement with time." [src:2023_singh_bp_mmwave_fmcw_sensors p.5]

Giải thích: Singh chọn bin có BIÊN ĐỘ lớn nhất rồi giải điều chế arctangent để ra dịch chuyển. Repo chọn bin bằng công suất động trong băng thở (không phải biên độ tĩnh) và không dùng arctangent ở bước 05.

Marnach et al. (Adv. Radio Sci. 23, 127-138, 2026, FMCW 24 GHz), trang 5:

> "The frequency bin corresponding to the target is identified by the maximum peak in the amplitude spectrum |Y|." [src:ars2026_envelope p.5]

Giải thích: một cách chọn bin khác: đỉnh của phổ biên độ. Cho thấy họ phương pháp chọn bin gồm "đỉnh biên độ" (Singh, Marnach), "chất lượng trong băng/ngoài băng" (Pi-ViMo), "công suất trong băng thở" (repo); không tìm thấy bài mở dùng đúng tiêu chí của repo.

Choi 2021 (chọn khoảng cách mục tiêu theo MPC) và Alizadeh 2019: toàn văn không truy cập được trong môi trường này; kiến thức chung, chưa đối chiếu toàn văn.

### 5.5 Yu et al. 2026 (`2026_yu_scg_cardiac_beamforming_fmcw`): phase thành dịch chuyển; tổ hợp có trọng số qua ăng-ten

Yu et al., "Non-contact seismocardiogram measurement and HRV analysis using cardiac beamforming with FMCW radar", Front. Physiol. 16:1733573 (DOI 10.3389/fphys.2025.1733573, đăng 23/1/2026). Đọc: trang 2-3 (độ lớn chuyển động), trang 4 (quy trình), trang 6 (mục 3.1, công thức 8-11; mục 3.2).

> "respiration typically induces a displacement of approximately 3-12 mm, whereas the displacement due to cardiac activity" [src:2026_yu_scg_cardiac_beamforming_fmcw p.2]

> "is only about 0.1-0.5 mm. As a result, the heartbeat signal is easily masked by the respiratory signal and ambient noise." [src:2026_yu_scg_cardiac_beamforming_fmcw p.3]

Giải thích: tim chỉ là phần trăm của thở; điều này vừa cho thấy tín hiệu tim nằm trong "chân" của phổ thở (khoảng động lớn, cần giảm rò rỉ, mục 4a) vừa cho thấy phép xấp xỉ góc nhỏ đúng cho tim (0.26 đến 1.3 rad) nhưng sai cho thở.

> "resulting in a phase shift of 0.314 radians for a chest displacement of 0.1 mm induced by the heartbeat." [src:2026_yu_scg_cardiac_beamforming_fmcw p.6]

Giải thích: công thức `Δφ = 4π ΔR / λ` (ở 77 GHz); cho ra con số bản gốc dùng ở 4d.

> "This weight vector is then used to perform a weighted summation of the slow-time complex sequences across the eight antennas at the selected range gate." [src:2026_yu_scg_cardiac_beamforming_fmcw p.4]

Giải thích: Yu tổ hợp các ăng-ten ở range bin chọn bằng vectơ trọng số Capon (tối ưu hướng nhịp tim). Hadamard trên 4 RX là cùng loại phép tổ hợp tuyến tính qua ăng-ten nhưng với trọng số cố định ±1/2, không thích nghi, không tìm hướng (suy luận về mức độ tương đồng).

### 5.6 TI SWRA554A (`ti_bpm`) và Hamidi 2020 (`2020_cdm_virtual_fmcw_mimo_hamidi`): mã Hadamard ±1 (chỉ tương tự toán học)

TI, "Multiplexing Strategies for MIMO Radar", SWRA554A. Đọc: mục 4.2 BPM-MIMO (trang 1 của bản trích).

> "the components from the individual transmitters can be separated out using S1 = (Sa+ Sb) / 2 and S2 = (Sa - Sb) / 2." [src:ti_bpm p.1]

Giải thích: ví dụ 2 TX: tổng và hiệu chia 2 tách được từng nguồn. Đây chính là ma trận Hadamard 2x2 chia 2, cùng cấu trúc với `HADAMARD_RX` 4x4 chia 2 của repo (tổng/hiệu trực giao).

> "For an example of NTX = 4, where separation is achieved using a 4 × 4 Hadamard code, see [3]." [src:ti_bpm p.1]

Giải thích: với 4 TX dùng mã Hadamard 4x4: cùng kích thước với ma trận trên 4 RX. Nhưng ở TI, mã áp lên dấu phát của từng chirp để phân tách TX; ở repo, nó áp lên 4 RX sau khi thu và không nhằm tách nguồn. Hamidi dùng mã Walsh (cùng họ với Hadamard, kiến thức chung):

> "In order to create orthogonal signals based on the CDM method, we use Walsh codes" [src:2020_cdm_virtual_fmcw_mimo_hamidi p.1]

> "Upon applying orthogonal codes, we can then create orthogonal signals in space." [src:2020_cdm_virtual_fmcw_mimo_hamidi p.2]

Giải thích: mã trực giao tạo tín hiệu trực giao để các TX phát đồng thời mà không lẫn. Điểm chung duy nhất với repo là tính trực giao của ma trận ±1; mục đích (phân tách nguồn phát) khác hẳn mục đích của repo (xoay trực giao 4 RX để gom tín hiệu chung). Không có bài mở nào dùng Hadamard trên các RX để phân tích dạng sóng sinh lý (bậc C).

## 6. Khác biệt giữa bài báo và repo

| chủ đề | bài báo | repo |
|---|---|---|
| trọng số eigenspectrum | Thomson mục V: trọng số thích nghi `d_k(f)` giải lặp, hạ trọng số bậc cao ở nơi phổ nhỏ | `m40`, `sbp_c40`: trung bình công suất với trọng số bằng nhau |
| số taper | Thomson: K = [2NW] số hạng theo bản text OCR (trang 6); ví dụ ở hình 1 dùng K = 5 taper với N = 100, W = 0.04 (NW = 4) | K = 2NW - 1 (3 với NW = 2, 5 với NW = 3) |
| độ dài đoạn | Thomson: một đoạn dài; coherence trên các tập con (`T`) | DBP: 4 đoạn 4 s gối 50% trong cửa sổ 10 s; SBP: một đoạn 10 s |
| tập ô tần số | Thomson ước lượng phổ ở từng tần số | gộp thành 40 ô log (trung bình tuyến tính công suất) |
| giải điều chế pha | Ishrak (bài mở tả Park): arctangent, bù DC offset, unwrap, dịch chuyển lớn | `pm`: phần ảo của `zd conj(s)/|s|`, tham chiếu `s` = trung bình 10 s, không bù DC, không unwrap, đơn vị biên độ x radian |
| chọn bin | Singh, Marnach: bin biên độ lớn nhất; Pi-ViMo: CFAR + tỉ số năng lượng trong/ngoài băng, nhiều bin | một bin, `argmax` công suất 0.1-0.6 Hz của `m40` trong bin 6..16 + parabol |
| Hadamard | TI, Hamidi: mã ±1 ở phát để tách TX | `HADAMARD_RX/2` trên 4 RX của mỗi TX trong miền thời gian ở thu, trực giao, khả nghịch |
| tổ hợp ăng-ten | Yu: trọng số Capon thích nghi | trọng số cố định ±1/2 |

## 7. Chưa xác minh / lưu ý

1. **Băng thở của `m40` (DBP) gần như không có độ phân giải tần số.** Đoạn 4 s cho bin 0.25 Hz; 12 ô thuộc 0.1 đến 0.6 Hz lấy chỉ 3 bin FFT (0, 0.25, 0.5 Hz) và ô 1 đến 7 giống hệt nhau ở bin f = 0.25 Hz (trừ ô 5, trung bình hai bin +-0.25 Hz), ô 8 đến 11 lấy bin 0.5 Hz (trừ ô 10). 12/40 ô của DBP không có bin FFT riêng (bảng 4b). Số thật trên file mẫu khớp: giá trị 4.90 lặp ở ô 1 đến 4 và 6, 7. Mạng đã huấn luyện với đúng dữ liệu này nên không vô hiệu, nhưng "40 ô" không phải 40 phép đo độc lập ở phần thấp. SBP (0.1 Hz) đỡ hơn: 6/40 ô phải lấy bin gần nhất.
2. **Không dùng trọng số thích nghi của Thomson**, nên rò rỉ xa của taper bậc 2 chi phối (mô phỏng 4a). Chưa có dữ liệu thô để đánh giá ảnh hưởng tới các ô cao; chỉ là mô phỏng đường tần số đơn.
3. **`pm` không phải radian** và **không bù DC offset**: tham chiếu là `s` (trung bình 10 s), có điểm null phụ thuộc góc giữa echo ngực và clutter (suy luận từ công thức, chưa kiểm chứng). Với thở cỡ mm, `|zd|` có thể không nhỏ hơn `|s|`; code không kiểm tra điều kiện góc nhỏ. `paper/README.md` mô tả `/|s|²` nhưng code chia cho `|s|` (dòng 381).
4. **`chest` lưu ở khoá `chest` được phát hiện từ `m40`** (cả với reading SBP); mạng SBP phát hiện lại từ `sbp_c40`, trùng 93.2% trên file mẫu (136/146).
5. Hadamard: quan sát hàng 0 mạnh hơn (4.5) chỉ là tương quan; không có thí nghiệm tách riêng, và file không lưu `pm` từng RX. Lý do chọn ma trận Hadamard (thay vì chỉ cộng 4 RX, hay PCA) không có trong code hay tài liệu: bậc C.
6. Các số mô phỏng ở 4a (nhiễu trắng, đường tần số đơn) do mình chạy bằng script trong thư mục tạm, dựa trực tiếp trên `core.feature_extraction.DBP_TAPERS` và `WindowMapComputer._segment_spectra`; không có trong repo.
7. Số "dữ liệu thật" chỉ từ một bản ghi (`20261105_Bao_lan1.npz`, một người, một lần đo); không khái quát hoá.
8. Chưa đối chiếu toàn văn: Slepian 1978, Brown 1991, Park 2007, Droitcour 2004, Li-Lin 2008, Alizadeh 2019, Choi 2021, Inan 2015 (đều không có toàn văn trong môi trường này).
9. Mình không kiểm chứng `scipy.signal.windows.dpss` hoặc kết quả tương đương với bản MATLAB của nghiên cứu cũ; `docs/KNOWN_ISSUES.md` (mục 9, dòng 61-64) ghi `m40` khớp cache nghiên cứu tới 5e-7 và `sbp_c40` tới 3e-5.
