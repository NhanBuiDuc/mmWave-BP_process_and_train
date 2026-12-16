# Bước 08 — coherence-streams (stream `xr`)
> Mức chắc chắn tổng thể: B (cùng bài toán và cùng họ công cụ với coherence bằng multitaper của Thomson 1982 và với việc chọn / kết hợp range bin của Pi-ViMo; cách đóng gói thành 3 kênh Re, Im, |gamma|^2 trên 40 ô tần số là thiết kế của repo)

## 1. Tóm tắt (vào → ra)
- **Vào**: `all_maps` của bước 05 (hoặc `grid512` + `invalid`, khi đó cả lượt tính bản đồ bị chạy lại). Bên trong, `WindowMapComputer.compute` nhận các cửa sổ 10 s đã điền khung lỗi, shape `(B, 2000, 12, 18)` complex128 (2000 frame = 10 s ở 200 Hz, 12 kênh ảo, 18 range bin tuyệt đối 3..20), và bin ngực `chest` do `detect_chest` chọn trên `m40` (bước 05).
- **Ra**: `xr`, shape `(nW, 3, 18, 40)` float32: 3 kênh = (Re gamma, Im gamma, |gamma|^2); 18 range bin; 40 ô tần số log (0.1–50 Hz). Với reading 0 trong file đã xử lý thật, `maps/0/xr` có shape `(146, 3, 18, 40)` float32; mỗi reading khác `(30, 3, 18, 40)`.
- **Lưu ở**: `data/features/20261105_Bao_lan1.npz`, key `maps/<go>/xr` (go = 0, -1, 1, 3, -3, 4, -4, 5, -5; reading phụ 3..-5 do bước 15 tạo ra bằng cùng hàm). Không có NaN (đã kiểm tra: tổng NaN = 0).
- **Ai dùng**: các mạng `dbp-learned-bin-selector-cnn`, `dbp-subbin-augmented-cnn` (recipes.py L107, L108) đọc `xr`; `map_inputs.dbp_extra_streams` ghép nó vào trục kênh cùng với `bsm`, `xra`.

## 2. Bài toán cần giải
Radar cho 18 range bin (mỗi bin 4.683 cm, từ 14 cm đến 94 cm). Lồng ngực của người đo không nằm gọn trong một bin: bề mặt ngực rộng vài chục cm theo chiều sâu, và cú dịch chuyển nhỏ (vài trăm micromet cho tim, vài mm cho thở) xuất hiện ở nhiều bin cạnh nhau. Câu hỏi nền: bin nào trong 18 bin thật sự "chuyển động cùng nhịp với ngực", bin nào chỉ là nhiễu / vật tĩnh / chuyển động của thứ khác?

Ví dụ số (từ dữ liệu thật, một recording): bin ngực nằm ở bin tuyệt đối 9 trong 144/146 cửa sổ (còn 2 cửa sổ ở bin 8). Trung bình trên 146 cửa sổ và trên các ô tim 0.8–3 Hz (ô 13..21), |gamma|^2 của bin cách ngực 1 bin là 0.05–0.07, cách 2 bin 0.03–0.05, cách 4 bin 0.02–0.04. Bản thân bin ngực luôn bằng 1 (do định nghĩa). Một mạng nhận cả 18 bin cần được cho biết "bin này liên hệ với ngực đến đâu", và `xr` là câu trả lời dạng số, theo từng tần số.

Nếu bỏ bước này: mạng chỉ có công suất `m40` (bước 05) và `bsm` (bước 06). Công suất không phân biệt được "bin có năng lượng tim vì nó cùng nhịp với ngực" với "bin có năng lượng vì nhiễu hay một vật khác rung ở cùng tần số". Phần **pha** của coherency (kênh Im) còn cho biết bin đó trễ hay sớm bao nhiêu so với ngực ở tần số đó, thông tin mà công suất không có.

## 3. Repo làm gì

### 3.1 Tín hiệu đưa vào: `pm`, phần điều chế pha
Trong `compute`, `s` là trung bình theo thời gian (phasor tĩnh), `zd = z - s` là phần động, và `pm` là thành phần của `zd` vuông góc với `s`, tức phần điều chế pha:

```python
# core/feature_extraction.py L379-393
        chest_bin, _ = detect_chest(m40, WINDOW_BINS)
        chest_col = torch.as_tensor(chest_bin - int(WINDOW_BINS[0]), device=self.device)       # (B,) column of the chest bin
        pm = (zd * torch.conj(s) / (s.abs() + 1e-12)).imag                                      # (B, 2000, 12, nb) real
        xp = self._segment_spectra(pm, DBP_SEGMENT_FRAMES, DBP_SEGMENT_HOP, self.dbp_tapers)   # (B, 12, 800, 12, nb)
        auto = (xp.abs() ** 2).mean(1)                                                          # (B, 800, 12, nb)
        xp_chest = xp[torch.arange(B, device=self.device), :, :, :, chest_col]                  # (B, 12, 800, 12) reference bin
        cross = (torch.conj(xp_chest)[..., None] * xp).mean(1)                                  # (B, 800, 12, nb)
        cross_adjacent = (torch.conj(xp[..., :-1]) * xp[..., 1:]).mean(1)                       # (B, 800, 12, nb - 1)
        del xp, xp_chest
        rows = torch.arange(B, device=self.device)
        # xr / xra: cell means of the channel-summed spectra
        cross_cell = torch.einsum("cf,nfib->ncb", self.cells_dbp_positive.to(cross.dtype), cross)
        auto_cell = torch.einsum("cf,nfib->ncb", self.cells_dbp_positive, auto)
        gamma = cross_cell / torch.sqrt(auto_cell[rows, :, chest_col][:, :, None] * auto_cell + 1e-30)     # (B, 40, nb)
        out["xr"] = self._re_im_abs2(gamma.transpose(1, 2)[:, None])
```

Giải thích từng dòng:
- `pm = Im[zd * conj(s)] / |s|`: nếu viết `zd = a + i b` trong hệ trục quay theo `s`, thì `pm = b * ...` là thành phần xoay quanh gốc (pha), còn thành phần cùng phương `s` là biến thiên biên độ. Với dịch chuyển nhỏ, phần pha chính là chuyển động theo chiều đường ngắm (suy luận từ công thức; docstring gọi nó là "phase-modulation part"). Vì `gamma` bất biến theo thang tín hiệu nên việc chia `|s|` một lần hay hai lần không ảnh hưởng đến `xr`.
- `xp`: FFT multitaper của `pm` trên các đoạn 4 s (800 frame), hop 2 s (400 frame), nên một cửa sổ 10 s có 4 đoạn (bắt đầu ở frame 0, 400, 800, 1200); 3 taper DPSS; vậy có 3 x 4 = 12 phổ cho mỗi (kênh, bin) (trục thứ hai của `xp` có độ dài 12).
- `auto = mean(|xp|^2)`: tự phổ, trung bình trên 12 phổ đó.
- `xp_chest`: lấy phổ của **bin ngực** (cột `chest_col`) cho từng kênh; `cross = mean(conj(X_chest) * X_b)`: liên phổ (cross-spectrum) giữa bin ngực và mọi bin b, **cùng kênh**, trung bình trên 12 phổ.
- `cross_cell`, `auto_cell`: hai phép `einsum` cộng **theo kênh** (chỉ số `i`, 12 kênh) và lấy trung bình trên các bin FFT dương của từng ô (`cells_dbp_positive`). Kết quả shape `(B, 40, nb)`.
- `gamma = cross_cell / sqrt(auto_cell[chest] * auto_cell[b])`: **coherency phức** của bin b với bin ngực, trong từng ô tần số. Mẫu số là tự phổ của bin ngực nhân tự phổ của bin b (`1e-30` chỉ để tránh chia 0).

Công thức dạng text (X = FFT multitaper của `pm`; j = bin ngực; c = kênh; <.> = trung bình trên 12 phổ taper-đoạn; M+ = trung bình trên các bin tần số dương của ô):

    gamma_b(ô) = M+ sum_c <conj(X^c_j) X^c_b>  /  sqrt( M+ sum_c <|X^c_j|^2>  *  M+ sum_c <|X^c_b|^2> )

### 3.2 Vì sao chỉ lấy tần số dương, và vì sao nhiều ô trùng nhau

```python
# core/feature_extraction.py L198-209
def positive_cell_matrix(freqs, edges):
    """As `cell_matrix` but averaging only the POSITIVE frequency bins (keeps the sign of the cross-spectral phase)."""
    matrix = np.zeros((len(edges) - 1, len(freqs)))
    positive = freqs > 0
    for i in range(len(edges) - 1):
        member = positive & (freqs >= edges[i]) & (freqs < edges[i + 1])
        if not member.any():
            d = np.where(positive, np.abs(freqs - 0.5 * (edges[i] + edges[i + 1])), np.inf)
            member = np.zeros_like(positive)
            member[np.argmin(d)] = True
        matrix[i] = member / member.sum()
    return matrix
```

`pm` là tín hiệu thực, nên phổ của nó đối xứng liên hợp: `X(-f) = conj(X(f))`, vậy liên phổ ở `-f` bằng liên hợp của liên phổ ở `+f` (phần ảo đổi dấu). Nếu gộp cả hai nửa (như `cell_matrix` dùng cho `m40`), phần ảo triệt tiêu và mất dấu của pha; vì thế `xr` chỉ trung bình trên bin dương (suy luận từ tính chất tín hiệu thực, khớp với docstring "keeps the sign of the cross-spectral phase").

Hệ quả cần biết (đã chạy thật): độ phân giải FFT 4 s là 0.25 Hz (`_FREQ_DBP`, L212), trong khi 40 ô log bắt đầu từ 0.1 Hz. Ô nào không chứa bin FFT dương nào thì lấy bin gần tâm nhất (dòng `if not member.any()`). Kết quả: 8 ô đầu (0.1–0.347 Hz) đều dùng đúng một bin 0.25 Hz, nên 8 giá trị `xr[..., 0..7]` **giống hệt nhau từng bit** (đã kiểm tra bằng `np.array_equal`); trong 20 ô đầu chỉ có 8 bin FFT khác nhau (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0 Hz). Từ ô 20 (2.236–2.612 Hz) mới có ô chứa ≥ 2 bin, và ô 39 (42.8–50 Hz) chứa 28 bin. Với vùng tim 0.8–3 Hz (ô 13..21), mỗi ô chỉ trung bình trên 1–2 bin FFT.

### 3.3 Đóng gói 3 kênh

```python
# core/feature_extraction.py L343-347
    @staticmethod
    def _re_im_abs2(gamma):
        """(B, G, nb, 40) complex -> (B, 3 G, nb, 40) float32: Re, Im, |.|^2 of every group, group-major."""
        r = torch.stack([gamma.real, gamma.imag, gamma.abs() ** 2], 2)
        return r.reshape(gamma.shape[0], -1, *gamma.shape[-2:]).to(torch.float32).cpu().numpy()
```

Với `xr` có G = 1 nên ra 3 kênh: kênh 0 = Re, kênh 1 = Im, kênh 2 = |gamma|^2 (độ lớn bình phương, magnitude-squared coherence). Tại bin ngực, `gamma = 1` nên (Re, Im, |.|^2) = (1, 0, 1): đã kiểm tra trên dữ liệu thật (min = max = 1.0). Dải giá trị trên reading 0: Re từ -0.63 đến 1.0, Im từ -0.61 đến 0.53, |gamma|^2 từ 1.1e-7 đến 1.0.

### 3.4 Bước 08 chỉ chọn key

```python
# core/preprocessing_steps.py L342-344
    if all_maps is None:
        all_maps = _map_pass((grid512, None, None), invalid, duration_s, COARSE_READINGS, device)
    return _pick_maps(all_maps, invalid, duration_s, COARSE_READINGS, ("xr",))
```

Toàn bộ tính toán nằm trong `WindowMapComputer.compute` (một lượt duy nhất cho `m40, hf, xr, xra, xr_rx, xra_rx, bsm, chest`, bước 05 trả `all_maps`); bước 08 chỉ lấy key `"xr"`. Đầu vào/đầu ra khác (csp, psd...) của builder nghiên cứu không được triển khai (docstring `step_08`, L336-338).

## 4. Thuật toán gốc và tác dụng
**Magnitude-squared coherence và coherency phức, ước lượng bằng multitaper.** Với hai chuỗi x và y, liên phổ S_xy(f) là kỳ vọng của tích `conj(X(f)) Y(f)`; coherency là `S_xy / sqrt(S_xx S_yy)`, một số phức có độ lớn trong [0, 1] (mức độ hai chuỗi liên hệ tuyến tính ở tần số f) và góc là độ lệch pha giữa chúng; magnitude-squared coherence (MSC) là bình phương độ lớn đó. Điều quan trọng: nếu không lấy trung bình thì `|gamma|^2` luôn bằng 1 với mọi cặp tín hiệu, nên chất lượng ước lượng phụ thuộc hoàn toàn vào việc lấy trung bình (nhiều đoạn, nhiều taper). Multitaper cho nhiều phổ gần như độc lập từ cùng một đoạn dữ liệu bằng các cửa sổ DPSS trực giao, nên giảm phương sai mà không cần đoạn dài.

Tham số trong repo:
- đoạn 800 frame (4 s), hop 400 (`DBP_SEGMENT_FRAMES, DBP_SEGMENT_HOP`, L103), 4 đoạn mỗi cửa sổ 10 s, các đoạn chồng 50%;
- `DBP_TAPERS = dpss(800, 2.0, 3)`: NW = 2, K = 3 taper (L104); với đoạn dài 4 s thì NW = 2 tương ứng nửa băng thông 0.5 Hz = 2 bin FFT (suy ra từ NW/T);
- 12 phổ (3 taper x 4 đoạn) được trung bình *trước* khi chia, rồi cộng thêm trên 12 kênh và trên các bin trong ô;
- bin tham chiếu = bin ngực của chính cửa sổ đó (do `detect_chest`, bước 05), nên "bin cách ngực k" luôn có nghĩa tương đối.

Cái nó cho mà cách đơn giản hơn không có: so với tương quan thời gian (một số cho cả dải), `xr` cho một số phức **theo từng tần số**, nên mạng thấy được "bin này liên hệ với ngực ở 1.2 Hz nhưng không ở 0.3 Hz", và thấy cả dấu độ trễ pha.

Về sai lệch (bias) của MSC ước lượng từ ít mẫu: giá trị dương ngay cả khi hai tín hiệu độc lập, cỡ 1/(số phổ độc lập hiệu dụng) (kiến thức chung, chưa đối chiếu toàn văn Carter-Knapp-Nuttall 1973). Trong dữ liệu thật, |gamma|^2 trung bình ở các bin xa ngực là 0.02–0.05; con số này không tách được thành "liên hệ thật" và "sàn bias" nếu không có thêm kiểm tra (suy luận).

## 5. Nguồn: đọc chỗ nào, bài nói gì

### 5.1 Thomson 1982, *Spectrum estimation and harmonic analysis* (KEY `thomson1982`, toàn văn có)
Đọc: tóm tắt (trang 1) và **Section XIV "Estimation of coherence and polyspectra"** (trang 33–34 của PDF).

> "In addition to the basic estimation procedure, we show its applicability to estimating coherence and polyspectra." [src:thomson1982 p.1]

Giải thích: bài multitaper gốc nói thẳng rằng cùng bộ ước lượng dùng cho phổ công suất cũng dùng cho coherence. Repo dùng chính đó: phổ eigencoefficient (DPSS) của `pm`, rồi tích chéo.

> "Naive estimators of these functions (i.e., those corresponding to the periodogram or simple use of ensemble equations for estimators) are typically badly biased and depend strongly on data preprocessing and the relative group delay between the various components involved in the estimate." [src:thomson1982 p.33]

Giải thích: Thomson cảnh báo ước lượng coherence "ngây thơ" (từ periodogram) bị lệch và nhạy với trễ nhóm giữa các thành phần. Với radar, các range bin có trễ khác nhau (Pi-ViMo ở dưới đo trễ cỡ 0–200 ms giữa các bin); đây là lý do để dùng taper DPSS thay vì FFT thô, và lý do nên nhớ rằng `xr` chưa hết bias.

> "will have almost the same distribution as is usually assigned to squared coherence estimates for K independent replications of the pair of series." [src:thomson1982 p.33]

Giải thích: câu này nói về squared coherence tính từ K eigencoefficient (K taper) của cặp chuỗi: phân phối gần như của K bản sao độc lập. Đây là cơ sở để coi 3 taper là 3 "mẫu" khi trung bình liên phổ. Công thức (14.1)-(14.2) bị mất trong bản text, nên tôi không trích chúng.

> "In addition, one may use composite methods, so that if enough data are available to form T nearly independent subsets, then one can form the cross-spectral estimates" [src:thomson1982 p.33]

Giải thích: ghép nhiều tập con (ở đây là 4 đoạn 4 s) với K taper, đúng cấu trúc "3 taper x 4 đoạn = 12 phổ" của repo.

> "If, on the other hand, the segments are not independent but are considerably overlapped subsets of a single longer data set, then the improvement is not as dramatic." [src:thomson1982 p.33]

Giải thích: các đoạn của repo chồng 50% (hop 400 trên đoạn 800), nên 12 phổ không độc lập hoàn toàn; mức giảm phương sai thực tế thấp hơn mức "12 bản sao độc lập" (cùng ý với câu Thomson).

> "When the spectrum of the processes contains lines in addition to background components, the interpretation of the usual coherence estimate becomes much more difficult" [src:thomson1982 p.33]

Giải thích: tín hiệu ngực có thành phần dạng vạch (nhịp thở, nhịp tim và hài của chúng) cộng với nền; Thomson nói coherence thông thường khó diễn giải khi vạch và nền có pha liên phổ khác nhau. Repo không xử lý riêng vạch (không có kiểm định F cho vạch); đó là một khác biệt (mục 6).

### 5.2 Pi-ViMo (KEY `2023_pi_vimo_zhang`, toàn văn có)
Đọc: Section 1 (trang 2), Section 2.3 "Coherent Combining" (trang 7–9), Section 5 "Related Work" (trang 20). (Tôi không đọc để lấy tên tạp chí; trang đầu ghi "A PREPRINT - MARCH 27, 2023".)

> "selects a single range bin containing vital signs based on criteria such as maximum magnitude [1] or phase changes [2], coherency between magnitude and phase fluctuation [3]." [src:2023_pi_vimo_zhang p.2]

Giải thích: các phương pháp cũ chọn một bin duy nhất theo một tiêu chí. `xr` đi hướng ngược lại: giữ cả 18 bin và cho mạng một tiêu chí "liên hệ với ngực" theo tần số, để mạng tự chọn / kết hợp bin.

> "The results indicate that the movements of different local areas on the chest-wall surface due to vital activities are highly in sync." [src:2023_pi_vimo_zhang p.8]

Giải thích: đây là cơ sở vật lý của `xr`: nếu các vùng ngực chuyển động đồng bộ thì các bin trên ngực phải có coherency cao với bin ngực, còn bin không thuộc ngực thì thấp.

> "We further examine an example, where the radar signals from seven neighbouring rang-bins on the chest surface around the sensing distance of 0.3m." [src:2023_pi_vimo_zhang p.8]

Giải thích: (câu gốc có lỗi chính tả "rang-bins"). Bảng 2 liền sau đó cho tương quan cực đại 0.661–0.978 và trễ 0–200 ms giữa bảy bin kề nhau và một bin tham chiếu. Điều này cho thấy bin kề ngực liên hệ mạnh nhưng không đồng pha, nên cần cả độ lớn lẫn pha (hai kênh Re, Im), không chỉ độ lớn.

> "Each channel has its own transfer function (due to thickness of the chest wall, reflectivity of the surface area and path length) and additive noise." [src:2023_pi_vimo_zhang p.8]

Giải thích: mô hình của Pi-ViMo cho mỗi bin là cùng một nguồn tín hiệu qua một "kênh" có biên độ và pha riêng, cộng nhiễu. Coherency phức `gamma_b` chính là ước lượng, theo từng tần số, hệ số (biên độ x pha) của kênh bin b so với bin ngực. Pi-ViMo dùng cross-correlation theo thời gian để ước lượng trễ rồi cộng đồng pha (Algorithm 2, p.9); repo không cộng đồng pha mà đưa coherency cho mạng học.

> "Choi et al. incorporated amplitude information by choosing one range bin according to the magnitude-phase coherency (MPC) index in [3]." [src:2023_pi_vimo_zhang p.20]

Giải thích: Pi-ViMo nhắc Choi 2021 (MPC) như một tiêu chí chọn bin. MPC là coherency giữa **biên độ và pha** *của cùng một bin*; `xr` là coherency giữa **bin b và bin ngực** của cùng đại lượng (pha). Hai khái niệm khác nhau dù cùng tên "coherency". Toàn văn Choi 2021 không truy cập được trong môi trường này, nên tôi không mô tả công thức MPC.

### 5.3 Nguồn không có toàn văn
- **Carter, Knapp, Nuttall 1973** (ước lượng magnitude-squared coherence qua FFT chồng đoạn): toàn văn không truy cập được trong môi trường này. Danh mục tham khảo của Thomson (trang 38 của PDF) có liệt kê các bài của Carter về thống kê và bias của MSC, nhưng tôi không có nội dung của chúng. Phần MSC / bias ở mục 4 là (kiến thức chung, chưa đối chiếu toàn văn).
- **Choi 2021 (MPC / SPC)**: toàn văn không truy cập được; chỉ biết qua câu của Pi-ViMo ở trên.
- **Slepian 1978 (DPSS)**: không có toàn văn; Thomson 1982 dùng DPSS và là nguồn mở thay thế.

### 5.4 Yu 2026 và ars2026_envelope: có đọc, không gần
- Yu et al. 2026 (`2026_yu_scg_cardiac_beamforming_fmcw`, Frontiers in Physiology) làm SCG bằng beamforming Capon trên 8 ăng-ten ảo tại **một** range gate. Đọc trang 4 (mô tả pipeline):
> "To suppress static background interference, the mean value of each range bin is subtracted from itself." [src:2026_yu_scg_cardiac_beamforming_fmcw p.4]

Giải thích: phép trừ trung bình theo thời gian của từng bin tương ứng với `zd = z - s` của repo (bỏ thành phần tĩnh trước khi tính phổ). Bài này không tính coherence giữa các bin.
- ars2026_envelope (Marnach, Lücken, Diewald, Adv. Radio Sci. 23, 127-138, 2026, radar 24 GHz) chỉ dùng một bin: 
> "The frequency bin corresponding to the target is identified by the maximum peak in the amplitude spectrum" [src:ars2026_envelope p.5]

Giải thích: ví dụ về cách tiếp cận một-bin theo biên độ cực đại, đối lập với `xr`. Bài không có coherence nhiều bin.

## 6. Khác biệt giữa bài báo và repo
- Thomson dùng eigencoefficient trên **toàn bộ** chuỗi và cho coherence giữa hai *chuỗi*; repo cắt thành 4 đoạn 4 s chồng 50% (phù hợp phần "composite methods" của Thomson) và so sánh hai **range bin** của cùng radar, mỗi cặp cho 12 kênh ảo rồi cộng kênh.
- Thomson nhấn mạnh tách vạch (kiểm định F) và nền trước khi tính coherence; repo không làm (xem Thomson p.33 ở trên).
- Pi-ViMo ước lượng trễ rồi **cộng đồng pha** bin để có tín hiệu tốt hơn; repo không cộng mà xuất coherency làm đặc trưng.
- Repo coherency tính cho tín hiệu pha `pm` (thực); phổ cross lấy trên tần số dương rồi chia ô log, nên ở tần số thấp nhiều ô trùng một bin FFT (mục 3.2).
- Repo cộng **liên phổ phức** trên 12 kênh trước khi chuẩn hoá. Nếu các kênh có pha liên phổ khác nhau (ví dụ do hình học mảng) chúng có thể triệt tiêu nhau (suy luận; chưa kiểm tra bằng thực nghiệm). Bước 13 là biến thể chia thành 4 nhóm kênh.

## 7. Chưa xác minh / lưu ý
- Không xác minh được lý do tác giả repo chọn K = 3, NW = 2, đoạn 4 s (không có tài liệu trong repo mà tôi đọc nói điều này).
- Công thức (14.1)-(14.2) của Thomson mất trong bản text; câu trích chỉ nói về phân phối, không phải công thức cụ thể. Dạng `conj(X_l) X_m` ở mục 3.1 là phép tính chuẩn của liên phổ, được đối chiếu với code, không với công thức trong bài.
- Giá trị |gamma|^2 ở bin xa ngực (0.02–0.05) gồm cả liên hệ thật lẫn sàn bias; không tách được.
- Mọi con số "dữ liệu thật" trong file này lấy từ **một** recording (`20261105_Bao_lan1`, reading 0, 146 cửa sổ); chưa so sánh giữa người đo.
- Đặc trưng `xr` trong mạng có được cắt quanh ngực hay không do `map_inputs.py` quyết định; tôi chỉ xác nhận `dbp_extra_streams` ghép nó theo trục kênh (L184-190), chưa đọc phần crop.
