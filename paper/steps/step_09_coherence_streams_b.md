# Bước 09 — coherence-streams-b (stream `xra`)
> Mức chắc chắn tổng thể: B (cùng ước lượng coherency multitaper như bước 08, nên cùng nguồn Thomson 1982; việc dùng cặp bin kề làm đặc trưng, thay vì cặp với bin ngực, là thiết kế của repo; Pi-ViMo có phép đo tương quan giữa các bin kề nhau nhưng để làm việc khác)

## 1. Tóm tắt (vào → ra)
- **Vào**: `all_maps` của bước 05 (cùng một lượt `WindowMapComputer.compute` với bước 08; không tính lại), hoặc `grid512` + `invalid` (khi đó lặp lại cả lượt).
- **Ra**: `xra`, shape `(nW, 3, 18, 40)` float32; 3 kênh = (Re, Im, |gamma|^2) của coherency giữa bin b và bin b+1 theo 40 ô tần số dương log (0.1–50 Hz). Bin cuối (hàng 17, tức bin tuyệt đối 20) không có bin kề nên được **gán bằng 1** (Re = 1, Im = 0, |.|^2 = 1). Đã kiểm tra trên dữ liệu thật.
- **Lưu ở**: `data/features/20261105_Bao_lan1.npz`, key `maps/<go>/xra`. Reading 0 có shape `(146, 3, 18, 40)` float32; mỗi reading khác `(30, 3, 18, 40)`.
- **Ai dùng**: `dbp-learned-bin-selector-cnn`, `dbp-subbin-augmented-cnn` (recipes.py L107, L108); `dbp_extra_streams` (map_inputs.py L184-190) ghép `bsm, xr, xra` theo trục kênh (3 + 3 + 3 = 9 kênh phụ cho nhánh `NXa2n_dbp`, theo map_inputs.py L162).

## 2. Bài toán cần giải
`xr` (bước 08) so từng bin với **bin ngực**. Nó có hai điểm yếu:
1. Nó phụ thuộc vào việc bin ngực được chọn đúng. Nếu `detect_chest` chọn lệch một bin (đo thật: 144/146 cửa sổ chọn bin 9, 2 cửa sổ chọn bin 8, tức quyết định có biến thiên), cả hàng `xr` bị "đo so với tham chiếu sai".
2. Nó chỉ nói "bin b giống ngực đến đâu", không nói **ngực bắt đầu và kết thúc ở đâu**.

`xra` trả lời câu hỏi khác, không cần biết bin ngực: "bin b có chuyển động cùng nhịp với hàng xóm b+1 của nó không?". Vùng thân người là một khối liền; trong khối đó các bin kề nhau có coherency cao và pha biến thiên đều theo độ sâu, còn ở rìa, hay giữa hai vật khác nhau, coherency tụt. Vì vậy `xra` giống một "bản đồ biên" theo chiều range, mà mạng có thể dùng để đoán chỗ thân người nằm, không cần tham chiếu cố định (suy luận về công dụng; repo không có tài liệu nói rõ mục đích này).

Ví dụ số thật (reading 0, trung bình 146 cửa sổ, các ô tim 0.8–3 Hz): |gamma|^2 của cặp (b, b+1) cho bin tuyệt đối b = 3..19 lần lượt là 0.557, 0.362, 0.560, 0.248, 0.059, 0.072, 0.050, 0.062, 0.053, 0.054, 0.029, 0.040, 0.156, 0.033, 0.019, 0.037, 0.023. Có hai điều đáng chú ý. Bốn cặp đầu (bin 3..7, tức 14–33 cm) rất cao (0.25–0.56). Cặp (15, 16) cũng nhô lên 0.156 giữa vùng nền ~0.03. Tôi không biết hai hiện tượng này do vật gì gây ra (suy luận: bin gần radar thường bị rò / tín hiệu tĩnh mạnh chung; không kiểm chứng được).

Nếu bỏ bước này: mạng mất thông tin cấu trúc không gian theo chiều range ngoài những gì `xr` cho (và `xr` phụ thuộc bin ngực).

## 3. Repo làm gì

### 3.1 Cặp bin kề

```python
# core/feature_extraction.py L381-387
        pm = (zd * torch.conj(s) / (s.abs() + 1e-12)).imag                                      # (B, 2000, 12, nb) real
        xp = self._segment_spectra(pm, DBP_SEGMENT_FRAMES, DBP_SEGMENT_HOP, self.dbp_tapers)   # (B, 12, 800, 12, nb)
        auto = (xp.abs() ** 2).mean(1)                                                          # (B, 800, 12, nb)
        xp_chest = xp[torch.arange(B, device=self.device), :, :, :, chest_col]                  # (B, 12, 800, 12) reference bin
        cross = (torch.conj(xp_chest)[..., None] * xp).mean(1)                                  # (B, 800, 12, nb)
        cross_adjacent = (torch.conj(xp[..., :-1]) * xp[..., 1:]).mean(1)                       # (B, 800, 12, nb - 1)
        del xp, xp_chest
```

`xp` là FFT multitaper của `pm` (xem bước 08 mục 3.1: 3 taper x 4 đoạn 4 s = 12 phổ cho mỗi kênh và bin). `cross_adjacent` lấy phổ của bin b+1 (`xp[..., 1:]`) nhân liên hợp phổ của bin b (`xp[..., :-1]`) rồi trung bình trên 12 phổ; có `nb - 1 = 17` cặp. Cùng một `xp` và `auto` dùng chung với `xr`, nên chi phí thêm nhỏ.

### 3.2 Chuẩn hoá, gán bin cuối, đóng gói

```python
# core/feature_extraction.py L394-397
        cross_adj_cell = torch.einsum("cf,nfib->ncb", self.cells_dbp_positive.to(cross_adjacent.dtype), cross_adjacent)
        gamma_adj = cross_adj_cell / torch.sqrt(auto_cell[:, :, :-1] * auto_cell[:, :, 1:] + 1e-30)
        gamma_adj = torch.cat([gamma_adj, torch.ones_like(gamma_adj[:, :, :1])], 2)
        out["xra"] = self._re_im_abs2(gamma_adj.transpose(1, 2)[:, None])
```

- `cross_adj_cell`: cộng theo 12 kênh và trung bình trên các bin FFT **dương** của ô (cùng ma trận `cells_dbp_positive` như `xr`, xem bước 08 mục 3.2).
- `auto_cell[..., :-1] * auto_cell[..., 1:]`: tích hai tự phổ (đã cộng kênh, đã vào ô) của bin b và bin b+1.
- `torch.cat([..., ones])`: thêm một "bin" cuối bằng 1 để giữ đủ 18 hàng. Đó là một **quy ước**, không phải đo; giá trị 1 giống giá trị của bin ngực trong `xr`.
- `_re_im_abs2`: xếp (Re, Im, |.|^2) (xem bước 08 mục 3.3).

Công thức text, với c = kênh, <.> = trung bình trên 12 phổ (3 taper x 4 đoạn), M+ = trung bình trên bin tần số dương của ô:

    gamma_b(ô) = M+ sum_c <conj(X^c_b) X^c_{b+1}>  /  sqrt( M+ sum_c <|X^c_b|^2>  *  M+ sum_c <|X^c_{b+1}|^2> ),   b = 0..16
    gamma_17   = 1   (gán tay)

Phần ảo của `gamma_b` là độ trễ pha giữa hai bin kề ở tần số đó: dấu của Im cho biết bin sâu hơn đi trước hay sau. Trong dữ liệu thật (reading 0, ô tim 0.8–3 Hz), trung bình của |Im| theo cặp bin nằm trong khoảng 0.03–0.09; đây chỉ là mô tả số, tôi không diễn giải vật lý.

### 3.3 Bước 09 chỉ chọn key

```python
# core/preprocessing_steps.py L353-355
    if all_maps is None:
        all_maps = _map_pass((grid512, None, None), invalid, duration_s, COARSE_READINGS, device)
    return _pick_maps(all_maps, invalid, duration_s, COARSE_READINGS, ("xra",))
```

Các tên `xrt`, `xrc` của builder nghiên cứu không được triển khai (docstring `step_09`, L350).

## 4. Thuật toán gốc và tác dụng
Cùng thuật toán với bước 08: **coherency phức bằng multitaper** (liên phổ chuẩn hoá bằng hai tự phổ, trung bình trên K taper và nhiều đoạn). Khác ở đây là **cặp được so**: (b, b+1) thay vì (ngực, b). Các tham số (đoạn 800 frame, hop 400, DPSS NW = 2, K = 3, 12 phổ, cộng 12 kênh, 40 ô dương) giống hệt bước 08; xem mục 4 của bước 08.

Tác dụng so với cách đơn giản (tương quan thời gian giữa hai bin): cho một số phức theo từng tần số, nên mạng có cả mức liên hệ lẫn độ trễ pha riêng cho vùng nhịp thở và vùng tim.

Lưu ý do cách chia ô: ở tần số thấp 8 ô đầu dùng chung bin 0.25 Hz nên `xra[..., 0..7]` giống nhau từng bit (đã kiểm chứng bằng `np.array_equal` trên `maps/0/xra` của recording thật).

## 5. Nguồn: đọc chỗ nào, bài nói gì

### 5.1 Thomson 1982 (KEY `thomson1982`, toàn văn có)
Đọc: Section XIV (trang 33–34 của PDF), như bước 08. Các trích đoạn ở bước 08 (coherence qua eigencoefficient; composite methods; segment chồng) áp dụng nguyên cho `xra`. Thêm một câu nói về bản chất của liên phổ:

> "These problems are treated together as, typically, the estimators involve averages of products of Fourier transforms of one or more series, at the same or different frequencies." [src:thomson1982 p.33]

Giải thích: Thomson mô tả cả coherence và polyspectra là trung bình của các tích biến đổi Fourier. `cross_adjacent = conj(X_b) X_{b+1}` đúng là một tích như vậy; nó cho hai "chuỗi" là hai range bin của cùng cảm biến, tại cùng tần số.

> "Naive estimators of these functions (i.e., those corresponding to the periodogram or simple use of ensemble equations for estimators) are typically badly biased and depend strongly on data preprocessing and the relative group delay between the various components involved in the estimate." [src:thomson1982 p.33]

Giải thích: giữa hai bin kề có độ trễ (Pi-ViMo ở dưới), nên cảnh báo của Thomson về "relative group delay" đúng cho `xra` còn hơn cho `xr` (bin kề: độ trễ nhỏ nhưng tỷ lệ so với chu kỳ dao động ở tần số cao không nhỏ). Đây là lý do nên giữ cả phần ảo.

### 5.2 Pi-ViMo (KEY `2023_pi_vimo_zhang`, toàn văn có)
Đọc: Section 2.3.1 "Measurement study" (trang 8, kèm Bảng 2).

> "We further examine an example, where the radar signals from seven neighbouring rang-bins on the chest surface around the sensing distance of 0.3m." [src:2023_pi_vimo_zhang p.8]

Giải thích: (câu gốc có lỗi chính tả "rang-bins"). Bảng 2 ngay dưới liệt kê tương quan cực đại 0.661, 0.978, 0.860, 0.851, 0.737, 0.707, 0.704 và độ trễ 100, 0, 0, 0, -50, 0, 200 ms giữa bảy bin kề và một bin tham chiếu. Tức bin kề nhau trên ngực **có liên hệ mạnh nhưng với độ trễ khác nhau**; đó là cơ sở vật lý cho việc đo liên hệ của cặp bin kề và giữ cả pha. Pi-ViMo đo tương quan theo thời gian bằng cross-correlation, không phải theo tần số như `xra`.

> "The results indicate that the movements of different local areas on the chest-wall surface due to vital activities are highly in sync." [src:2023_pi_vimo_zhang p.8]

Giải thích: nếu ngực chuyển động đồng bộ thì dọc theo bề mặt ngực coherency giữa các bin kề phải cao; ngoài ngực, thấp. Đó là điều `xra` nhắm tới; không có đoạn nào của bài nói "đo coherency của bin kề làm đặc trưng cho mạng" (không tìm thấy đoạn trong bài nói trực tiếp điều này).

### 5.3 Nguồn không có toàn văn
- **Carter, Knapp, Nuttall 1973** (magnitude-squared coherence): toàn văn không truy cập được trong môi trường này. Việc `|gamma|^2` là magnitude-squared coherence và việc nó thiên lệch dương khi ít mẫu là (kiến thức chung, chưa đối chiếu toàn văn).
- **Choi 2021 (MPC / SPC)**: toàn văn không truy cập được; chỉ biết MPC qua câu nhắc đến trong Pi-ViMo p.20 (xem bước 08).

### 5.4 Yu 2026, ars2026_envelope
Đã đọc, không có đoạn nào nói về coherency giữa các bin kề (Yu 2026 làm beamforming Capon tại một range gate; ars2026 dùng một bin). Không ép nguồn.

## 6. Khác biệt giữa bài báo và repo
- Không bài nào trong số đã đọc dùng coherency giữa các bin kề làm kênh đầu vào mạng; đây là thiết kế của repo.
- Bin cuối được gán 1 (không có trong bài nào); với mạng, hàng này mang giá trị hằng, không có thông tin.
- Thomson tính coherence giữa hai chuỗi *khác nhau*; ở đây hai "chuỗi" là hai range bin của cùng cửa sổ, có chung nhiễu nhiệt/pha của bộ dao động (suy luận: nhiễu chung giữa bin kề có thể nâng |gamma| mà không phải do chuyển động ngực).

## 7. Chưa xác minh / lưu ý
- Không rõ lý do vật lý của |gamma|^2 cao ở bin 3..7 và ở cặp (15, 16) trong recording thử; chỉ báo số.
- Các con số lấy từ một recording (`20261105_Bao_lan1`), reading 0.
- Giả thuyết "xra là bản đồ biên của thân người" là suy luận về công dụng; không có tài liệu trong repo hay bài báo xác nhận.
