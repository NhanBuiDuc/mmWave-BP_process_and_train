# Bước 13 — channel-grouped-streams (`xr_rx`, `xra_rx`)
> Mức chắc chắn tổng thể: C (không tìm thấy bài tương ứng với việc chia 12 kênh ảo thành 4 nhóm RX rồi tính coherency riêng từng nhóm; ước lượng coherency bên dưới là của bước 08/09, nên có nguồn Thomson 1982 cho phần đó, nhưng riêng quyết định *nhóm kênh* là thiết kế của repo)

## 1. Tóm tắt (vào → ra)
- **Vào**: `all_maps` của bước 05 (cùng một lượt `WindowMapComputer.compute`; không tính lại), hoặc `grid512` + `invalid` (khi đó lặp cả lượt).
- **Ra**: hai mảng `xr_rx` và `xra_rx`, mỗi mảng shape `(nW, 12, 18, 40)` float32. 12 kênh = 4 nhóm RX x 3 (Re, Im, |gamma|^2), xếp **theo nhóm trước** (kênh 3g, 3g+1, 3g+2 = Re, Im, |.|^2 của nhóm g). Đã kiểm tra: tại bin ngực của `xr_rx`, các kênh nhóm 0 là (1, 0, 1).
- **Lưu ở**: `data/features/20261105_Bao_lan1.npz`, key `maps/<go>/xr_rx` và `maps/<go>/xra_rx`. Reading 0 có shape `(146, 12, 18, 40)` float32; mỗi reading khác `(30, 12, 18, 40)`.
- **Ai dùng**: mạng `dbp-multistream-cnn` (recipes.py L106: `extra_streams=("bsm", "xr_rx", "xra_rx", "hf")`). `dbp_extra_streams` (map_inputs.py L184-190) lấy tên có dấu gạch dưới (`xr_rx`, `xra_rx`) từ `features["grp"]`, tên khác từ `features["dbp"]`. Hai mạng kia (learned-bin-selector, subbin-augmented) dùng `xr`, `xra` không nhóm.

## 2. Bài toán cần giải
Radar IWR6843AOP có 3 anten phát (TX) và 4 anten thu (RX), cho 12 kênh ảo (thứ tự kênh = TX slot x 4 + RX). Ở bước 08/09 coherency được tính trên **tổng** của cả 12 kênh. Phép cộng này là phép cộng *số phức* của các liên phổ, rồi mới chuẩn hoá. Có hai khả năng làm hại việc cộng đó (cả hai là suy luận, chưa kiểm chứng bằng thực nghiệm riêng):
1. Các kênh khác nhau ở **vị trí anten**, nên chúng thấy cùng chuyển động ngực với pha hằng số khác nhau; cộng thẳng liên phổ phức của chúng có thể triệt tiêu một phần nhau (xem Yu 2026 ở mục 5 về việc pha thay đổi giữa các phần tử mảng).
2. Cộng hết kênh vứt bỏ thông tin "nhóm kênh nào cho coherency cao hơn", mà một mạng có thể tận dụng.

Bước 13 là một biến thể: chỉ cộng trong **từng nhóm 3 kênh** có cùng RX (cùng anten thu, ba TX khác nhau), để cho ra 4 bộ coherency thay vì 1. Mạng nhận 4 nhóm x 3 = 12 kênh, nhiều gấp 4 lần `xr` (3 kênh). Docstring của `step_13` ghi: "The research builder also groups by tx and ch: not deployed", tức nhóm theo RX là một lựa chọn trong số các cách nhóm đã thử, và chỉ cách này ("rx") được triển khai. Lý do chọn vì sao không có trong code hay tài liệu tôi đọc.

Một dữ kiện đo thật liên quan đến cái giá của việc chia nhỏ: ở bin kề ngực (bin chest+1), trung bình |gamma|^2 trên các ô tim 0.8–3 Hz (ô 13..21) và trên 146 cửa sổ của reading 0 là 0.05 cho `xr` (cộng 12 kênh) và 0.095–0.130 cho 4 nhóm của `xr_rx` (cộng 3 kênh: 0.126, 0.130, 0.095, 0.106). Nhóm nhỏ hơn thì sàn của |gamma|^2 cao hơn. Điều đó phù hợp với việc ước lượng coherence từ ít mẫu hơn bị lệch dương nhiều hơn (kiến thức chung, chưa đối chiếu toàn văn Carter-Knapp-Nuttall 1973; đây là suy luận, không tách được với khả năng "nhóm thật sự coherent hơn").

## 3. Repo làm gì

### 3.1 Định nghĩa nhóm

```python
# core/feature_extraction.py L115-117
# channel grouping of xr / xra deployed in v8.2 (option "rx"): the 3 TX of each RX, group g = channels {g, g + 4, g + 8}
RX_GROUPS = [np.array([r, r + 4, r + 8]) for r in range(4)]
RX_GROUP_MATRIX = np.stack([np.isin(np.arange(N_CHANNELS), g).astype(np.float64) for g in RX_GROUPS])   # (4, 12)
```

Với kênh ảo = TX x 4 + RX, các kênh r, r+4, r+8 là cùng RX r qua 3 TX. `RX_GROUP_MATRIX` là ma trận chọn 0/1 shape (4, 12): hàng g có 1 ở kênh thuộc nhóm g.

### 3.2 Tính coherency theo nhóm

```python
# core/feature_extraction.py L398-410
        # grouped streams (per-RX groups): channel sums restricted to each group
        auto_cell_ch = torch.einsum("cf,nfib->ncib", self.cells_dbp_positive, auto)             # (B, 40, 12, nb)
        cross_cell_ch = torch.einsum("cf,nfib->ncib", self.cells_dbp_positive.to(cross.dtype), cross)
        cross_adj_cell_ch = torch.einsum("cf,nfib->ncib", self.cells_dbp_positive.to(cross_adjacent.dtype), cross_adjacent)
        m = self.rx_group_matrix
        auto_g = torch.einsum("gc,nlcb->nglb", m, auto_cell_ch)                                 # (B, 4, 40, nb)
        gamma_g = torch.einsum("gc,nlcb->nglb", m.to(cross_cell_ch.dtype), cross_cell_ch) \
            / torch.sqrt(auto_g[rows, :, :, chest_col][..., None] * auto_g + 1e-30)
        out["xr_rx"] = self._re_im_abs2(gamma_g.transpose(2, 3))
        gamma_adj_g = torch.einsum("gc,nlcb->nglb", m.to(cross_adj_cell_ch.dtype), cross_adj_cell_ch) \
            / torch.sqrt(auto_g[..., :-1] * auto_g[..., 1:] + 1e-30)
        gamma_adj_g = torch.cat([gamma_adj_g, torch.ones_like(gamma_adj_g[..., :1])], 3)
        out["xra_rx"] = self._re_im_abs2(gamma_adj_g.transpose(2, 3))
```

Giải thích:
- `auto_cell_ch`, `cross_cell_ch`, `cross_adj_cell_ch`: vẫn là trung bình trên bin FFT dương của từng ô, nhưng **giữ trục kênh** (shape `(B, 40, 12, nb)`), thay vì cộng ngay như bước 08/09 (`einsum "...->ncb"`).
- `m` (4 x 12) nhân vào trục kênh (`"gc,nlcb->nglb"`): cho mỗi nhóm g, cộng các kênh thuộc nhóm. Kết quả `(B, 4, 40, nb)`.
- `gamma_g`: cùng công thức coherency với bước 08, nhưng tử số và mẫu số chỉ cộng trong nhóm g; bin tham chiếu vẫn là bin ngực.
- `gamma_adj_g`: tương tự cho cặp bin kề (bước 09), bin cuối gán 1.
- `_re_im_abs2(gamma_g.transpose(2, 3))`: đưa về `(B, 4, nb, 40)` rồi xếp (Re, Im, |.|^2) cho từng nhóm theo thứ tự nhóm, thành `(B, 12, nb, 40)`.

Công thức text, với g = nhóm RX, c thuộc nhóm g (c = g, g+4, g+8), <.> = trung bình 12 phổ, M+ = trung bình trên bin dương của ô:

    gamma_{g,b}(ô) = M+ sum_{c in g} <conj(X^c_j) X^c_b>  /  sqrt( M+ sum_{c in g} <|X^c_j|^2> * M+ sum_{c in g} <|X^c_b|^2> )

(j = bin ngực). Khi nhóm chứa tất cả 12 kênh thì đúng bằng `xr` của bước 08.

### 3.3 Bước 13 chỉ chọn key

```python
# core/preprocessing_steps.py L424-426
    if all_maps is None:
        all_maps = _map_pass((grid512, None, None), invalid, duration_s, COARSE_READINGS, device)
    return _pick_maps(all_maps, invalid, duration_s, COARSE_READINGS, ("xr_rx", "xra_rx"))
```

## 4. Thuật toán gốc và tác dụng
Thuật toán là **coherency phức multitaper** của bước 08/09, tính trên các tập con kênh. Các tham số (đoạn 4 s, hop 2 s, DPSS NW = 2, K = 3, 12 phổ, 40 ô dương) không đổi. Chỉ phép cộng kênh bị giới hạn trong 3 kênh thay vì 12.

Cái cho thêm so với `xr`: 4 bản coherency độc lập tương đối (mỗi RX một bản, cộng 3 TX), tức mạng có thể so sánh giữa các RX. Cái mất: mỗi bản có ít mẫu hơn nên nhiễu hơn (ví dụ số ở mục 2). Tôi không có thực nghiệm so sánh `xr_rx` với `xr` trên chất lượng dự đoán huyết áp trong tay; không khẳng định nhóm nào tốt hơn.

## 5. Nguồn: đọc chỗ nào, bài nói gì
**Nói thẳng: không tìm thấy bài nào trong số đã đọc nói trực tiếp về việc chia kênh ảo thành nhóm theo RX để tính coherency.** Các đoạn dưới đây chỉ làm rõ bối cảnh (ước lượng coherency; pha khác nhau giữa các anten; cách kết hợp anten của bài khác), không chứng minh lựa chọn của repo.

### 5.1 Thomson 1982 (KEY `thomson1982`, toàn văn có)
Đọc: Section XIV, trang 33–34 của PDF (xem bước 08 cho các trích đoạn chính). Một câu đáng nhắc lại cho bài toán "ít mẫu hơn thì sao":

> "will have almost the same distribution as is usually assigned to squared coherence estimates for K independent replications of the pair of series." [src:thomson1982 p.33]

Giải thích: phân phối của coherence phụ thuộc số bản sao độc lập hiệu dụng. Cộng 12 kênh thay vì 3 kênh làm tăng số mẫu hiệu dụng (nếu kênh cho thông tin độc lập, điều chưa kiểm tra), nên hạ sàn của |gamma|^2. Đây là cơ sở lý thuyết cho dữ kiện đo ở mục 2, không phải cho việc nhóm theo RX.

### 5.2 Yu et al. 2026 (KEY `2026_yu_scg_cardiac_beamforming_fmcw`, Frontiers in Physiology)
Đọc: Section 2 phương pháp, trang 4 (pipeline) và trang 6 (beamforming Capon).

> "Due to the different propagation paths between the target and individual receiving antennas, the signal phase exhibits variations across antenna elements within the inter-antenna propagation delay range." [src:2026_yu_scg_cardiac_beamforming_fmcw p.6]

Giải thích: bài mô tả đúng hiện tượng nêu ở mục 2 (khả năng 1): cùng một nguồn nhưng pha ở mỗi phần tử mảng khác nhau. Nếu cộng phức liên phổ các kênh mà không bù pha thì chúng có thể triệt tiêu (suy luận, không phải kết luận của bài).

> "This weight vector is then used to perform a weighted summation of the slow-time complex sequences across the eight antennas at the selected range gate." [src:2026_yu_scg_cardiac_beamforming_fmcw p.4]

Giải thích: cách của Yu là kết hợp các anten bằng **trọng số tìm theo hướng** (Capon, hướng chọn bằng DTW với mẫu SCG), tại một range gate. Repo không bù pha, không có trọng số theo hướng; nó cộng đều trong nhóm cố định và để mạng học. Đây là một cách tiếp cận khác cho cùng một vấn đề (tận dụng mảng anten), nên xếp mức C chứ không B.

### 5.3 Pi-ViMo (KEY `2023_pi_vimo_zhang`)
Đọc: Section 4 (setup, trang 13) và Section 6 Discussion (trang 21).

> "In the experiments, we use a single pair of TX and RX antennas to cover the whole space (FoV region) as shown in the figures." [src:2023_pi_vimo_zhang p.13]

> "Multi-antenna beamforming and steering can improve signal quality and allow vital sign monitoring of multiple subjects." [src:2023_pi_vimo_zhang p.21]

Giải thích: Pi-ViMo chỉ dùng một cặp TX/RX và coi nhiều anten là việc tương lai. Vậy bài này không cung cấp tiền lệ cho việc tách nhóm anten; nó chỉ củng cố rằng dùng mảng đa anten là hướng cải thiện chất lượng tín hiệu (suy luận: động cơ chung với bước 13).

### 5.4 Nguồn khác
- **Mô tả thứ tự kênh ảo (TX slot x 4 + RX)**: nằm ở tài liệu `docs/dev_notes/PREPROCESSING_23_STEPS.md` (bảng ký hiệu), không trích bài báo ở bước này. Việc BPM/TDM tạo ra các kênh ảo thuộc các bước đầu của pipeline (nguồn `ti_bpm`, `2020_cdm_virtual_fmcw_mimo_hamidi`); không đọc lại cho bước này.
- Carter-Knapp-Nuttall 1973 và Choi 2021: toàn văn không truy cập được trong môi trường này; không dùng.
- ars2026_envelope: đã đọc, bài dùng một kênh / một bin; không có gì về nhóm anten.

## 6. Khác biệt giữa bài báo và repo
- Không có bài tương ứng để so sánh. Repo giữ hình học nhóm cố định (3 TX của mỗi RX), không bù pha theo hướng như Capon (Yu 2026).
- Các nhóm là 4 bản "RX" của cùng một mạch xử lý; hai chiều (TX, RX) của mảng ảo bị trộn: nhóm g gồm 3 phần tử ảo ở các vị trí TX khác nhau. Vì vậy nhóm theo RX không đồng nghĩa với "cùng góc nhìn" (suy luận; tôi không có hình học anten của IWR6843AOP trong tay, mức tham chiếu chỉ là datasheet `ti_iwr6843_ds` mà tôi không đọc cho bước này).

## 7. Chưa xác minh / lưu ý
- Lý do chọn nhóm theo RX thay vì theo TX hay theo kênh: không có trong code / tài liệu đã đọc.
- Hai lý do ở mục 2 (triệt tiêu pha; thông tin theo nhóm) là suy luận, chưa có thực nghiệm trong tay.
- Chưa có số đo về lợi ích của `xr_rx` so với `xr` trong dự đoán; `dbp-multistream-cnn` chỉ là một trong các mạng, không thể so sánh với chúng trong tài liệu này.
- Số liệu thật lấy từ một recording (`20261105_Bao_lan1`, reading 0).
