# Bước 22 — fine_beat_tokens_cb (khối 33 kênh của token các reading mịn)
> Mức chắc chắn tổng thể: C (đây là bước 20 áp lại cho các reading mịn; toàn bộ lập luận nguồn của bước 20 áp dụng, không có bài nào nói riêng về "reading mịn" theo nghĩa của repo.)

## 1. Tóm tắt (vào → ra)
- **Vào**: `tokens_fine` = đầu ra của bước 18: `{"tok10": {go: stacked tokens}, "tok20": {go: ...}}` với `go` thuộc các reading mịn `FINE_READINGS = (3, -3, 4, -4, 5, -5)` (`core/preprocessing_steps.py` L70-73): +-3 đọc từ lưới 1024 điểm (lệch +-1/4 bin), +-4 và +-5 đọc từ lưới 2048 điểm (lệch +-1/8 và +-3/8 bin). Mỗi reading có `W (nW, K, 48, 2, 64) float16` cùng `m, tk, rr, T, ci`.
- **Ra**: `block10[go]`, `block20[go]` cùng cấu trúc với bước 20: `W (nW, K, 33, 2, 64) float32`, `m, tk, rr (nW, K)`, `T (nW,) float64`, `block_start (nW,) int`.
  Theo tài liệu 23 bước, đo 20 s: `block10 W (2, 24, 33, 2, 64)` cho 6 reading mịn, `block20 W (1, 48, 33, 2, 64)` (chỉ +3, -3). Đo 10 s: một cửa sổ.
- **Shape thật** (tôi chạy `fe.beat_block_input` trên `tok10/3`, `tok10/-3`, `tok10/4`, `tok10/5` của `20261105_Bao_lan1.npz`, bố cục huấn luyện, bước 10 s): mỗi reading `W (30, 24, 33, 2, 64) float32`. Token đầu vào: `tok10/3/W (30, 24, 48, 2, 64) float16`; `tok20/0/W` của reading 0 là `(141, 48, 48, 2, 64)`.
- **Lưu ở đâu**: không lưu thành khoá riêng. `data/features/<recording>.npz` chứa `tok10/<go>/...` và `tok20/<go>/...` cho cả 9 reading (tôi đã liệt kê khoá: có `tok10/3`, `tok10/-3`, `tok10/4`, `tok10/-4`, `tok10/5`, `tok10/-5`, và `tok20/...` tương tự); khối 33 kênh được cắt lại khi cần.

## 2. Bài toán cần giải
Radar chỉ lấy mẫu khoảng cách theo lưới bin 4,683 cm. Bước 01/03/04 tạo các "reading": cùng một dữ liệu nhưng đọc phổ range FFT tại các vị trí lệch phân số của bin (+-1/2, +-1/4, +-1/8, +-3/8 bin). Mỗi reading là một phiên bản mẫu hoá khác của cùng tín hiệu; chúng được dùng như các "góc nhìn" khác nhau (bước 23 gộp kết quả). Muốn mạng beat chạy trên các reading mịn, phải đưa token của chúng về cùng dạng đầu vào 33 kênh như reading 0. Đó là việc của bước 22: lặp lại đúng bước 20, nhưng trên token của bước 18 thay vì bước 11.

Nếu bỏ bước này: các reading mịn có token 48 kênh, mạng chỉ nhận 33 kênh (`BEAT_BLOCK_BINS` có 33 phần tử, `core/recipes.py` L117-119), nên không thể chạy được.

Một điều đáng biết: mỗi reading có `ci` riêng (argmax công suất thở trên token của chính nó), nên khối "tại ngực riêng" của reading mịn có thể lệch một bin so với khối mà reading 0 dự đoán. Tôi đo trên 33 file (882 cửa sổ 10 s mỗi reading mịn; `chest_candidates` của reading 0, ứng viên đầu tiên, dịch theo offset của reading rồi so với `ci` riêng): `ci` riêng trùng với vị trí neo từ reading 0 ở 86,3% cửa sổ (reading +3), 83,6% (-3), 88,9% (+4), 90,2% (-4), 81,1% (+5), 78,5% (-5). Do `block_start` bị kẹp [0, 5], `block_start` trùng nhau ở 94,9% .. 98,1% cửa sổ của các reading mịn. Vì không khớp 100% nên bước 23 neo lại khối theo ứng viên của reading 0 (xem bước 23).

## 3. Repo làm gì
Hàm của bước (một dòng):

```python
# core/preprocessing_steps.py L537-537
    return {f"block{key[3:]}": _anchored_blocks(value) for key, value in tokens_fine.items()}
```

và lớp bọc dùng chung với bước 20:

```python
# core/preprocessing_steps.py L186-193
def _anchored_blocks(tokens):
    """{go: stacked tokens} -> {go: block dict (W, m, tk, rr, T, block_start)} with `fe.beat_block_input` (block at the reading's own chest)."""
    out = {}
    for go, entry in tokens.items():
        block, start = fe.beat_block_input(entry)
        block["block_start"] = start
        out[go] = block
    return out
```

`key[3:]` bỏ ba chữ cái `tok`: `tok10` thành `block10`, `tok20` thành `block20`. `_anchored_blocks` gọi `fe.beat_block_input(entry)` cho từng reading `go` của `tokens_fine`, không truyền `chest_index`, nên dùng `tokens["ci"]` của chính reading đó. Hàm `beat_block_input` (bản sao đầy đủ có ở bước 20):

```python
# core/feature_extraction.py L849-855
    ci = np.asarray(tokens["ci"] if chest_index is None else chest_index).astype(int)
    start = np.clip(ci - 1, 0, N_SEARCH_BINS - BLOCK_BINS)
    j = start[:, None] + np.arange(BLOCK_BINS)[None]                                     # (N, 11)
    channels = np.concatenate([t * N_SEARCH_BINS + j for t in range(N_TX)], 1)           # (N, 33)
    waves = np.take_along_axis(np.asarray(tokens["W"]), channels[:, None, :, None, None], axis=2).astype(np.float32)
    inputs = dict(W=waves, m=np.asarray(tokens["m"]), tk=np.asarray(tokens["tk"]), rr=np.asarray(tokens["rr"]), T=np.asarray(tokens["T"]))
    return inputs, start
```

Công thức giống bước 20: `start = clip(ci - 1, 0, 5)`, kênh `16 * tx + start + i`, TX-major (TX1, TX3, TX2). Chỉ khác ở đầu vào (reading mịn, nên `ci` và `T`, `tk` khác).

Số đo thật `block_start` của các reading mịn (Bao_lan1, 30 cửa sổ 10 s): +3: start = 2 (1 cửa sổ), 4 (29 cửa sổ); -3: start = 3 (1), 4 (19), 5 (10); +4: start = 4 (30); +5: start = 2 (1), 3 (2), 4 (27). Vậy hai reading của cùng một người, cùng một cửa sổ có thể có khối neo khác nhau một bin.

## 4. Thuật toán gốc và tác dụng
Cùng bước 20: cắt vùng quan tâm (ROI) neo theo bin ngực. Điều bước 22 thêm: ghi nhận rằng "mỗi reading có `ci` riêng". Cho các reading mịn, tác dụng của bước là:
- đưa đầu vào về một kích thước thống nhất (33 kênh) để dùng chung mạng đã huấn luyện trên reading 0;
- tạo "slot 0" của bước 23 (khối ở ngực riêng), nhưng slot 0 không được dùng trong đọc ra cuối (`sbp_candidate_readout` và `dbp_candidate_readout` đều lấy `slots[:, 1:]`, `core/models/beat_blocks.py` L403, L410).

Tham số: 11 bin, 3 TX, offset -1, kẹp [0, 5] (như bước 20); offset của reading: `READING_OFFSET_BINS = {3: 0.25, -3: -0.25, 4: 0.125, -4: -0.125, 5: 0.375, -5: -0.375}` (`core/recipes.py` L55).

## 5. Nguồn: đọc chỗ nào, bài nói gì
Không có nguồn riêng cho "reading mịn". Tính hợp lý của việc đọc phổ tại nhiều vị trí phân số của bin liên quan đến zero-padding FFT (xem bước 03/04), không phải bước này. Phần nối với bài báo của bước 20 áp dụng nguyên: xem `step_20_channel_beat_tokens.md`, mục 5 (PolyPulse: vùng bin liên tục quanh bin tốt nhất; Pi-ViMo: nhiều range bin).

Một đoạn nói về việc gộp thông tin của nhiều bin lân cận thay vì một bin:

> "combining noisy signals from multiple range bins can lead to more robust estimations." [src:2023_pi_vimo_zhang p.2]

Giải thích: Pi-ViMo lập luận gộp nhiều bin cho ước lượng bền hơn. Ở repo, các reading mịn là các "bin" nằm giữa các bin nguyên (cách nhau 1/8 bin), và bước 23 trung bình/lấy trung vị trên chúng, nên đúng tinh thần "gộp nhiều quan sát lân cận". Tuy nhiên Pi-ViMo gộp các bin nguyên bằng kết hợp pha, còn repo gộp ở mức dự đoán của mạng (suy luận về điểm khác).

Nguồn không có toàn văn: không liên quan trực tiếp.

## 6. Khác biệt giữa bài báo và repo
- Pi-ViMo / PolyPulse không có khái niệm reading phân số bin; đây là thiết kế của repo.
- Việc dùng chung `beat_block_input` (và `ci` riêng của reading) là lựa chọn của repo; bài báo không nói gì về chuyện neo từng bản đọc.

## 7. Chưa xác minh / lưu ý
- Reading mịn chỉ được dùng ở chế độ suy luận / kiểm tra: mạng beat được huấn luyện chỉ trên reading 0 (`build_beat_windows(..., readings=(0,))` mặc định, `core/training.py` L644). Các reading khác vào mạng qua `chest_candidate_predictions` (bước 23).
- Trong đường dự đoán, khối "ngực riêng" của reading mịn (kết quả của bước 22) được tính (slot 0) nhưng không dùng trong kết quả cuối; đây là điều tôi đọc từ code của `sbp_candidate_readout` / `dbp_candidate_readout`.
- Tôi chưa đánh giá tác động của việc `ci` khác nhau giữa các reading đến sai số huyết áp.
