# Bước 20 — channel_beat_tokens (khối 33 kênh neo theo bin ngực)
> Mức chắc chắn tổng thể: C (thiết kế của repo; chỉ có tương ứng ý tưởng ở mức B- với việc "lấy một vùng bin liên tục quanh bin tốt nhất" trong PolyPulse và với việc "dùng nhiều range bin thay vì một" trong Pi-ViMo. Kích thước 11 bin, độ lệch -1 bin, thứ tự kênh TX-major là lựa chọn riêng của repo, không có bài nào trong bộ nguồn mở nói tới.)

## 1. Tóm tắt (vào → ra)
- **Vào**: `tokens` = đầu ra của bước 11 (`tok10`, `tok20`), mỗi reading `go` có `W (nW, K, 48, 2, 64) float16` (48 kênh = 3 TX x 16 bin của vùng tìm kiếm S = bin 4..19; 2 band = chuyển vị và đường bao SCG; 64 mẫu mỗi nhịp), cùng `m, tk, rr (nW, K)`, `T (nW,)`, `ci (nW,)` (chỉ số bin ngực trong S).
- **Ra**: `block10[go]`, `block20[go]` = `{W (nW, K, 33, 2, 64) float32, m (nW, K) bool, tk (nW, K) float32, rr (nW, K) float32, T (nW,) float64, block_start (nW,) int}`.
  K = 24 (cửa sổ 10 s) hoặc 48 (cửa sổ 20 s).
- **Shape thật** (chạy `fe.beat_block_input` trên `tok10/0` của `data/features/20261105_Bao_lan1.npz`, layout huấn luyện, reading 0 bước 2 s): `W (146, 24, 33, 2, 64) float32`, `block_start (146,)`. Với đo 20 s trong triển khai: `(2, 24, 33, 2, 64)` (10 s) và `(1, 48, 33, 2, 64)` (20 s), theo `docs/dev_notes/PREPROCESSING_23_STEPS.md`.
- **Lưu ở đâu**: KHÔNG lưu trong `data/features/<recording>.npz`. File đó chỉ giữ token 48 kênh (`tok10/<go>/W`, `tok20/<go>/W`, ...; tôi đã liệt kê khoá của file Bao_lan1: không có khoá `block*`). Khối 33 kênh được cắt lại mỗi lần cần, bởi `dataset.py` (`_block_from_tokens`, L296, dùng cho huấn luyện) hoặc bởi `beat_input_with_candidates` (bước 23, dùng khi suy luận).

## 2. Bài toán cần giải
Sau bước 11, mỗi nhịp tim được cắt thành một "token" 64 mẫu cho từng kênh, và có 48 kênh: 3 anten phát (TX) x 16 range bin (bin 4..19 của lưới 256 điểm, mỗi bin rộng 4,683 cm, tức khoảng 18,7 cm .. 89 cm tính từ bin 4 đến bin 19). Người đo ngồi ở các khoảng cách khác nhau, nên ngực nằm ở các bin khác nhau. Trên 33 file đặc trưng (4278 cửa sổ 10 s, reading 0) tôi đo được bin ngực `cf` (bin tuyệt đối, phân số) có trung vị 12,69 (khoảng 59 cm), nhỏ nhất 6,06, lớn nhất 16,81.

Mạng beat (`BeatAxialTransformer`, `core/models/beat_blocks.py`) có một "stem" tích chập đọc **các kênh như kênh đầu vào** của Conv1d (docstring: "a per-band conv stem reads the 33 channels as input channels"). Tức là trọng số của mạng gắn với **vị trí kênh** trong khối: kênh số 0 luôn được đối xử như một bin cụ thể, kênh số 1 là bin kế tiếp... Muốn mạng học được "bin thứ i trong khối" có cùng ý nghĩa vật lý ở mọi người đo, ta phải **neo khối theo bin ngực** thay vì cắt cố định theo khoảng cách tuyệt đối (suy luận từ cấu trúc mạng).

Ví dụ số, người A có ngực ở bin S-index 2 (bin tuyệt đối 6), người B ở S-index 8 (bin tuyệt đối 12). Nếu cắt cố định S-index 0..10, tín hiệu ngực của B nằm ở cuối khối còn của A ở đầu khối, mạng phải học hai kiểu. Nếu neo, cả hai đều có ngực ở cùng vị trí tương đối trong khối. Đây là lý do của "block start = clip(chest - 1, 0, 16 - 11)".

Ngoài ra, giữ 11 bin (khoảng 51,5 cm theo chiều khoảng cách, 11 x 4,683 cm) thay vì cả 16 bin làm đầu vào nhỏ hơn: 33 kênh thay vì 48, và bỏ phần xa/gần không chứa người (suy luận).

Nếu bỏ bước này (đưa thẳng 48 kênh vào), mạng sẽ phải tự học vị trí ngực, và với 15 người huấn luyện thì rất dễ học theo khoảng cách ngồi của từng người thay vì theo dạng sóng (suy luận, không có thí nghiệm trong repo kiểm chứng).

## 3. Repo làm gì
Hằng số (cùng một file với hàm cắt khối):

```python
# core/feature_extraction.py L136-140
N_SEARCH_BINS = SEARCH_LAST_BIN - SEARCH_FIRST_BIN + 1           # 16 (legacy NS_BIN)
SEARCH_OFFSET_IN_WINDOW = SEARCH_FIRST_BIN - FIRST_BIN           # 1: S starts one bin after the first window bin (legacy `off`)
BLOCK_BINS = 11                          # bins per token block (legacy NBLK)
N_BEAT_SAMPLES = 64                      # samples per beat token
BEAT_SLOTS = {10: 24, 20: 48, 30: 72}    # token slots K per window length in seconds (legacy final_v8._KD)
```

`N_SEARCH_BINS = 16` (bin 4..19), `BLOCK_BINS = 11`, mỗi nhịp 64 mẫu, số khe nhịp K theo độ dài cửa sổ: 24 / 48 / 72.

Hàm cắt khối:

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

Từng dòng:
1. `ci`: chỉ số bin ngực trong S của từng cửa sổ (mặc định `tokens["ci"]` do bước 11 tính bằng `beat_chest`; có thể ghi đè, bước 23 dùng chỗ ghi đè này).
2. `start = clip(ci - 1, 0, 16 - 11)`: khối bắt đầu **một bin trước ngực**, kẹp trong 0..5 để 11 bin không vượt khỏi S (nên `start` chỉ có thể là 0, 1, 2, 3, 4, 5).
3. `j = start + arange(11)`: 11 bin liên tiếp.
4. `channels`: với mỗi TX `t` (0, 1, 2), chỉ số kênh trong mảng 48 kênh là `t * 16 + j`. Ghép lại theo thứ tự TX 0, 1, 2 nên kênh là **TX-major**: 11 bin của TX1, rồi 11 bin của TX3, rồi 11 bin của TX2. Thứ tự này là thứ tự chirp (TX1, TX3, TX2) ghi trong `core/preprocessing.py` (L3-4) và `recipes.py` (L117).
5. `np.take_along_axis(..., axis=2)` lấy 33 kênh trên trục kênh của `W`, rồi `astype(np.float32)`: từ float16 lên float32.
6. `m, tk, rr, T` đi qua nguyên vẹn, không đổi.

Công thức (ASCII), với ci là chỉ số bin ngực trong S:

    start    = clip(ci - 1, 0, 5)
    j_i      = start + i,                      i = 0..10
    channel  = 16 * tx + j_i,                  tx = 0,1,2  (TX1, TX3, TX2)
    W33[n, k, 11*tx + i] = W48[n, k, 16*tx + start + i]

Ví dụ với ci = 5 (cửa sổ đầu của Bao_lan1): start = 4, các bin S 4..14 tức bin tuyệt đối 8..18; kênh của khối lấy từ các chỉ số 4..14, 20..30 và 36..46 của mảng 48 kênh. Ngực nằm ở vị trí thứ hai (chỉ số 1) của mỗi TX.

Lớp bọc ở mức "bước 20":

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

```python
# core/preprocessing_steps.py L514-514
    return {f"block{key[3:]}": _anchored_blocks(value) for key, value in tokens.items()}
```

`_anchored_blocks` gọi `beat_block_input` cho từng reading `go` và thêm `block_start`. Hàm bước 20 lặp qua `tok10`, `tok20` và đổi tên khoá `tok10` thành `block10` (`key[3:]` bỏ ba chữ cái `tok`).

**Kết quả đo trên dữ liệu thật** (33 file đặc trưng, reading 0, 4278 cửa sổ): `block_start` bằng 1 (4 cửa sổ), 4 (598), 5 (3676). Tức là 85,9% cửa sổ bị kẹp ở `start = 5`, khối là S-index 5..15 (bin tuyệt đối 9..19) cố định. Neo theo ngực thực sự "chạy" chỉ khi ngực nằm gần phía gần của S (ci <= 5). Với người ngồi xa hơn, khối trở thành cắt cố định ở đầu xa, và ngực nằm ở vị trí ci - 5 trong khối. Đây là hệ quả của hằng số `16 - 11 = 5`, không phải lỗi (và hằng `BEAT_BLOCK_BINS = range(9, 20)` trong `core/recipes.py` L117-119 khớp với trường hợp phổ biến này), nhưng nên biết khi diễn giải "neo".

Vị trí của khối trong đường dữ liệu: bước 20 chỉ tạo khối ở **bin ngực của chính reading đó** (`ci` của reading). Khi huấn luyện, `dataset.py` dùng đúng khối này (L296, L305: "The block (11 bins x 3 TX) is anchored at the chest bin of every window"). Khi suy luận, khối này chỉ là "slot 0" trong bước 23, và kết quả cuối KHÔNG dùng slot 0 (xem bước 23).

## 4. Thuật toán gốc và tác dụng
Không có thuật toán có tên. Về bản chất đây là **cắt vùng quan tâm (ROI) neo theo mục tiêu**: tìm bin có tín hiệu thở mạnh nhất (`beat_chest`, bước 11: argmax của công suất băng thở 0,1-0,6 Hz, lấy trung bình công suất tuyến tính của 3 TX, trên 16 bin của S), rồi lấy một cửa sổ bin cố định xung quanh.
- Tham số: 11 bin, độ lệch -1 bin, kẹp [0, 5], 3 TX x 11 = 33 kênh, 2 band, 64 mẫu.
- Cho ta cái gì mà cách đơn giản hơn không cho: đầu vào kích thước cố định (33 kênh) bất kể khoảng cách; vị trí kênh trong khối tương ứng với vị trí so với ngực, nên trọng số tích chập của mạng có nghĩa nhất quán giữa người (suy luận); khoảng cách của khối còn được báo cho mạng qua embedding khoảng cách `Fourier(distance of the block's mean bin)`, nhưng embedding này là một hằng số của mạng (docstring `BeatAxialTransformer`), không thay đổi theo `block_start` (suy luận từ docstring, tôi chưa đọc kỹ cài đặt).
- Độ lệch -1 bin: repo không giải thích. Có thể vì bin cực đại của công suất thở có thể nằm ở mặt trước của ngực, còn mô tim ở sâu hơn, tức là xa radar hơn (suy luận, không có chứng cứ trong repo).

## 5. Nguồn: đọc chỗ nào, bài nói gì
**(a) PolyPulse — 2025_polypulse_multisite_ptt_zhu.** Đọc: phần mô tả DNN (trang 8, "Instead of relying only on the highest-ranked bins ...") và phần Methods về đầu vào của DNN (trang 27).

> "Instead of relying only on the highest-ranked bins, we input a contiguous spatial region of bins centered around the four physiological sites to the DNN model." [src:2025_polypulse_multisite_ptt_zhu p.8]

Giải thích: PolyPulse xếp hạng các bin theo cường độ tín hiệu tim, nhưng không chỉ đưa bin tốt nhất vào mạng mà đưa cả một vùng bin liên tục quanh nó. Đây cùng ý tưởng với bước 20: chọn bin tốt nhất rồi lấy vùng bin lân cận làm đầu vào.

> "This design is motivated by the observation that the neighboring range and angle bins also contain valuable information as the pulse propagates across adjacent tissue regions." [src:2025_polypulse_multisite_ptt_zhu p.8]

Giải thích: lý do của bài: bin lân cận vẫn chứa thông tin hữu ích. Bài nói đến cả bin khoảng cách và bin góc và đây là mạng khác (U-Net + LSTM), nên chỉ tương ứng về nguyên tắc chứ không phải về kỹ thuật.

**(b) Pi-ViMo — 2023_pi_vimo_zhang.** Đọc: Introduction (trang 2, đoạn về "range bin selection" và Hình 1).

> "a range bin selected by these criteria may not correspond a fixed chest position over time." [src:2023_pi_vimo_zhang p.2]

Giải thích: bài chỉ ra bin chọn theo một tiêu chí không ứng với một vị trí cố định trên ngực. Điều này nối với việc repo neo khối theo `ci` của từng cửa sổ chứ không theo khoảng cách cố định (ci tính lại cho từng cửa sổ 10 s).

> "utilizing a single range bin to estimate chest wall displacement represents both a source of error and a missed opportunity" [src:2023_pi_vimo_zhang p.2]

Giải thích: bài lập luận dùng một bin duy nhất là sai số và bỏ lỡ cơ hội, nên cần nhiều range bin. Bước 20 cho mạng 11 bin x 3 TX thay vì một bin.

> "The number of MSP bins selected is not deterministic and is adaptive over different slow-time windows, individuals, sensing distances and angles." [src:2023_pi_vimo_zhang p.6]

Giải thích: Pi-ViMo chọn số bin thích nghi. Repo thì cố định 11 bin; đây là khác biệt (mục 6).

**(c) Yu et al. 2026 — 2026_yu_scg_cardiac_beamforming_fmcw.** Đọc: mục 3 "Methods" (trang 4), quy trình trích rSCG.

> "the index corresponding to the maximum energy is identified, and the complex value at that index is extracted to form a slow-time complex sequence at the range gate corresponding to the human target." [src:2026_yu_scg_cardiac_beamforming_fmcw p.4]

Giải thích: bài chọn bin theo năng lượng lớn nhất. Tiêu chí của repo là công suất băng thở lớn nhất (không phải năng lượng toàn băng), nhưng cùng dạng "argmax theo bin".

Nguồn không có toàn văn (không trích): không có nguồn nào của bộ không-toàn-văn liên quan trực tiếp đến bước này.

## 6. Khác biệt giữa bài báo và repo
- PolyPulse: vùng bin 2 chiều (21 bin góc; 5 bin khoảng cách x 21 bin góc cho đầu), chọn bin bằng thuật toán xếp hạng thích nghi theo tín hiệu tim. Repo: chỉ chiều khoảng cách, 11 bin x 3 TX, chọn bằng công suất thở.
- Pi-ViMo: số bin thích nghi, kết hợp pha (coherent combining) giữa các bin. Repo: số bin cố định, không kết hợp thủ công mà để mạng tự trộn (stem tích chập trên kênh).
- Không bài nào nói về độ lệch -1 bin, kẹp [0, 5] hay thứ tự TX1, TX3, TX2.

## 7. Chưa xác minh / lưu ý
- "Lý do" của độ lệch -1 bin và 11 bin là suy luận; code không giải thích.
- Việc neo chỉ hoạt động thật ở khoảng 14% cửa sổ (số liệu đo ở mục 3); phần còn lại bị kẹp ở đầu xa. Tôi không đánh giá tác động của việc này đến sai số huyết áp.
- Embedding khoảng cách trong mạng tôi chỉ đọc docstring, chưa đọc từng dòng.
- Bước 20 chỉ tạo khối ở bin ngực của chính reading; việc dịch bin theo offset của reading (0, +-1/2, +-1/4, ...) nằm ở bước 23.
