# Bước 21 — loop_beat_tokens (token nhịp từ MỘT chirp loop, augmentation lúc train `laug`)
> Mức chắc chắn tổng thể: C (thiết kế của repo. Không có bài nào trong bộ nguồn mô tả việc cắt lại token nhịp từ từng chirp loop riêng lẻ. Ý chung "thêm nhiễu thực tế vào đầu vào lúc huấn luyện để mô hình ổn định hơn" có trong Mean Teacher và Shanmugam, nhưng ở đó là nhiễu / phép biến đổi khác.)

## 1. Tóm tắt (vào → ra)
- **Vào**: `grid_loops (n, 4, 12, 42) complex64` (bước 02: lưới range FFT 512 điểm, GIỮ 4 loop, không lấy trung bình), `invalid (n,) bool`, và token của reading 0 của bước 11 (`tok10/0`: dùng các khoá `start, tk, m, T, ci`).
- **Ra**: `loop10_W (nW, 24, 4, 33, 2, 64) float16`. Khe nhịp K = 24 (cửa sổ 10 s), 4 loop, 33 kênh (3 TX x 11 bin), 2 band, 64 mẫu.
- **Shape thật**: `data/features/loops_20261105_Bao_lan1.npz` có đúng một khoá `loop10/W`, shape `(146, 24, 4, 33, 2, 64)`, dtype float16 (tôi đã mở file và in shape). 146 là số cửa sổ 10 s bước 2 s của reading 0 trong chế độ huấn luyện. Với đo 20 s trong tài liệu 23 bước: `(2, 24, 4, 33, 2, 64)`.
- **Lưu ở đâu**: file riêng `data/features/loops_<recording>.npz` (key `loop10/W`; hàm bước đặt tên `loop10_W`), KHÔNG nằm trong `data/features/<recording>.npz`. Hiện có 33 file `loops_*.npz` ứng với 33 file đặc trưng.
- **Chỉ dùng lúc huấn luyện** mạng `sbp-beat-transformer-10s` (`RBSt_Laug_sbp`). Bước dự đoán/triển khai (`predict.py`, `extract_features`) không dùng nó: tôi đã grep `loop_features` / `loop_waveforms`, chỉ `process.py`, `train_runs.py`, `dataset.py`, `training.py` và `tests/` nhắc tới.

## 2. Bài toán cần giải
Mỗi khung (frame) của radar gồm 12 chirp theo thứ tự (loop 0: TX1 TX3 TX2, loop 1: TX1 TX3 TX2, ...), tức **4 loop x 3 TX** (`core/preprocessing.py` L3-4). Ở đường chính (bước 01) cả 4 loop được lấy trung bình trên phổ range FFT phức (`...[..., :keep].mean(1)`, trục 1 là loop; `preprocessing.py` L158). Trung bình phức của 4 phép đo độc lập làm giảm nhiễu nhiệt (suy luận: biên độ nhiễu giảm khoảng căn 2 lần, công suất nhiễu khoảng 4 lần nếu nhiễu của các loop độc lập), nên mọi token trong bước 11 và 20 là token "đã làm sạch".

Vấn đề của huấn luyện: chỉ có 15 người (`ALL_PEOPLE` trong `core/recipes.py`), 33 bản ghi radar 5 phút. Mạng beat Transformer có nhiều tham số so với số người, nên dễ học thuộc chi tiết nhiễu (suy luận). Một cách làm tăng tính tổng quát: thỉnh thoảng cho mạng thấy **cùng những nhịp ấy nhưng bị nhiễu hơn một cách có thật vật lý**, đó là tín hiệu tính từ MỘT loop thay vì trung bình 4 loop. Nhãn (huyết áp) không đổi, nhịp tim không đổi, chỉ nhiễu đo đổi.

Đo trên dữ liệu thật (Bao_lan1, 146 cửa sổ x 4 loop, chỉ các khe nhịp thật `m = True`): hệ số tương quan Pearson giữa token một loop và token trung bình (khối 33 kênh của bước 20) có trung bình 0,964 ở band chuyển vị (nhỏ nhất 0,900) và 0,937 ở band đường bao SCG (nhỏ nhất 0,872). Nghĩa là token một loop rất giống token trung bình nhưng không giống hệt, đủ để làm nhiễu "có thật" mà không phá dạng sóng. (Lưu ý: token trung bình có chứa loop đó, nên tương quan bị thổi phồng so với hai loop độc lập; khi tôi tính loop 0 so với loop 1 trong một cửa sổ band chuyển vị, tương quan là 0,914.)

Nếu bỏ bước này: huấn luyện vẫn chạy (code in cảnh báo "training WITHOUT the loop augmentation", `training.py` L203-205), nhưng mạng SBP 10 s mất augmentation này. Tôi không có số đo về mức ảnh hưởng đến độ chính xác (không có trong repo).

## 3. Repo làm gì
Ba phần: (a) tạo lưới range FFT giữ 4 loop, (b) cắt token một loop cho từng cửa sổ, (c) dùng khi huấn luyện.

**(a) Lưới 4 loop** — `compute_loop_range_grids` (cùng cách giải mã I/Q như đường chính, nhưng không lấy trung bình loop):

```python
# core/loop_features.py L47-53
    def run(bounds):
        a, b = bounds
        x = np.asarray(adc[a:b], dtype=np.float32).reshape(b - a, -1)
        c = (x[:, 0::2] + 1j * x[:, 1::2]).reshape(b - a, C.N_LOOPS, C.N_TX, C.N_RX, C.N_SAMPLES)       # (n, loop, tx, rx, sample)
        c = c - c.mean(-1, keepdims=True)
        spectrum = np.fft.fft(c, n=512, axis=-1)[..., :42] / C.FFT_SCALE                                 # (n, loop, tx, rx, 42)
        out[a:b] = spectrum.reshape(b - a, C.N_LOOPS, C.N_CHANNELS, 42)
```

Mỗi chirp trừ DC theo trục mẫu, FFT 512 điểm, lấy 42 bin đầu, chia `FFT_SCALE` (128); reshape giữ trục loop: `(n, 4 loop, 12 kênh, 42 bin)`.

`loop_readings` rồi gọi `pre.read_reading` cho từng loop (bù bộ lọc thông cao HPF, lấy bin tuyệt đối 3..20, các khung hỏng chưa được điền):

```python
# core/loop_features.py L63-65
def loop_readings(grid_loops: np.ndarray, reading_id: int = 0) -> list:
    """One reading (n, 12, 18) per loop from the loop grid (n, 4, 12, 42): HPF compensated, absolute bins 3..20 (invalid frames NOT filled)."""
    return [pre.read_reading((np.ascontiguousarray(grid_loops[:, loop]), None, None), reading_id) for loop in range(grid_loops.shape[1])]
```

**(b) Token một loop của MỘT cửa sổ**:

```python
# core/loop_features.py L73-79
    block = SEARCH_OFFSET + block_start + np.arange(BLOCK_BINS)                        # indices into the 18 window bins
    per_loop = []
    for window in loop_windows:
        ph, env = fe.displacement_and_envelope(window, invalid)                        # (3, 18, 1000) each
        waves, _, _, _, _ = fe.beat_waves(ph[:, block], env[:, block], beat_times, period, n_slots)   # (K, 33, 2, 64)
        per_loop.append(waves)
    return np.stack(per_loop, 1).astype(np.float16)                                    # (K, 4, 33, 2, 64)
```

- `block = SEARCH_OFFSET + block_start + arange(11)`: 11 bin liên tiếp, tính theo 18 bin của cửa sổ (S bắt đầu sau bin đầu 1 vị trí, nên cộng `SEARCH_OFFSET = 1`).
- Với mỗi loop: `displacement_and_envelope(window, invalid)` (bước 10: điền khung hỏng, tâm vòng tròn Taubin, mở pha, trung bình 4 RX của mỗi TX, lọc và giải điều chế đường bao) rồi `beat_waves(ph[:, block], env[:, block], beat_times, period, n_slots)` (bước 11: cắt 64 mẫu quanh mỗi nhịp, hai band, chia cho độ lệch chuẩn của kênh).
- Kết quả xếp theo trục loop: `(K, 4, 33, 2, 64)`, ép float16.

Điểm mấu chốt: **thời điểm nhịp, chu kỳ T, mặt nạ nhịp và bin ngực KHÔNG tính lại**, lấy từ token trung bình cùng cửa sổ:

```python
# core/loop_features.py L88-93
    def one(i):
        a = int(round(tokens["start"][i] * fe.FRAME_RATE_HZ))
        real = tokens["m"][i]
        beat_times = tokens["tk"][i][real] * window_s                                  # float32 seconds, as stored
        start = int(np.clip(int(tokens["ci"][i]) - 1, 0, fe.N_SEARCH_BINS - BLOCK_BINS))
        return loop_tokens_of_window([r[a:a + frames] for r in readings], invalid[a:a + frames], beat_times, float(tokens["T"][i]), start, n_slots)
```

- `a`: khung bắt đầu của cửa sổ (từ `start` giây x 200 khung/giây).
- `beat_times = tk[real] * window_s`: giây của các nhịp thật (`tk` lưu thời gian nhịp / độ dài cửa sổ, nên nhân lại).
- `start = clip(ci - 1, 0, 5)`: đúng công thức khối của bước 20 (bin ngực của token trung bình).
- Cho nên vị trí trong tensor `(K, 4, 33, 2, 64)` của khe nhịp k tương ứng đúng với khe k của `block10` ở bước 20: cùng nhịp, cùng 33 kênh, chỉ khác nguồn tín hiệu (một loop thay vì trung bình).

Công thức (ASCII):

    token_trung_binh[k] = cut( f(mean_loop z) )      (bước 11 + 20)
    token_loop_l[k]     = cut( f(z_l) ),   l = 0..3  (bước 21)
    f  = displacement_and_envelope; z_l = chuỗi phức (n, 12, 18) của loop l
    cùng k, cùng t_k, cùng T, cùng 11 bin (start = clip(ci-1, 0, 5))

**(c) Dùng lúc huấn luyện** — mỗi mẫu chọn ngẫu nhiên:

```python
# core/models/beat_blocks.py L473-481
def loop_augmentation(w: torch.Tensor, w_single_loop: torch.Tensor, probability: float) -> torch.Tensor:
    """Loop augmentation (laug) of the 10-s SBP network: with probability p per (window, member) all beats of a draw are replaced by the
    same beats built from ONE randomly chosen single loop instead of the loop average.
    w (B, G, K, C, NB, S) standard tokens; w_single_loop (B, G, K, NA, C, NB, S) the NA = 4 single-loop versions of the same beats."""
    B, G, K = w.shape[:3]
    use_alt = torch.rand(B, G, device=w.device) < probability
    which = torch.randint(0, w_single_loop.shape[3], (B, G), device=w.device)[..., None].expand(-1, -1, K)       # (B, G, K)
    alt = torch.gather(w_single_loop, 3, which[..., None, None, None, None].expand(-1, -1, -1, 1, *w.shape[3:]))[:, :, :, 0]
    return torch.where(use_alt[:, :, None, None, None, None], alt, w)
```

Với xác suất `p` (cho mỗi cặp (cửa sổ, member)), thay TẤT CẢ nhịp của mẫu đó bằng phiên bản nhịp của MỘT loop được chọn ngẫu nhiên trong 4 (cùng loop cho mọi nhịp của mẫu). `p = 0,5` chỉ ở công thức `sbp-beat-transformer-10s` (`core/recipes.py` L233-234: `loop_augmentation=0.5`; các công thức khác để 0).

Cách vào `training.py`:

```python
# core/training.py L219-222
        w = gather(batch["waveforms"], 3).float()                                             # (B, G, slots, 33, 2, 64)
        if use_loops:                                                                         # single-loop version of the draw (laug)
            loops = gather(batch["loop_waveforms"], 4).float()                               # (B, G, slots, 4, 33, 2, 64)
            w = bb.loop_augmentation(w, loops, recipe.loop_augmentation)
```

Token loop được chuẩn hoá bằng cùng mean/std với token thường rồi kẹp [-6, 6] (`dataset.py` L389-396). Dữ liệu loop chỉ nạp cho reading 0, cửa sổ 10 s, bước 2 s (assert ở `build_beat_windows`, `dataset.py` L308).

Ghi chú: hàm bước `step_21_loop_beat_tokens` (`core/preprocessing_steps.py` L517-528) chỉ là lớp bọc gọi `lf.build_loop_tokens(grid_loops[:n], invalid, tokens10_reading0, 10, threads)` và trả `{"loop10_W": loops}`.

## 4. Thuật toán gốc và tác dụng
Không có thuật toán có tên. Kỹ thuật nền là **data augmentation bằng nhiễu đo thật** (noise augmentation) kết hợp với **suy giảm trung bình (averaging) bị bỏ đi**: chuyển từ "SNR cao sau khi trung bình" sang "SNR thấp của một loop" làm cho mô hình quen với biên độ nhiễu cao hơn.
- Tham số: xác suất `laug = 0,5`; 4 loop; K = 24; 33 kênh; chỉ reading 0, 10 s.
- Cho ta cái gì mà thêm nhiễu Gauss đơn giản không cho: nhiễu của một loop có cấu trúc vật lý thật (cùng pha, cùng ảnh hưởng của Taubin / mở pha / lọc), thay vì nhiễu trắng cộng thêm lên dạng sóng đã chuẩn hoá. Repo cũng có `input_noise = 0,1` (Gauss cộng lên đầu vào đã chuẩn hoá, `training.py` L223-224) áp dụng riêng, nên hai thứ bổ sung nhau (suy luận về lý do).

## 5. Nguồn: đọc chỗ nào, bài nói gì
Không nguồn nào trong bộ nguồn mô tả đúng kỹ thuật này. Dưới đây là nguồn chỉ nối ở mức khái niệm.

**(a) Mean Teacher — 2017_mean_teacher_tarvainen.** Đọc: Introduction, trang 1, đoạn mở đầu nói về việc thêm nhiễu vào đầu vào.

> "a classification model should favor functions that give consistent output for similar data points. One approach for achieving this is to add noise to the input of the model." [src:2017_mean_teacher_tarvainen p.1]

Giải thích: bài lập luận rằng mô hình nên cho đầu ra nhất quán với các điểm dữ liệu giống nhau, và một cách đạt được điều đó là thêm nhiễu vào đầu vào. Token một loop là một "phiên bản nhiễu" của cùng nhịp với nhãn không đổi, ứng với ý này. Khác: Mean Teacher là bài học bán giám sát cho phân loại ảnh, nhiễu là Gauss / phép dịch ảnh, còn đây là hồi quy huyết áp và nhiễu là đo từ loop riêng.

**(b) Shanmugam et al. 2021 — 2021_better_aggregation_tta_shanmugam.** Đọc: mục 6 (Discussion, trang 8), gạch đầu dòng "Targeted train-time augmentation policies".

> "TTA exploits a model's lack of invariance to certain transforms." [src:2021_better_aggregation_tta_shanmugam p.8]

Giải thích: bài nhận xét rằng TTA khai thác việc mô hình không bất biến với một số phép biến đổi, và gợi ý có thể dạy bất biến đó lúc huấn luyện. Điều này nối với phân công "huấn luyện bằng token một loop, suy luận bằng token trung bình + dịch bin ngực (bước 23)": hai augmentation khác nhau ở hai giai đoạn (suy luận của tôi, không phải ý của bài).

**(c) TI SWRA554A — ti_bpm.** Đọc: mục 4.2, trang 1, dùng để hiểu "loop" của repo là gì.

> "a frame consists of multiple blocks, each block consisting of NTX consecutive transmissions." [src:ti_bpm p.1]

Giải thích: đoạn này nói về cấu trúc khung của BPM-MIMO của TI (và nói rằng TDM-MIMO cũng cấu trúc tương tự), mỗi "block" gồm NTX lần phát liên tiếp. Với TDM, "block" của TI tương ứng với "loop" trong repo: ba lần phát TX1, TX3, TX2 (suy luận; tôi không biết repo cấu hình TDM hay BPM, tôi chỉ dựa vào `preprocessing.py` L3-4 nói chirp xếp "TX1 TX3 TX2" từng loop).

Nguồn không có toàn văn: không có nguồn nào liên quan trực tiếp.

## 6. Khác biệt giữa bài báo và repo
- Mean Teacher / Shanmugam là các kỹ thuật cho phân loại ảnh; repo là hồi quy trên tín hiệu radar. Nhiễu ở đây là biến thể đo thật (một loop) chứ không phải nhiễu tổng hợp.
- Shanmugam nói về TTA lúc kiểm tra, còn bước 21 là augmentation lúc huấn luyện. Bước 23 mới là TTA.
- Chỉ áp dụng cho một mạng (SBP beat 10 s) và chỉ cho reading 0.

## 7. Chưa xác minh / lưu ý
- Giả định "nhiễu của các loop độc lập nên trung bình giảm nhiễu" là suy luận vật lý; tôi chỉ đo tương quan giữa token (0,964 / 0,937 trên một recording), chưa đo SNR.
- Tôi không có số liệu so sánh có/không `laug` ở độ chính xác huyết áp (không có trong repo ở dạng tôi đọc).
- Thứ tự thời gian giữa các loop trong khung (khoảng cách chirp) tôi không đọc từ cấu hình radar; không khẳng định gì về nó.
- `loops_*.npz` chỉ khớp với `tok10/0` về thứ tự cửa sổ (146 cửa sổ). Nếu tính lại `tok10/0` với tham số khác, phải tính lại loop (code không tự kiểm tra).
