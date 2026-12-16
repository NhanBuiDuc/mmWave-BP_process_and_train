# Khảo sát 23 bước xử lý dữ liệu (`process.py`): mỗi bước một file

Mỗi bước tiền xử lý có một file riêng trong [`steps/`](steps/). Mỗi file có cùng khung 7 mục:
1. Tóm tắt (vào → ra, shape, key trong `.npz`)
2. Bài toán cần giải
3. Repo làm gì (trích code, đúng từng dòng)
4. Thuật toán gốc và tác dụng
5. Nguồn: đọc chỗ nào, bài nói gì (trích nguyên văn + giải thích)
6. Khác biệt giữa bài báo và repo
7. Chưa xác minh / lưu ý

## Đọc trước (giới hạn)
1. **Repo không trích dẫn bài nào** (đã grep `core/` và `docs/`). Các file chỉ nói "kỹ thuật tương ứng với ..." hoặc "cùng bài toán với ...", không nói "tác giả lấy từ bài X".
2. **Mức chắc chắn**: **A** = bước dùng đúng kỹ thuật của bài; **B** = cùng bài toán, cách làm khác / biến thể; **C** = không tìm thấy bài tương ứng, có vẻ là thiết kế riêng của repo.
   Nhiều bước là **C**. Đó là kết quả trung thực của việc tìm, không phải thiếu sót của khảo sát. Với các bước C, file giải thích bài toán và cách làm của repo, và gắn nhãn "(suy luận)" cho mọi lời giải thích về lý do.
3. **Trích dẫn đã được kiểm tra bằng script**: 158 đoạn trích nguyên văn từ bài báo (phải xuất hiện đúng trang đã ghi trong bản text của bài) và 143 đoạn code (phải khớp từng dòng với file trong repo). Kết quả: 0 lỗi.
   Script kiểm tra chỉ chạy trong phiên làm việc này; bản text của các bài không nằm trong repo.
4. **Bài không có toàn văn** (trả phí hoặc bị chặn): Taubin 1991, Park 2007, Li & Lin 2008, Droitcour 2004, Alizadeh 2019, Choi 2021, Inan 2015, Carter-Knapp-Nuttall 1973, Brown 1991, Itoh 1982, Slepian 1978, Jacobsen & Kootsookos 2007.
   Với các bài này **không có trích nguyên văn**; phần giải thích thuật toán là kiến thức chung và ghi rõ "chưa đối chiếu toàn văn".
5. **Số liệu thật** trong các file lấy từ một recording (`data/features/20261105_Bao_lan1.npz`, một số bước dùng thêm các file khác). Một số ví dụ là mô phỏng do mình tự chạy; mỗi chỗ đều gắn nhãn là mô phỏng.

## Mục lục

| Bước | File | Mức | Nội dung |
|---|---|---|---|
| 00 | [step_00_load](steps/step_00_load.md) | C | đọc ADC thô, `frame_clock`, cờ frame hỏng |
| 01 | [step_01_range_grids](steps/step_01_range_grids.md) | B | range FFT 512/1024/2048, bỏ DC mỗi chirp, trung bình 4 loop |
| 02 | [step_02_loop_grids](steps/step_02_loop_grids.md) | C | lưới 512 giữ riêng 4 loop |
| 03 | [step_03_fine_grids_quarter](steps/step_03_fine_grids_quarter.md) | C | lưới 1024, vị trí 1/4 bin |
| 04 | [step_04_fine_grids_eighth](steps/step_04_fine_grids_eighth.md) | C | lưới 2048, vị trí 1/8 và 3/8 bin |
| (B) | [step_B_readings](steps/step_B_readings.md) | C | "reading": đọc lưới ở offset sub-bin, bù high-pass IF, nội suy frame lỗi |
| 05 | [step_05_selection_maps](steps/step_05_selection_maps.md) | B | `m40` (multitaper, 40 ô log), `chest`, `sbp_c40` (phase modulation + Hadamard RX). Multitaper/DPSS là A |
| 06 | [step_06_bsm_stream](steps/step_06_bsm_stream.md) | B | beat-synchronous morphology |
| 07 | [step_07_spa_stream_skipped](steps/step_07_spa_stream_skipped.md) | C | bị bỏ qua |
| 08 | [step_08_coherence_streams](steps/step_08_coherence_streams.md) | B | `xr`: coherency của mỗi bin với bin ngực |
| 09 | [step_09_coherence_streams_b](steps/step_09_coherence_streams_b.md) | B | `xra`: coherency của cặp bin kề nhau |
| 10 | [step_10_beat_raw_windows](steps/step_10_beat_raw_windows.md) | B | Taubin circle fit, arctangent, unwrap, phase → mm, Hilbert envelope |
| 11 | [step_11_beat_tokens](steps/step_11_beat_tokens.md) | C | cắt từng nhịp tim thành token (24 / 48 slot × 48 kênh × 2 băng × 64 mẫu) |
| 12 | [step_12_beat_times_skipped](steps/step_12_beat_times_skipped.md) | C | bị bỏ qua |
| 13 | [step_13_channel_grouped_streams](steps/step_13_channel_grouped_streams.md) | C | `xr_rx`, `xra_rx`: coherency theo 4 nhóm RX |
| 14 | [step_14_high_frequency_stream](steps/step_14_high_frequency_stream.md) | C | `hf`: phổ 50–100 Hz |
| 15 | [step_15_fine_readings_dbp](steps/step_15_fine_readings_dbp.md) | C | 6 reading mịn cho DBP |
| 16 | [step_16_fine_readings_sbp](steps/step_16_fine_readings_sbp.md) | C | `sbp_c40` cho ±3, chỉ ở 10 s |
| 17 | [step_17_fine_readings_grouped](steps/step_17_fine_readings_grouped.md) | C | `xr_rx`, `xra_rx` của reading mịn |
| 18 | [step_18_beat_tokens_fine](steps/step_18_beat_tokens_fine.md) | C | token nhịp của reading mịn |
| 19 | [step_19_token_copy_skipped](steps/step_19_token_copy_skipped.md) | C | bị bỏ qua |
| 20 | [step_20_channel_beat_tokens](steps/step_20_channel_beat_tokens.md) | C | khối 33 kênh neo theo bin ngực |
| 21 | [step_21_loop_beat_tokens](steps/step_21_loop_beat_tokens.md) | C | token từ MỘT chirp loop (augmentation lúc train) |
| 22 | [step_22_fine_beat_tokens_cb](steps/step_22_fine_beat_tokens_cb.md) | C | khối 33 kênh cho reading mịn |
| 23 | [step_23_chest_slots](steps/step_23_chest_slots.md) | B | test-time augmentation trên ứng viên bin ngực |

Gợi ý đọc: 05 (dày nhất, 572 dòng) → 10 → 11 → 23 là bốn file có nhiều nội dung nhất.

## Nguồn dùng nhiều nhất (có toàn văn, PDF trong `pdf/`)
Thomson 1982 (multitaper, coherence; PDF không đặt trong `pdf/`, chỉ đọc để trích), TI SPYY005, TI datasheet IWR6843, TI BPM note, Pi-ViMo, Singh 2023, PolyPulse, Yu 2026 (SCG bằng FMCW), Marnach 2026 (envelope tim FMCW 24 GHz), Ishrak 2023 (arctangent demodulation), Hamidi (mã CDM/Hadamard), Shanmugam 2021 (TTA).
Danh sách đầy đủ và DOI: [`references.bib`](references.bib).

## Phát hiện trong lúc đọc code (đã ghi trong các file bước, kèm cách kiểm)
Đây là các điểm mình thấy khi đối chiếu code với nguồn. Chưa ai xác nhận chúng là lỗi; một số chỉ là chọn lựa thiết kế.
- **Bước 06**: dấu căn pha (`-angle`, dòng 296 của `feature_extraction.py`) có vẻ ngược so với docstring. Trên `bsm` đã lưu, pha trung bình tuyệt đối là 1.53 rad, tối đa 3.14 rad.
- **Bước 05**: `m40` dùng đoạn 4 s nên bin FFT cách nhau 0.25 Hz; nhiều ô tần số thấp trùng một bin (8 ô đầu của `xr`/`xra` giống nhau từng bit, xem bước 08). Các taper được lấy trọng số bằng nhau, không dùng trọng số thích nghi của Thomson. `pm` chia cho `|s|` (dòng 381), không phải `|s|²`, nên không có đơn vị radian.
- **Stage B**: bảng bù high-pass khớp mô hình hai bộ lọc bậc 1 (175 kHz và 350 kHz), nhưng giữ hằng số từ bin 15 trở đi nên bù thừa khoảng 12 % ở bin 20; chỉ bù biên độ, không bù pha.
- **Bước 00**: có session với frame toàn số 0 không bị cờ `invalid` (khớp `docs/KNOWN_ISSUES.md`).
- **Bước 23**: 85.9 % cửa sổ có `block_start` bị kẹp ở 5; phần trọng số rơi vào khối giống ứng viên 0 trung bình 96.1 %, nên TTA này gần như không làm lệch kết quả (đo trên 33 file feature, chưa chạy mạng).
- **Bước 14**: `hf` ở bin ngực tương quan 0.91 giữa các cửa sổ với phần cao của `m40`, nên có thể trùng thông tin.

## Lịch sử
Bản README đầu tiên của thư mục này (một bảng tóm tắt) có một chỗ sai: ghi `Im[zd·conj(s)]/|s|²` trong khi code chia cho `|s|`. Bản này thay thế nó.
