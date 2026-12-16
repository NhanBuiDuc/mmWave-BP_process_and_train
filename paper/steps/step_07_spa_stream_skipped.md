# Bước 07 — spa-stream (bị bỏ qua)
> Mức chắc chắn tổng thể: C (không tính gì cả; không có bài tương ứng vì ngay cả nội dung của luồng `spa` cũng không được mô tả trong repo)

## 1. Tóm tắt (vào → ra)

| mục | giá trị |
|---|---|
| đầu vào | không có (`step_07_spa_stream(*_unused)` nhận và bỏ qua mọi tham số) |
| đầu ra | `None` (không có shape, không có dtype) |
| lưu ở đâu | không lưu. Trong file đặc trưng thật `data/features/20261105_Bao_lan1.npz` (302 key) không có key nào chứa chữ `spa`. Các nhóm cấp cao nhất của file là `invalid_frames`, `maps`, `n_frames`, `start_s`, `tok10`, `tok20`; các luồng bên trong `maps/<go>/` là `m40, sbp_c40, bsm, chest, hf, xr, xr_rx, xra, xra_rx` (kiểm tra bằng `python -I`). |

Bước này nằm giữa bước 06 (`bsm`) và bước 08 (`xr`) trong danh sách 23 bước, nhưng trong bản triển khai (deployed v8.2) nó chỉ là một chỗ trống có tên.

## 2. Bài toán cần giải

Không có bài toán nào được giải ở bước này. Trong quá trình nghiên cứu, repo gốc có một bộ cache đặc trưng tên `spa` (xem docstring bên dưới: "writes the spa feature maps"). Khi đóng gói bản triển khai, tác giả kiểm tra xem mạng nào đọc `spa` và kết luận không có mạng nào đọc, nên bỏ bước.

Hệ quả của việc bỏ: nếu ai đó muốn tái tạo đúng cache nghiên cứu `spa`, họ không làm được từ repo này. Với mô hình đã triển khai thì không mất gì, vì không đầu vào mạng nào dùng nó (bằng chứng ở mục 3).

Về nội dung của `spa`: code và tài liệu của repo KHÔNG nói `spa` chứa gì. Chữ viết tắt có thể gợi "spatial" nhưng đó chỉ là phỏng đoán, không có căn cứ trong code (suy luận, chưa xác minh). Vì vậy file này không giải thích thuật toán của `spa`.

## 3. Repo làm gì (chứng minh bằng code là bước bị bỏ qua)

**(a) Bước 07 trả về `None` và chỉ in một dòng thông báo.** Docstring tự nói "NOT COMPUTED", nêu lý do, và thân hàm chỉ gọi `_skipped`.

```python
# core/preprocessing_steps.py L323-330
def step_07_spa_stream(*_unused):
    """Step 07 spa-stream: NOT COMPUTED (returns None).

    Research: `feat/build_feat.py` writes the "spa" feature maps (runs_5min/feat/cache).  The only reader is the research driver of the NXa2n
    network family (through N8_FC).  The deployed `dbp-learned-bin-selector-cnn` (NXa2n_dbp) reads the streams ("bsm", "xr", "xra"); no deployed
    network reads "spa", so v8.2 needs nothing from this step (feature_extraction.py header: "dropped").
    INPUTS   none.   OUTPUTS  None."""
    return _skipped(7, "spa")
```

Giải thích: dòng 330 là toàn bộ "tính toán". Docstring (dòng 324-329) nói: bộ cache nghiên cứu `spa` do `feat/build_feat.py` ghi ra, người đọc duy nhất là driver nghiên cứu của họ mạng NXa2n, và mạng triển khai `dbp-learned-bin-selector-cnn` đọc các luồng `bsm`, `xr`, `xra` chứ không đọc `spa`. Các đường dẫn `feat/build_feat.py`, `runs_5min/feat/cache` thuộc repo nghiên cứu cũ, không có trong repo này, nên mình không kiểm chứng được chúng (chưa xác minh).

**(b) Hàm trợ giúp `_skipped` không tạo ra dữ liệu.**

```python
# core/preprocessing_steps.py L203-205
def _skipped(number, why):
    say(f"step {number:02d} skipped: not used by the deployed networks")
    return None
```

Giải thích: `say(...)` chỉ in ra màn hình; `return None`. Tham số `why` ("spa") không được dùng.

**(c) Hằng số `SKIPPED_STEPS` khai báo bước 7, 12, 19 là bước bỏ qua.**

```python
# core/preprocessing_steps.py L62-67
STEP_NAMES = (
    "range-grids", "loop-grids", "fine-grids-quarter", "fine-grids-eighth", "selection-maps", "bsm-stream", "spa-stream",
    "coherence-streams", "coherence-streams-b", "beat-raw-windows", "beat-tokens", "beat-times", "channel-grouped-streams",
    "high-frequency-stream", "fine-readings-dbp", "fine-readings-sbp", "fine-readings-grouped", "beat-tokens-fine", "token-copy",
    "channel-beat-tokens", "loop-beat-tokens", "fine-beat-tokens-cb", "chest-slots")
SKIPPED_STEPS = (7, 12, 19)                 # nothing is computed: no deployed network reads their output
```

Giải thích: dòng 63 vẫn giữ tên `"spa-stream"` ở vị trí thứ 7 của `STEP_NAMES` để chỉ số bước (1..23) khớp với danh sách nghiên cứu; dòng 67 ghi rõ "nothing is computed: no deployed network reads their output".

**(d) Bộ điều phối `run_preprocessing` gọi hàm rồi bỏ kết quả `None`.**

```python
# core/preprocessing_steps.py L778-780
    # ---------------------------------------------------------------- step 07 spa-stream: skipped (no deployed network reads it)
    if 7 in wanted:
        finish(7, step_07_spa_stream(), time.time())
```

Giải thích: nếu người dùng chọn bước 7, `finish(7, None, ...)` chỉ ghi nhận bước đã "chạy" xong với kết quả rỗng. Không có `need(7, ...)` hay lệnh đọc dữ liệu đầu vào nào.

**(e) Bảng STEP_TABLE và phần đầu `feature_extraction.py` xác nhận.**

```python
# core/preprocessing_steps.py L83-83
    7: ("-", "None (skipped)"),
```

```python
# core/feature_extraction.py L34-34
   7 spa-stream (spa)                                        -> dropped: no deployed network reads `spa`
```

Giải thích: bảng ghi đầu vào "-" và đầu ra "None (skipped)". Phần đầu `feature_extraction.py` (bảng "Which research preprocessing step ... is replaced by what") ghi: bước 7 bị bỏ vì không mạng triển khai nào đọc `spa`. Tài liệu `docs/KNOWN_ISSUES.md` (mục 10, dòng 65) cũng liệt kê `spa` trong nhóm "Not implemented (not reached by the deployed v8.2 path)".

**(f) Các luồng phụ mà từng mạng DBP triển khai thật sự đọc không có `spa`.**

```python
# core/recipes.py L63-63
DBP_STREAMS = {"BSXaDHn_dbp": ("bsm", "xr_rx", "xra_rx", "hf"), "NXa2n_dbp": ("bsm", "xr", "xra"), "BSXaHA_dbp": ("bsm", "xr", "xra", "hf")}
```

Giải thích: ba mạng DBP dùng các luồng thêm `bsm`, `xr_rx`, `xra_rx`, `hf`, `xr`, `xra`. Không có `spa`. Mình cũng `grep` toàn bộ `core/*.py` (trừ thư mục `_old_flat_source`) tìm `spa`: chỉ khớp ở `preprocessing_steps.py` (tên bước ở dòng 63, hàm và docstring ở dòng 323-330, lời gọi ở dòng 778-780) và chú thích ở dòng 34 của `feature_extraction.py`; không có chỗ nào đọc một luồng tên `spa`.

**(g) Chạy thật.** Lệnh `python -I` gọi `ps.step_07_spa_stream()`: in `step 07 skipped: not used by the deployed networks` và trả về `None`; `ps.SKIPPED_STEPS == (7, 12, 19)`; `ps.STEP_TABLE[7] == ('-', 'None (skipped)')`.

## 4. Thuật toán gốc và tác dụng

Không có thuật toán nào để mô tả: bước bị bỏ. Repo không nêu `spa` tính từ đâu, bằng công thức gì. Mình không đoán.

## 5. Nguồn: đọc chỗ nào, bài nói gì

Không có nguồn. Trong bộ bài báo có toàn văn (Thomson 1982, Ishrak, TI, Hamidi, Pi-ViMo, Singh, PolyPulse, Yu 2026, Marnach 2026), không có bài nào liên quan tới một luồng đặc trưng tên `spa`; vì repo không định nghĩa `spa`, không có căn cứ để nối nó với một bài báo cụ thể. Không trích đoạn nào.

## 6. Khác biệt giữa bài báo và repo

Không áp dụng (không có bài báo tương ứng và không có tính toán).

## 7. Chưa xác minh / lưu ý

- Nội dung và công thức của `spa` trong repo nghiên cứu cũ: không biết. Chỉ có thể biết nếu có repo cũ (`feat/build_feat.py`).
- Khẳng định "không mạng nào đọc `spa`" dựa trên docstring và `grep` trong repo này; mình không chạy toàn bộ 9 mạng để kiểm chứng ngược.
- Nếu sau này cần `spa` cho huấn luyện lại một họ mạng nghiên cứu (NXa2n bản nghiên cứu), phải viết lại bước 07 từ repo cũ.
