# Bước 19 — token-copy (`step_19_token_copy`, BỊ BỎ QUA)
> Mức chắc chắn tổng thể: C (không có kỹ thuật tương ứng trong bài báo: đây là một thao tác quản lý file của code nghiên cứu, repo cố ý không tái hiện)

## 1. Tóm tắt (vào → ra)

- **Vào**: không có (`*_unused`). **Ra**: `None`. Không lưu gì trong `data/features/<recording>.npz`.
- Bước nằm trong `SKIPPED_STEPS = (7, 12, 19)`: "nothing is computed: no deployed network reads their output".

## 2. Bài toán cần giải

Trong pipeline nghiên cứu cũ, mỗi bước là một "cache builder" ghi ra file và bước sau tìm file đó theo đường dẫn cố định. Bước 19 của danh sách nghiên cứu không tính gì mà chỉ làm cho cùng một file token (bước 11, 10 s) xuất hiện dưới hai đường dẫn, để các bước nghiên cứu sau tìm thấy. Theo docstring: "a file link, scratch/cache/tokrb3_10_P.npz -> runs_5min/rselb/cache/tokrb3_10_P.npz (the same file under a second name, so that the later research steps find it)".

Nếu "bỏ bước này" thì không hỏng gì ở repo hiện tại vì dữ liệu không đi qua file: token của bước 11 được truyền trực tiếp, trong bộ nhớ, sang các bước dùng nó.

## 3. Repo làm gì

```python
# core/preprocessing_steps.py L495-501
def step_19_token_copy(*_unused):
    """Step 19 token-copy: NOT COMPUTED (returns None).

    Research: a file link, scratch/cache/tokrb3_10_P.npz -> runs_5min/rselb/cache/tokrb3_10_P.npz (the same file under a second name, so that the
    later research steps find it).  There is no data to compute: in this code the tokens of step 11 are passed directly to steps 20, 21, 22, 23.
    INPUTS   none.   OUTPUTS  None."""
    return _skipped(19, "token-copy")
```

Hàm không đọc tham số, không tạo mảng, chỉ gọi `_skipped` (in một dòng `step 19 skipped: ...`, trả `None`):

```python
# core/preprocessing_steps.py L203-205
def _skipped(number, why):
    say(f"step {number:02d} skipped: not used by the deployed networks")
    return None
```

Và liệt kê bước trong hằng số:

```python
# core/preprocessing_steps.py L67-67
SKIPPED_STEPS = (7, 12, 19)                 # nothing is computed: no deployed network reads their output
```

Chứng minh rằng không bước nào cần "bản sao" mà bước 19 lẽ ra tạo: trong `run_preprocessing`, các bước dùng token lấy thẳng kết quả của bước 11 / 18 qua `need(...)`:

```python
# core/preprocessing_steps.py L845-852
    # ---------------------------------------------------------------- step 19 token-copy: skipped (a file link in the research code)
    if 19 in wanted:
        finish(19, step_19_token_copy(), time.time())

    # ---------------------------------------------------------------- step 20 channel-beat-tokens: anchored 33-channel blocks of the tokens of step 11
    if 20 in wanted:
        tic = time.time()
        finish(20, step_20_channel_beat_tokens(need(20, 11)), tic)
```

```python
# core/preprocessing_steps.py L862-870
    # ---------------------------------------------------------------- step 22 fine-beat-tokens-cb: anchored blocks of the fine tokens of step 18
    if 22 in wanted:
        tic = time.time()
        finish(22, step_22_fine_beat_tokens_cb(need(22, 18)), tic)

    # ---------------------------------------------------------------- step 23 chest-slots: chest candidates and the slot rows (steps 11 + 18)
    if 23 in wanted:
        tic = time.time()
        finish(23, step_23_chest_slots(need(23, 11), results.get("beat-tokens-fine")), tic)
```

- Bước 20 nhận `need(20, 11)` = kết quả của `beat-tokens`.
- Bước 22 nhận `need(22, 18)` = kết quả của `beat-tokens-fine`.
- Bước 23 nhận `need(23, 11)` và `results.get("beat-tokens-fine")`.
- Bước 21 cũng lấy `tok10` từ bước 11 (L857).
- `finish(19, step_19_token_copy(), ...)` chỉ ghi `results["token-copy"] = None` (`finish`, L727-728); không bước nào khác đọc khoá đó (ngoài danh sách `STEP_NAMES` và `STEP_TABLE[19] = ("-", "None (skipped)")`).

Tôi đã chạy `ps.step_19_token_copy()` trong Python: in `step 19 skipped: not used by the deployed networks` và trả `None`; `ps.SKIPPED_STEPS` in `(7, 12, 19)`, `ps.STEP_NAMES[18]` in `token-copy`.

Đường triển khai thật (`core/preprocessing.py`, `core/feature_extraction.extract_features`) tính token một lần rồi giữ trong dict, không qua file nên không cần bản sao.

## 4. Thuật toán gốc và tác dụng

Không có thuật toán. Chỉ là một "file link" (liên kết file / symlink hay bản sao) trong hệ thống file của code nghiên cứu. Không tham số, không đầu ra.

## 5. Nguồn: đọc chỗ nào, bài nói gì

Không áp dụng: không có bài nào trong bộ nguồn nói về thao tác này, vì nó không phải kỹ thuật xử lý tín hiệu. Không tìm thấy đoạn trong bài nói trực tiếp điều này.

Các token mà bước này (nếu có) làm "tìm thấy được" là của bước 11 (xem [step_11_beat_tokens.md](step_11_beat_tokens.md)) và bước 18 ([step_18_beat_tokens_fine.md](step_18_beat_tokens_fine.md)).

## 6. Khác biệt giữa bài báo và repo

- Pipeline nghiên cứu: bước 19 tạo liên kết file; repo: không có bước đó, token đi thẳng bằng bộ nhớ.

## 7. Chưa xác minh / lưu ý

- Mô tả "file link" lấy từ docstring của repo (code nghiên cứu gốc, `scratch/cache/...`, `runs_5min/rselb/cache/...`, không có trong repo này); tôi không kiểm tra được code nghiên cứu gốc, chỉ tin lời mô tả trong docstring.
- Tên khoá `results["token-copy"]` luôn là `None` nếu bước được chọn chạy; nếu bạn cần đủ 23 mục trong `results`, mục này là chỗ trống có chủ ý.
