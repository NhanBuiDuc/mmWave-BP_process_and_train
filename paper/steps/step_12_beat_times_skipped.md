# Bước 12 — beat-times (`step_12_beat_times`, BỊ BỎ QUA)
> Mức chắc chắn tổng thể: C (bước của pipeline nghiên cứu mà repo triển khai không tính; không có bài báo tương ứng)

## 1. Tóm tắt (vào → ra)

- **Đầu vào**: không có (`step_12_beat_times(*_unused)`).
- **Đầu ra**: `None`. Không tính gì, không lưu gì. Trong `data/features/20261105_Bao_lan1.npz` (đã in danh sách key) các key cấp cao nhất chỉ là `invalid_frames, maps, n_frames, start_s, tok10, tok20`; không có key nào tên `tmx` hay `tmt` (hai bản đồ của bước này trong pipeline nghiên cứu).
- Thời điểm nhịp và chu kỳ mà các mạng beat thật sự dùng **không đến từ bước 12** mà đến từ bước 11: các key `tk`, `rr`, `T` của `tok10/<go>` và `tok20/<go>`.

## 2. Bài toán cần giải

Trong pipeline nghiên cứu cũ, bước 12 ("beat-times") dựng hai bản đồ thời điểm / chu kỳ nhịp, `tmx` và `tmt`, từ chest, các luồng coherence và các token (`newn9/build_t.py` theo docstring). Chúng chỉ được các thí nghiệm nghiên cứu thuộc họ "N9" đọc. Không mạng nào trong bản triển khai v8.2 đọc chúng, nên bản triển khai bỏ bước này. Việc "tìm thời điểm từng nhịp" thực chất đã xảy ra ở bước 11 (xem `step_11_beat_tokens.md`, mục 3.3).

## 3. Repo làm gì (bằng chứng trong code)

Bước 12 là hàm rỗng, chỉ in thông báo:

```python
# core/preprocessing_steps.py L405-413
def step_12_beat_times(*_unused):
    """Step 12 beat-times: NOT COMPUTED (returns None).

    Research: `newn9/build_t.py` writes the beat-time / period maps "tmx" and "tmt" (runs_5min/newn9/cache_t) from the chest, the coherence streams
    and the tokens.  Their readers are research experiments of the N9 family (and step 13 of the research chain, which only needs the cache files to
    exist); no deployed v8.2 network reads tmx / tmt (feature_extraction.py header: "dropped").  The beat times that the beat networks use are the
    `tk` / `rr` / `T` of step 11.
    INPUTS   none.   OUTPUTS  None."""
    return _skipped(12, "beat-times")
```

Docstring nêu rõ (L408-411): hai bản đồ `tmx` / `tmt`, nơi đọc, và "no deployed v8.2 network reads tmx / tmt" và "The beat times that the beat networks use are the `tk` / `rr` / `T` of step 11". `_skipped` chỉ in một dòng và trả `None`:

```python
# core/preprocessing_steps.py L203-206
def _skipped(number, why):
    say(f"step {number:02d} skipped: not used by the deployed networks")
    return None

```

Danh sách bước bị bỏ qua và chỗ `run_preprocessing` gọi:

```python
# core/preprocessing_steps.py L67-67
SKIPPED_STEPS = (7, 12, 19)                 # nothing is computed: no deployed network reads their output
```

```python
# core/preprocessing_steps.py L805-806
    if 12 in wanted:
        finish(12, step_12_beat_times(), time.time())
```

Bảng đối chiếu bước nghiên cứu -> hàm của repo ở đầu `feature_extraction.py` cũng ghi:

```python
# core/feature_extraction.py L39-39
  12 beat-times (tmx, tmt)                                   -> dropped: tmx / tmt are not read by any deployed network
```

Bảng `STEP_TABLE` ghi đầu ra là "None (skipped)" (`core/preprocessing_steps.py` L88).

## 4. Thuật toán gốc và tác dụng

Không có: không tính gì. Phần "thời điểm nhịp" thực sự có trong repo (chu kỳ từ tự tương quan, lược pha, định vị đỉnh trong `±0.2 T`) nằm ở bước 11.

## 5. Nguồn: đọc chỗ nào, bài nói gì

Không có nguồn cho bước này vì repo không tính gì. Các bài liên quan đến việc xác định thời điểm nhịp (Yu et al. 2026, Zhu et al. 2025, Marnach et al. 2026) được đọc và trích ở `step_11_beat_tokens.md`, mục 5.

## 6. Khác biệt giữa bài báo và repo

Không áp dụng (bước không có tính toán).

## 7. Chưa xác minh / lưu ý

- Nội dung của `newn9/build_t.py` (cách tính `tmx`, `tmt`) nằm ngoài repo triển khai này; tôi không đọc được nên chỉ dựa vào docstring ở L407-411 của `core/preprocessing_steps.py`.
- Nếu sau này cần bản đồ thời điểm nhịp theo từng range bin, phải dùng lại code nghiên cứu; hàm hiện tại sẽ không cho gì.
