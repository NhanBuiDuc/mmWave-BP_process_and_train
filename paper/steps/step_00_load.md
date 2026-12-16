# Bước 00 — load (đọc ADC thô, `frame_clock`, cờ frame hỏng)
> Mức chắc chắn tổng thể: C   (bước đọc file / kỹ thuật dữ liệu của repo; không có bài nào trong bộ nguồn mô tả việc này. Chỉ có hai sự kiện phần cứng, độ phân giải ADC và việc dữ liệu thô là tín hiệu IF, được nguồn mở xác nhận ở mức A.)

Bước 00 không nằm trong danh sách 23 bước nghiên cứu (`docs/dev_notes/PREPROCESSING_23_STEPS.md`, mục 1: "load (not numbered in the research list)"), nhưng mọi bước sau đều cần nó.

## 1. Tóm tắt (vào → ra)
- **Vào**: một thư mục session có `adc_data.bin` (int16 thô, 49152 byte mỗi frame), `frame_clock.csv` (cột `frame, pc_perf_s, missing_bytes`) và `steps.csv` (cột `step, name, type, t_start_s, t_end_s, frame_start, frame_end, status`).
- **Ra**:
  - `adc`  `(n, 24576)` `int16`. Chế độ (a) đo 10/20/30 s: mảng bộ nhớ thường, chỉ đọc. Chế độ (b) huấn luyện: `np.memmap` chỉ đọc, `(60000, 24576)`.
  - `invalid`  `(n,)` `bool`: `True` nếu frame bị mất dữ liệu.
- **Con số thật** (chạy `load_measurement` trên `20261105_Bao_lan1`, 2 s đầu của bước radar): `adc (400, 24576) int16`, giá trị nhỏ nhất -2129, lớn nhất 2583; `invalid (400,) bool`, 0 frame hỏng. `steps.csv` của session này có dòng `3,Radar 5 phút,radar,69.975,369.975,13995,73995,done`, tức 60000 frame = 300 s.
- **Lưu ở đâu**: `adc` không lưu (2,95 GB cho 60000 frame, `60000 x 49152` byte). Chỉ hai số vô hướng được lưu trong `data/features/<recording>.npz`: `n_frames` (`int64`, ví dụ 60000) và `invalid_frames` (`int64`, số frame hỏng; `20261105_Bao_lan1` có 0). Cả 33 file đặc trưng của session (tên bắt đầu bằng `2`) đều có hai key này; các file `loops_*.npz` thì không (chúng chỉ chứa `loop10/W`).
- 24576 = 256 mẫu x 4 RX x 3 TX x 4 loop x 2 (I, Q). Đó là số int16 trong một frame; 200 frame mỗi giây.

## 2. Bài toán cần giải
Radar IWR6843AOP phát chirp, trộn với tín hiệu thu được rồi ADC lấy mẫu tín hiệu hiệu tần (IF). DCA1000 ghi các mẫu đó xuống đĩa thành một dòng byte liên tục. Bài toán của bước này có ba phần.

1. **Tìm đúng đoạn cần dùng.** File `adc_data.bin` chứa cả các bước khác của phiên đo (đo huyết áp Omron, tìm vị trí, ...). Bước "Radar 5 phút" bắt đầu ở `frame_start` của `steps.csv` (session Bao: frame 13995). Cần `seek` đúng `first * 49152` byte.
2. **Đọc nhanh và không tốn RAM.** 5 phút = 2,95 GB. Chế độ huấn luyện dùng `memmap` để các bước sau đọc từng khối 25 frame; chế độ triển khai đọc một lần `f.read(n * 49152)`.
3. **Biết frame nào hỏng.** Khi gói UDP từ DCA1000 bị rơi, frame bị cắt hoặc điền 0. Frame đó, sau FFT, sẽ cho pha và biên độ vô nghĩa tại một mốc thời gian, làm nhiễu chuỗi pha theo thời gian mà các bước sau (chuỗi vi chuyển động ngực) phụ thuộc vào. Nếu không đánh dấu thì không thể nội suy (xem `step_B_readings.md`).

Ví dụ thật (session `20261104_Phuc_lan1`, bước radar 10690..70690): `frame_clock.csv` liệt kê frame 11056 với `missing_bytes = 21664` và frame 11070 với `missing_bytes = 48432`. Đếm số giá trị int16 khác 0 trong `adc_data.bin`: frame 11070 có 360 giá trị, mà `(49152 - 48432) / 2 = 360`; frame 11056 có 13731 giá trị, gần với `(49152 - 21664) / 2 = 13744`. Tức là `missing_bytes` đúng là số byte bị thiếu (điền 0) trong frame. Đây là suy luận từ số liệu, repo không giải thích cột này.

## 3. Repo làm gì
Constants dùng cho việc đọc:

```python
# core/preprocessing.py L49-58
class Constants:
    FS = 200                                    # frames per second
    N_SAMPLES = 256                             # ADC samples per chirp
    N_RX = 4
    N_TX = 3                                    # TX slots, chirp order TX1, TX3, TX2
    N_LOOPS = 4                                 # chirp loops per frame
    N_CHANNELS = N_TX * N_RX                    # 12 virtual channels
    SAMPLES_PER_FRAME = N_SAMPLES * N_RX * N_TX * N_LOOPS * 2        # int16 values (I and Q) = 24576
    BYTES_PER_FRAME = SAMPLES_PER_FRAME * 2                          # 49152
    FFT_SCALE = 128.0                           # range FFT divided by this
```

`BYTES_PER_FRAME = 24576 x 2 = 49152`. Mọi offset trong file đều tính bằng `frame x BYTES_PER_FRAME`.

**Tìm khoảng frame của bước radar.**

```python
# core/preprocessing.py L80-96
def radar_step_frames(session_dir, index: int = 0) -> tuple[int, int]:
    """[first, last) frame index of radar step `index` of a session (0 = the first / only one: the 5-minute step of a 5min session;
    9points sessions have 9 radar steps).

    steps.csv row of type "radar" (columns frame_start, frame_end); older sessions: events.csv record_start / record_end."""
    session_dir = Path(session_dir)
    steps_path = session_dir / "steps.csv"
    if steps_path.exists():
        steps = pd.read_csv(steps_path)
        radar = steps[steps.type == "radar"]
        if len(radar):
            return int(radar.frame_start.iloc[index]), int(radar.frame_end.iloc[index])
    events = pd.read_csv(session_dir / "events.csv")
    starts, ends = events[events.type == "record_start"], events[events.type == "record_end"]
    if len(starts) and len(ends):
        return int(starts.frame.iloc[0]), int(ends.frame.iloc[-1])
    raise FileNotFoundError(f"no radar step found in {session_dir}")
```

Đọc dòng `type == "radar"` của `steps.csv`; session cũ không có `steps.csv` thì dùng `events.csv`. Chỉ số `index` chọn bước radar (session `9points` có 9 bước).

**Cờ frame hỏng.**

```python
# core/preprocessing.py L99-105
def _invalid_flags(session_dir: Path, first_frame: int, n_frames: int) -> np.ndarray:
    """Bool (n_frames,): frames [first_frame, first_frame + n_frames) listed in frame_clock.csv with missing_bytes > 0."""
    clock = pd.read_csv(session_dir / "frame_clock.csv")
    lost = clock.frame[clock.missing_bytes > 0].to_numpy() - first_frame
    invalid = np.zeros(n_frames, bool)
    invalid[lost[(lost >= 0) & (lost < n_frames)]] = True
    return invalid
```

Công thức: `invalid[f - first] = True` nếu `frame_clock` có dòng với `frame = f` và `missing_bytes > 0`, và `f` nằm trong đoạn đang đọc. Chỉ các frame có dòng trong CSV với `missing_bytes > 0` mới bị đánh dấu.

**Chế độ (a), một phép đo ngắn.**

```python
# core/preprocessing.py L108-124
def load_measurement(session_dir, start_s: float, duration_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Raw frames of one measurement [start_s, start_s + duration_s) of a session.

    start_s is relative to the start of the 5-minute radar step. Reads the bytes with one sequential file read.
    Returns adc (n, 24576) int16 (read-only) and invalid (n,) bool, n = int(duration_s * 200)."""
    session_dir = Path(session_dir)
    first = radar_step_frames(session_dir)[0] + int(round(start_s * C.FS))
    n = int(duration_s * C.FS)
    with open(session_dir / "adc_data.bin", "rb") as f:
        f.seek(first * C.BYTES_PER_FRAME)
        buffer = f.read(n * C.BYTES_PER_FRAME)
    assert len(buffer) == n * C.BYTES_PER_FRAME, "measurement extends beyond the recording"
    adc = np.frombuffer(buffer, dtype=np.int16).reshape(n, C.SAMPLES_PER_FRAME)
    invalid = _invalid_flags(session_dir, first, n)
    say(f"[load_measurement] {session_dir.name}: start {start_s:g} s, {duration_s:g} s = {n} frames at {C.FS} Hz -> "
        f"{summary(adc=adc, invalid=invalid)}, {int(invalid.sum())} invalid frames")
    return adc, invalid
```

`start_s` tính từ đầu bước radar. `np.frombuffer(...).reshape(n, 24576)` không sao chép dữ liệu; `assert` bảo đảm đủ byte (nếu file bị cắt thì dừng, không đọc thiếu lặng lẽ).

**Chế độ (b), cả bước 5 phút để huấn luyện.**

```python
# core/preprocessing.py L127-144
def load_radar_step(session_dir, max_seconds=None, radar_index: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The 5-minute radar step of a session (training data): adc (n, 24576) int16 as a read-only memory map (nothing is
    loaded until used; compute_range_grids reads it in chunks) and invalid (n,) bool. Frame 0 = first frame of the step.
    max_seconds: keep only the first `max_seconds` of the step (None = all; used by `--demo`)."""
    session_dir = Path(session_dir)
    first, last = radar_step_frames(session_dir, radar_index)
    if max_seconds is not None:
        last = min(last, first + int(max_seconds * C.FS))
    raw = np.memmap(session_dir / "adc_data.bin", dtype=np.int16, mode="r")
    n_total = raw.size // C.SAMPLES_PER_FRAME
    if last > n_total:                       # never use a cut-off recording silently
        raise IncompleteRecordingError(f"{session_dir.name}: adc_data.bin holds {n_total} frames but radar step {radar_index} ends at "
                                       f"frame {last} (file is {n_total / last:.0%} of what steps.csv expects; incomplete copy?)")
    adc = raw[: n_total * C.SAMPLES_PER_FRAME].reshape(n_total, C.SAMPLES_PER_FRAME)[first:last]
    invalid = _invalid_flags(session_dir, first, last - first)
    say(f"[load_radar_step] {session_dir.name}: {last - first} frames = {(last - first) / C.FS:.0f} s at {C.FS} Hz (memory map) -> "
        f"{summary(adc=adc, invalid=invalid)}, {int(invalid.sum())} invalid frames")
    return adc, invalid
```

Điểm khác: dùng `np.memmap` (không tải gì cho đến khi dùng), và ném `IncompleteRecordingError` nếu `adc_data.bin` ngắn hơn `steps.csv` mong đợi ("never use a cut-off recording silently"). `process_recordings` bắt lỗi này, bỏ qua session đó và báo cuối cùng.

Hàm bọc của bước (không thêm logic):

```python
# core/preprocessing_steps.py L211-221
def step_00_load(session_dir, start_s=None, duration_s=None, max_seconds=None):
    """Load the raw ADC frames (the research builders read them from the session folder themselves).

    INPUTS   session_dir: folder with adc_data.bin, frame_clock.csv, steps.csv.
             start_s, duration_s: a measurement [start_s, start_s + duration_s) in seconds after the start of the radar step (mode a),
             or duration_s=None for the whole radar step (mode b); max_seconds (mode b only): keep only the first seconds.
    OUTPUTS  {"adc": (n, 24576) int16 (mode b: read-only memory map), "invalid": (n,) bool  frame lost (missing_bytes > 0)}
    Calls    preprocessing.load_measurement / preprocessing.load_radar_step."""
    if duration_s is None:
        return dict(zip(("adc", "invalid"), pre.load_radar_step(session_dir, max_seconds)))
    return dict(zip(("adc", "invalid"), pre.load_measurement(session_dir, 0.0 if start_s is None else start_s, duration_s)))
```

## 4. Thuật toán gốc và tác dụng
Đây không phải thuật toán có tên: chỉ là đọc nhị phân theo offset và tạo mặt nạ bool từ nhật ký của bộ ghi. Tham số quan trọng:

| tham số | giá trị | ý nghĩa |
|---|---|---|
| `FS` | 200 | frame mỗi giây (chu kỳ frame 5 ms, `frameCfg ... 5 ...` trong `config_used.cfg` của session) |
| `BYTES_PER_FRAME` | 49152 | 24576 int16 |
| `n` | `int(duration_s * 200)` | 10 s = 2000, 20 s = 4000, 5 phút = 60000 |

Cấu hình radar của session `20261105_Bao_lan1` (file `config_used.cfg` nằm trong thư mục dữ liệu, ngoài repo) cho biết lý do 24576: `profileCfg 0 60 10 6 39 0 0 100.02 1 256 8000 0 0 158` = 256 mẫu mỗi chirp, tốc độ lấy mẫu 8000 ksps, độ dốc 100,02 MHz/us; `channelCfg 15 7 0` = 4 RX, 3 TX; `frameCfg 0 2 4 0 5 1 0` = 3 chirp (TX1, TX3, TX2) lặp 4 loop, chu kỳ frame 5 ms; `adcCfg 2 1` = dữ liệu phức (I, Q) 16 bit. Một chirp quét 32 us x 100,02 MHz/us = 3,2 GHz, nên một range bin của FFT 256 điểm rộng c/(2B) = 4,68 cm (code ghi 4.683 cm).

Cái nó cho mà cách đơn giản hơn không cho: cờ `invalid` chính xác theo từng frame (thay vì đoán từ thời gian hay từ giá trị 0), và `memmap` để chạy được 5 phút x 12 kênh mà không đầy RAM.

## 5. Nguồn: đọc chỗ nào, bài nói gì
Không nguồn nào trong bộ nguồn nói về việc ghi / đọc `adc_data.bin` hay mất frame. Hai nguồn xác nhận bối cảnh phần cứng.

**TI IWR6843/IWR6443 datasheet** [`ti_iwr6843_ds`]. Đọc: mục 7.9 "RF Specification", trang 32 (bảng "Receiver").

> "ADC resolution 12 Bits" [src:ti_iwr6843_ds p.32]

> "ADC sampling rate (complex 1x) 12.5 Msps" [src:ti_iwr6843_ds p.32]

Giải thích: ADC của chip có 12 bit, tốc độ tối đa 12,5 Msps ở chế độ complex 1x. Session dùng 8 Msps complex (cấu hình `8000` ksps), nằm trong giới hạn. 12 bit được lưu trong ô int16; đó là lý do giá trị đo thật chỉ trong khoảng -2129..2583 (không phải đầy thang ±32768). Datasheet không nói gì về thứ tự byte của DCA1000.

**TI, The fundamentals of millimeter wave radar sensors** [`ti_spyy005`]. Đọc: trang 4, đoạn quanh Hình 4 ("IF frequency is constant").

> "The IF signal is valid only in the time interval where both the TX chirp and the RX chirp overlap" [src:ti_spyy005 p.4]

Giải thích: tín hiệu IF chỉ hợp lệ khi chirp phát và chirp thu chồng nhau. Vì thế cấu hình radar của session đặt `adcStartTime = 6 us` và lấy đúng 256 mẫu (32 us) trong đoạn quét `rampEndTime = 39 us`. Nối với bước này: `adc_data.bin` chứa đúng đoạn IF hợp lệ đó, không phải toàn bộ chirp.

**Yu et al. 2026, rSCG bằng FMCW** [`2026_yu_scg_cardiac_beamforming_fmcw`]. Đọc: phần mô tả phương pháp đề xuất (flowchart Hình 1), trang 4.

> "The rSCG signal is extracted from the raw intermediate frequency (IF) data sampled by the radar's analog-to-digital converter (ADC)." [src:2026_yu_scg_cardiac_beamforming_fmcw p.4]

Giải thích: bài này cũng bắt đầu từ dữ liệu IF thô tại ADC, giống repo (bài dùng AWR1642, 2T4R; repo dùng IWR6843AOP, 3T4R). Điểm chung chỉ là điểm xuất phát (dữ liệu ADC thô); bài không mô tả cách xử lý frame bị mất.

## 6. Khác biệt giữa bài báo và repo
- Các bài mở (Singh, Pi-ViMo, Yu) chỉ nói "lấy FFT của dữ liệu thô"; không bài nào nói về frame bị mất, cờ `invalid` hay nội suy. Phần đó là thiết kế của repo (mức C).
- Quy tắc `invalid` của repo chỉ dựa vào dòng `missing_bytes > 0` của `frame_clock.csv`. `docs/KNOWN_ISSUES.md` mục 2 và 3 ghi nhận giới hạn này.
- Thứ tự mẫu I/Q: repo giải mã luồng int16 thành `x[0::2] + 1j * x[1::2]` (I0 Q0 I1 Q1 ...). `docs/KNOWN_ISSUES.md` mục 1 nói dữ liệu ghi thực ra khớp thứ tự hai lane của DCA1000 hơn, nhưng giữ nguyên vì mọi trọng số mạng đã huấn luyện với cách giải mã này. Chi tiết nằm ở bước 01.

## 7. Chưa xác minh / lưu ý
- **Frame bằng 0 không bị đánh dấu (đo thật).** Trong `20261104_Phuc_lan1`, bước radar có 10 frame bị cờ `invalid` (các chỉ số tương đối 366, 380, 31958, 31972, 31978, 31980, 47291, 47300, 47445, 47446). Ngoài ra có 35 frame mà số frame không xuất hiện trong `frame_clock.csv` (ví dụ 367..379, 31959..31971, 47292..47299), và cả 35 frame đó trong `adc_data.bin` toàn số 0. Các frame này không bị cờ. Ví dụ: hai frame 366 và 380 bị cờ, còn 13 frame 367..379 nằm giữa chúng bằng 0 và không được nội suy. `docs/KNOWN_ISSUES.md` mục 2 ghi "115 frames ... all zeros but not listed". Con số 35 và 115 là các phép đếm khác nhau (một session so với toàn bộ); tôi chỉ tự đếm session Phuc.
- Với session `20261105_Bao_lan1`, `invalid_frames = 0` trong file đặc trưng, nên ví dụ chạy thật ở các bước sau không minh hoạ nội suy bằng cờ thật (xem `step_B_readings.md`, nơi dùng mặt nạ nhân tạo và nói rõ).
- Ý nghĩa cột `missing_bytes` (số byte thiếu của frame) là suy luận từ số liệu ở mục 2; repo không viết tài liệu cho cột này.
- Tài liệu `handover/03-TrainingAndRadarSignalProcessing/01_Radar_Signal_Processing.md` mà `KNOWN_ISSUES.md` nhắc không có trong repo này, nên tôi không đối chiếu được kết luận về thứ tự lane của DCA1000.
