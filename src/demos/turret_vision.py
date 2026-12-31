from __future__ import annotations

import csv
import re
import math
import os
import time
from collections import deque
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
import psutil
# ---------------- CONFIGURATION ----------------

# Voice input (16 kHz mono, 30 ms blocks).
SAMPLE_RATE = 16000
BLOCK_SIZE = 480
MIC_LATENCY = "high"
MAX_INPUT_OVERFLOWS = 10
OVERFLOW_WINDOW_SECONDS = 10.0
SILENCE_SECONDS = 0.7
MIN_SPEECH_SECONDS = 0.15
MAX_RECORD_SECONDS = 5.0
ENERGY_THRESHOLD = 0.012
ECHO_TAIL_SECONDS = 0.5
WHISPER_THREADS = 2
MIN_LOG_PROB = -0.65
MAX_NO_SPEECH = 0.5

MODEL_PATH = "yolo11n.pt"
CAMERA_INDEX = 1
WIDTH, HEIGHT = 640, 480

# Hiwonder bus and the previously calibrated two-axis mount.
COM_PORT = "COM5"
BAUDRATE = 1_000_000
YAW_ID, PITCH_ID = 2, 1
YAW_CENTER, PITCH_CENTER = 1630, 3148
YAW_LIMIT, PITCH_LIMIT = 180, 180
STEPS_PER_DEGREE = 4096 / 360
ENABLE_SERVOS = True

# Image-space servo controller (same signs/settings as the previously tested script).
FOCAL_LENGTH_X = 708.4
FOCAL_LENGTH_Y = 708.4
DEADBAND_PIXELS = 8
CORRECTION_GAIN = 0.55
MAX_CORRECTION_DEGREES = 8.0
UPDATE_INTERVAL = 0.06
MIN_SERVO_STEP = 2
MOVE_DURATION = 120
MOVE_SPEED = 700
IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.15
MAX_DETECTIONS = 40

# Run YOLO less often while a tracker is healthy; run it more often while lost.
DETECT_INTERVAL_TRACKING = 6
DETECT_INTERVAL_LOST = 2
DETECT_INTERVAL_IDLE = 4

# Re-detection association.
MIN_TRACK_IOU = 0.05
MAX_TRACK_CENTER_DISTANCE_FACTOR = 1.25
MIN_REACQUIRE_APPEARANCE = 0.42
MIN_REACQUIRE_CONFIDENCE = 0.20
REACQUIRE_MARGIN = 0.035

# CSRT is preferred when opencv-contrib-python is installed.
# If unavailable, the script uses the built-in Lucas-Kanade fallback.
PREFERRED_TRACKER = "CSRT"

# Lucas-Kanade fallback parameters.
LK_MAX_CORNERS = 160
LK_QUALITY_LEVEL = 0.01
LK_MIN_DISTANCE = 5
LK_FB_MAX_ERROR = 1.8
LK_MIN_POINTS = 6
LK_MIN_INLIERS = 5
LK_RESEED_INTERVAL = 5

# Runtime / display.
WINDOW_NAME = "Single-Object Tracking Benchmark"
SHOW_DETECTIONS = True

# ------------------------------------------------

CENTER_X, CENTER_Y = WIDTH // 2, HEIGHT // 2

run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
run_dir = os.path.join("tracking_benchmarks_sot", run_id)

csv_path = os.path.join(run_dir, "frame_metrics.csv")
summary_path = os.path.join(run_dir, "summary.txt")

model = None
camera = None
process = None
bus = None
yaw_servo = None
pitch_servo = None
yaw_position = None
pitch_position = None
last_servo_update = 0.0
servo_commands = 0
servo_times: list[float] = []

selected_class: Optional[int] = None
selected_name: Optional[str] = None
selected_box: Optional[tuple[float, float, float, float]] = None
selected_template = None
sot = None
tracker_name = "not initialized"

current_detections: list[dict] = []
latest_frame = None

# Runtime state.
frame_count = 0
last_detection_frame = -10_000
last_detection_time_ms = 0.0
last_detection_count = 0
last_same_class_count = 0
last_raw_detection_had_class = False
last_visible = False
loss_started: Optional[float] = None
continuous_start: Optional[float] = None
longest_continuous = 0.0
longest_loss = 0.0

# Metrics.
start_time = time.perf_counter()
camera_intervals: list[float] = []
processing_fps_window = deque(maxlen=60)
inference_ms_values: list[float] = []
cpu_values: list[float] = []
ram_values: list[float] = []
center_errors: list[float] = []
reacquisition_times: list[float] = []

selected_frames = 0
target_visible_frames = 0
tracking_losses = 0
lost_frames = 0
tracker_update_failures = 0
tracker_updates = 0
detector_calls = 0
detections_with_selected_class = 0
detections_without_selected_class = 0
tracker_corrections = 0
successful_reacquisitions = 0

last_capture_time: Optional[float] = None


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def mean(values) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def percentile95(values) -> float:
    if not values:
        return 0.0
    arr = sorted(values)
    return float(arr[min(len(arr) - 1, int((len(arr) - 1) * 0.95))])


def angle_to_position(angle: float, center: int, limit: float) -> int:
    angle = clamp(angle, -limit, limit)
    return int(clamp(center + int(angle * STEPS_PER_DEGREE), 0, 4095))


import argparse
import base64
import ctypes
import inspect
import queue
import subprocess
import threading
import sys
from numbers import Integral

selected_id = None
stopped = threading.Event()
shutdown = threading.Event()
port_lock = threading.RLock()
pause_motion = threading.Event()
commands = queue.SimpleQueue()
speech = queue.Queue(maxsize=1)
children = []
ready = threading.Event()
last_backend = "none"
started_motion = False
voice_enabled = True


def sdk_check():
    import hiwonder
    print("SDK:", hiwonder.__file__)
    for fn, args, kwargs in [
        (HiwonderBus, (COM_PORT,), {"baudrate": BAUDRATE}),
        (Servo, (None,), {"servo_id": 1}),
        (sync_move, (None, [(1, 2049, 120, 700)]), {}),
        (HiwonderBus.close, (None,), {}),
    ]:
        sig = inspect.signature(fn)
        print(fn.__name__, sig)
        sig.bind(*args, **kwargs)
    prop = inspect.getattr_static(Servo, "position")
    print("Servo.position:", type(prop).__name__)
    if isinstance(prop, property):
        inspect.signature(prop.fget).bind(None)
    elif callable(prop):
        inspect.signature(prop).bind(None)


def read_servo_position(servo, name):
    try:
        value = servo.position
        if callable(value):
            value = value()
        if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= 4095:
            raise ValueError(f"invalid position {value!r}")
        return int(value)
    except Exception as exc:
        raise RuntimeError(f"{name} position read failed. Motion inhibited. {exc}") from exc


def connect_servos():
    global bus, yaw_servo, pitch_servo, yaw_position, pitch_position
    if not ENABLE_SERVOS or stopped.is_set():
        return
    sdk_check()
    with port_lock:
        bus = HiwonderBus(COM_PORT, baudrate=BAUDRATE)
        yaw_servo = Servo(bus, servo_id=YAW_ID)
        pitch_servo = Servo(bus, servo_id=PITCH_ID)
        yaw_position = read_servo_position(yaw_servo, "Yaw")
        pitch_position = read_servo_position(pitch_servo, "Pitch")
        print("Read yaw, pitch:", yaw_position, pitch_position)
        center_servos()


def hold():
    """Override an in-flight command only with measured positions."""
    global yaw_position, pitch_position, started_motion
    with port_lock:
        if not started_motion or bus is None:
            return
        moves, errors = [], []
        for axis, servo, sid in (("Yaw", yaw_servo, YAW_ID), ("Pitch", pitch_servo, PITCH_ID)):
            try:
                pos = read_servo_position(servo, axis)
                moves.append((sid, pos, MOVE_DURATION, MOVE_SPEED))
                if sid == YAW_ID:
                    yaw_position = pos
                else:
                    pitch_position = pos
            except Exception as exc:
                errors.append(str(exc))
        if moves and sync_move(bus, moves) is False:
            errors.append("Hold write failed")
        started_motion = False
        if errors:
            raise RuntimeError(" / ".join(errors))


def emergency(reason):
    stopped.set()
    print("STOP:", reason, flush=True)
    try:
        hold()
    except Exception as exc:
        print("Cannot confirm hold:", exc, file=sys.stderr)


def watch_key():
    pressed = ctypes.windll.user32.GetAsyncKeyState
    while not shutdown.is_set():
        if pressed(0x7B) & 0x8000:  # F12, even outside the preview
            emergency("F12")
            return
        shutdown.wait(.01)


def move_servos(yaw_target, pitch_target):
    global yaw_position, pitch_position, servo_commands, started_motion
    with port_lock:
        if stopped.is_set() or pause_motion.is_set() or not ENABLE_SERVOS or bus is None:
            return
        if yaw_position is None or pitch_position is None:
            raise RuntimeError("No valid initial positions")
        yaw_target = int(clamp(yaw_target, 0, 4095))
        pitch_target = int(clamp(pitch_target, 0, 4095))
        if (yaw_target, pitch_target) == (yaw_position, pitch_position):
            return
        started_motion = True
        if sync_move(bus, [(YAW_ID, yaw_target, MOVE_DURATION, MOVE_SPEED),
                           (PITCH_ID, pitch_target, MOVE_DURATION, MOVE_SPEED)]) is False:
            raise RuntimeError("Servo write failed")
        yaw_position, pitch_position = yaw_target, pitch_target
        servo_commands += 1
        servo_times.append(time.perf_counter())


TALK = r"""
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$v = [System.Speech.Synthesis.SpeechSynthesizer]::new()
$v.SetOutputToDefaultAudioDevice()
[Console]::WriteLine('ready')
[Console]::Out.Flush()
while ($null -ne ($line = [Console]::ReadLine())) {
    $v.Speak($line)
    [Console]::WriteLine('done')
    [Console]::Out.Flush()
}
"""

DIGITS = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789"))
WAKE_WORDS = {"turret", "turrent", "turrets", "terret", "turet", "turrit", "terry", "glock", "block", "lock", "mock", "rhino", "ryno", "ryhno", "rhyknow"}

def parse_command(line):
    # Keep letters and numbers together so "track12" cannot become two words.
    words = re.findall(r"[^\W_]+", line.casefold())
    if not words or words[0] not in WAKE_WORDS:
        return None
    if words[1:] == ["stop", "tracking"]:
        return "stop"
    if words[1:] == ["what", "can", "you", "see"]:
        return "list"
    if words[1:2] == ["track"]:
        if re.search(r"[-−+]\s*[0-9]|[0-9][./:][0-9]", line):
            return None  # Reject signed, fractional and time-like IDs.
        digits = "".join(DIGITS.get(w, w) for w in words[2:])
        if re.fullmatch(r"[0-9]{1,8}", digits):
            return int(digits)
    return None


class VoiceInput:
    """One lock protects recording state, playback transitions and command delivery."""
    def __init__(self):
        self.lock = threading.Condition()
        self.pending = deque(maxlen=3)
        self.pre_roll = deque(maxlen=10)
        self.generation = 0
        self.resume_at = 0.0
        self.error = None
        self.overflow_times = deque()
        self.overflow_count = 0
        self.last_block = time.monotonic()
        self.reset()

    def reset(self):
        self.pre_roll.clear()
        self.recorded = []
        self.silence = self.voiced = 0

    def playback(self, active):
        with self.lock:
            self.generation += 1
            self.resume_at = math.inf if active else time.monotonic() + ECHO_TAIL_SECONDS
            self.reset()
            self.pending.clear()
            self.lock.notify_all()

    def callback(self, indata, frames, timing, status):
        # Segment directly here so there is no extra queue of raw mic buffers.
        try:
            now = time.monotonic()
            self.last_block = now
            age = max(frames / SAMPLE_RATE, timing.currentTime - timing.inputBufferAdcTime)
            with self.lock:
                if shutdown.is_set() or stopped.is_set() or self.error is not None:
                    return
                if status:
                    if getattr(status, "input_overflow", False):
                        # PortAudio lost samples. Drop the damaged block and any
                        # partial recording so Whisper never joins across the gap.
                        self.reset()
                        self.overflow_count += 1
                        self.overflow_times.append(now)
                        while self.overflow_times and now - self.overflow_times[0] > OVERFLOW_WINDOW_SECONDS:
                            self.overflow_times.popleft()
                        if len(self.overflow_times) >= MAX_INPUT_OVERFLOWS:
                            raise RuntimeError("Repeated microphone input overflows")
                        return
                    raise RuntimeError(f"Microphone stream: {status}")
                if now - age < self.resume_at:
                    return
                block = indata[:, 0].copy()
                loud = np.sqrt(np.mean(block ** 2)) > ENERGY_THRESHOLD
                if not self.recorded:
                    if not loud:
                        self.pre_roll.append(block)
                        return
                    self.recorded = list(self.pre_roll)
                    self.pre_roll.clear()
                self.recorded.append(block)
                if loud:
                    self.voiced += frames
                    self.silence = 0
                else:
                    self.silence += frames
                if (self.silence >= SILENCE_SECONDS * SAMPLE_RATE or
                        len(self.recorded) * BLOCK_SIZE >= MAX_RECORD_SECONDS * SAMPLE_RATE):
                    if self.voiced >= MIN_SPEECH_SECONDS * SAMPLE_RATE:
                        if len(self.pending) == self.pending.maxlen:
                            raise RuntimeError("Transcription queue full")
                        self.pending.append((self.generation, self.recorded))
                        self.lock.notify()
                    self.reset()
        except Exception as exc:
            # PortAudio swallows callback exceptions. Let the monitor request a hold.
            self.error = exc

    def transcribe(self, recognizer):
        while not shutdown.is_set() and not stopped.is_set():
            with self.lock:
                if not self.pending:
                    self.lock.wait(.1)
                    continue
                generation, blocks = self.pending.popleft()
            segments, _ = recognizer.transcribe(
                np.concatenate(blocks), language="en", beam_size=1,
                vad_filter=True, condition_on_previous_text=False,
                no_speech_threshold=None)  # Evaluate every returned segment below.
            parts = list(segments)
            if not parts or not all(s.avg_logprob >= MIN_LOG_PROB and
                                    s.no_speech_prob < MAX_NO_SPEECH for s in parts):
                continue
            line = " ".join(s.text.strip() for s in parts)
            cmd = parse_command(line)
            with self.lock:
                if (generation != self.generation or time.monotonic() < self.resume_at
                        or shutdown.is_set() or stopped.is_set() or self.error):
                    continue
                if cmd is not None:
                    if cmd == "stop" or isinstance(cmd, int):
                        pause_motion.set()
                    commands.put(cmd)
            print("Recognized:", line, flush=True)


voice_threads = []
talk_ready = threading.Event()


def audio_worker(mic):
    encoded = base64.b64encode(TALK.encode("utf-16le")).decode()
    child = subprocess.Popen(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, encoding="ascii", errors="replace",
        creationflags=subprocess.CREATE_NO_WINDOW)
    children.append(child)
    try:
        if shutdown.is_set():
            return
        if child.stdout.readline().strip() != "ready":
            raise RuntimeError("Windows speech output failed to initialize")
        talk_ready.set()
        while not shutdown.is_set() and not stopped.is_set():
            if child.poll() is not None:
                raise RuntimeError("Windows speech output exited")
            try:
                message = speech.get(timeout=.1)
            except queue.Empty:
                continue
            for sentence in re.split(r"(?<=[.!?])\s+|[\r\n]+", message.strip()):
                if not sentence or shutdown.is_set() or stopped.is_set():
                    break
                # A hung synthesizer is a fault. Only Speak's reply opens the gate normally.
                watchdog = threading.Timer(60, child.kill)
                mic.playback(True)
                try:
                    watchdog.start()
                    child.stdin.write(sentence + "\n")
                    child.stdin.flush()
                    if child.stdout.readline().strip() != "done":
                        raise RuntimeError("Missing speech completion reply")
                finally:
                    watchdog.cancel()
                    mic.playback(False)
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=2)
        child.stdin.close()
        child.stdout.close()


def microphone_worker(mic, sd):
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=BLOCK_SIZE, latency=MIC_LATENCY,
                        callback=mic.callback) as stream:
        mic.last_block = time.monotonic()
        reported_overflows = 0
        last_report = 0.0
        while not shutdown.is_set() and not stopped.is_set():
            if mic.error:
                raise mic.error
            if not stream.active or time.monotonic() - mic.last_block > 2:
                raise RuntimeError("Microphone stream stopped")
            if mic.overflow_count != reported_overflows and time.monotonic() - last_report >= 1:
                reported_overflows = mic.overflow_count
                last_report = time.monotonic()
                print(f"Microphone input overflow recovered (total: {reported_overflows}). "
                      "Repeat the command if it was interrupted.", flush=True)
            ready.set()
            shutdown.wait(.05)


def run_voice(fn, *args):
    try:
        fn(*args)
    except Exception as exc:
        if not shutdown.is_set() and not stopped.is_set():
            emergency(f"Audio failed. {exc}")


def say(message):
    print(message)
    if voice_enabled:
        try:
            speech.put_nowait(message)
        except queue.Full:
            print("Voice busy, skipped queued announcement.")


def launch(fn, *args):
    threading.Thread(target=fn, args=args, daemon=True).start()


def start_audio():
    if not voice_enabled:
        return
    import sounddevice as sd
    from faster_whisper import WhisperModel
    print("Loading Faster-Whisper small.en (first download may take a while)...", flush=True)
    recognizer = WhisperModel("small.en", device="cpu", compute_type="int8",
                              cpu_threads=WHISPER_THREADS, num_workers=1)
    if stopped.is_set() or shutdown.is_set():
        raise RuntimeError("Voice startup stopped")
    mic = VoiceInput()
    for fn, args in [(audio_worker, (mic,)), (mic.transcribe, (recognizer,)),
                     (microphone_worker, (mic, sd))]:
        thread = threading.Thread(target=run_voice, args=(fn, *args), daemon=True,
                                  name=fn.__name__)
        thread.start()
        voice_threads.append(thread)
    # Only time out device initialization, never model download/loading.
    deadline = time.monotonic() + 30
    while not (ready.is_set() and talk_ready.is_set()):
        if stopped.is_set() or shutdown.is_set() or time.monotonic() > deadline:
            raise RuntimeError("Voice devices unavailable or startup stopped")
        shutdown.wait(.05)
    if stopped.is_set() or shutdown.is_set():
        raise RuntimeError("Voice startup stopped")
    print("Listening on the default microphone with Faster-Whisper.")


def grab_frames(out):
    # Own the camera on one thread. A hung driver cannot block the main loop.
    cap = None
    try:
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError(f"Camera {CAMERA_INDEX} unavailable")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        while not shutdown.is_set():
            ok, frame = cap.read()
            if not ok or frame is None or not frame.size:
                raise RuntimeError("Camera read failed or disconnected")
            if out.full():
                try:
                    out.get_nowait()
                except queue.Empty:
                    pass
            out.put_nowait((time.perf_counter(), frame))
    except Exception as exc:
        if not shutdown.is_set():
            emergency(str(exc))
    finally:
        if cap is not None:
            cap.release()


def get_frame(out):
    end = time.monotonic() + (10 if not frame_count else 2)
    while not stopped.is_set():
        try:
            return out.get(timeout=.05)
        except queue.Empty:
            if time.monotonic() >= end:
                raise RuntimeError("Camera stalled")
    return None, None


def update_servo_control(target_box) -> None:
    """Move the pan/tilt mount to reduce the selected target's image offset."""
    global last_servo_update
    if not ENABLE_SERVOS or bus is None or target_box is None:
        return
    now = time.perf_counter()
    if now - last_servo_update < UPDATE_INTERVAL:
        return
    last_servo_update = now

    cx, cy = box_center(target_box)
    dx = cx - CENTER_X
    dy = cy - CENTER_Y
    new_yaw = yaw_position
    new_pitch = pitch_position

    if abs(dx) > DEADBAND_PIXELS:
        horizontal_error_deg = math.degrees(math.atan2(dx, FOCAL_LENGTH_X))
        yaw_angle = (yaw_position - YAW_CENTER) / STEPS_PER_DEGREE
        # Calibrated direction: add horizontal image error from yaw.
        yaw_angle += clamp(
            horizontal_error_deg * CORRECTION_GAIN,
            -MAX_CORRECTION_DEGREES,
            MAX_CORRECTION_DEGREES,
        )
        new_yaw = angle_to_position(yaw_angle, YAW_CENTER, YAW_LIMIT)

    if abs(dy) > DEADBAND_PIXELS:
        vertical_error_deg = math.degrees(math.atan2(dy, FOCAL_LENGTH_Y))
        pitch_angle = (pitch_position - PITCH_CENTER) / STEPS_PER_DEGREE
        # Calibrated direction: add vertical image error to pitch.
        pitch_angle += clamp(
            vertical_error_deg * CORRECTION_GAIN,
            -MAX_CORRECTION_DEGREES,
            MAX_CORRECTION_DEGREES,
        )
        new_pitch = angle_to_position(pitch_angle, PITCH_CENTER, PITCH_LIMIT)

    if (
        abs(new_yaw - yaw_position) >= MIN_SERVO_STEP
        or abs(new_pitch - pitch_position) >= MIN_SERVO_STEP
    ):
        move_servos(new_yaw, new_pitch)


def center_servos() -> None:
    """Return both axes to their calibrated center positions."""
    if not ENABLE_SERVOS or bus is None:
        print("Cannot center servos: bus is not connected.")
        return
    move_servos(YAW_CENTER, PITCH_CENTER)
    print("Center requested. Use F12 to stop.")


def box_to_int(box):
    return tuple(int(round(v)) for v in box)


def box_xywh(box):
    x1, y1, x2, y2 = box
    return (float(x1), float(y1), float(max(1.0, x2 - x1)), float(max(1.0, y2 - y1)))


def clip_box(box, frame_shape):
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = map(float, box)
    x1 = clamp(x1, 0, w - 1)
    y1 = clamp(y1, 0, h - 1)
    x2 = clamp(x2, 0, w - 1)
    y2 = clamp(y2, 0, h - 1)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return (x1, y1, x2, y2)


def box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def center_distance(a, b) -> float:
    ax, ay = box_center(a)
    bx, by = box_center(b)
    return math.hypot(ax - bx, ay - by)


def crop_box(frame, box, inner: float = 0.0):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    dx = (x2 - x1) * inner
    dy = (y2 - y1) * inner
    x1 = int(clamp(x1 + dx, 0, w - 1))
    y1 = int(clamp(y1 + dy, 0, h - 1))
    x2 = int(clamp(x2 - dx, x1 + 1, w))
    y2 = int(clamp(y2 - dy, y1 + 1, h))
    crop = frame[y1:y2, x1:x2]
    return crop if crop.size else None


def make_color_template(frame, box):
    crop = crop_box(frame, box, inner=0.08)
    if crop is None or crop.shape[0] < 12 or crop.shape[1] < 12:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def color_similarity(reference, candidate) -> float:
    if reference is None or candidate is None:
        return 0.0
    corr = cv2.compareHist(reference, candidate, cv2.HISTCMP_CORREL)
    return clamp((float(corr) + 1.0) / 2.0, 0.0, 1.0)


class LucasKanadeTracker:
    """Built-in OpenCV sparse optical-flow single-object tracker fallback."""

    name = "Lucas-Kanade Optical Flow"

    def __init__(self):
        self.prev_gray = None
        self.points = None
        self.box = None
        self.frame_index = 0

    def _seed_points(self, gray, box):
        x1, y1, x2, y2 = map(int, box)
        # Favor interior texture and avoid edges/background where possible.
        mx = max(2, int((x2 - x1) * 0.12))
        my = max(2, int((y2 - y1) * 0.12))
        sx1, sy1 = min(x2 - 1, x1 + mx), min(y2 - 1, y1 + my)
        sx2, sy2 = max(sx1 + 1, x2 - mx), max(sy1 + 1, y2 - my)
        mask = np.zeros(gray.shape, dtype=np.uint8)
        mask[sy1:sy2, sx1:sx2] = 255
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=LK_MAX_CORNERS,
            qualityLevel=LK_QUALITY_LEVEL,
            minDistance=LK_MIN_DISTANCE,
            mask=mask,
            blockSize=7,
            useHarrisDetector=False,
        )
        return pts

    def init(self, frame, box):
        clipped = clip_box(box, frame.shape)
        if clipped is None:
            return False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        points = self._seed_points(gray, clipped)
        if points is None or len(points) < LK_MIN_POINTS:
            # Low-texture fallback: relax the feature spacing/quality once.
            x1, y1, x2, y2 = map(int, clipped)
            mask = np.zeros(gray.shape, dtype=np.uint8)
            mask[y1:y2, x1:x2] = 255
            points = cv2.goodFeaturesToTrack(
                gray, maxCorners=LK_MAX_CORNERS, qualityLevel=0.003,
                minDistance=3, mask=mask, blockSize=5
            )
        if points is None or len(points) < LK_MIN_POINTS:
            return False
        self.prev_gray = gray
        self.points = points.astype(np.float32)
        self.box = clipped
        self.frame_index = 0
        return True

    def update(self, frame):
        if self.prev_gray is None or self.points is None or self.box is None:
            return False, None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        next_points, status_fwd, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.points, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )
        if next_points is None or status_fwd is None:
            self.prev_gray = gray
            return False, None
        back_points, status_back, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.prev_gray, next_points, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )
        if back_points is None or status_back is None:
            self.prev_gray = gray
            return False, None

        old = self.points.reshape(-1, 2)
        new = next_points.reshape(-1, 2)
        back = back_points.reshape(-1, 2)
        fb_error = np.linalg.norm(old - back, axis=1)
        valid = (
            status_fwd.reshape(-1).astype(bool)
            & status_back.reshape(-1).astype(bool)
            & (fb_error < LK_FB_MAX_ERROR)
        )
        old_good, new_good = old[valid], new[valid]
        if len(old_good) < LK_MIN_POINTS:
            self.prev_gray = gray
            self.points = next_points[valid].reshape(-1, 1, 2) if np.any(valid) else None
            return False, None

        matrix, inlier_mask = cv2.estimateAffinePartial2D(
            old_good, new_good, method=cv2.RANSAC,
            ransacReprojThreshold=3.0, maxIters=2000,
            confidence=0.99, refineIters=10
        )
        if matrix is None or inlier_mask is None:
            self.prev_gray = gray
            self.points = new_good.reshape(-1, 1, 2)
            return False, None

        inliers = inlier_mask.reshape(-1).astype(bool)
        if int(np.count_nonzero(inliers)) < LK_MIN_INLIERS:
            self.prev_gray = gray
            self.points = new_good.reshape(-1, 1, 2)
            return False, None

        scale = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
        if not 0.65 <= scale <= 1.50:
            self.prev_gray = gray
            self.points = new_good[inliers].reshape(-1, 1, 2)
            return False, None

        x1, y1, x2, y2 = self.box
        corners = np.array(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
        ).reshape(-1, 1, 2)
        warped = cv2.transform(corners, matrix).reshape(-1, 2)
        new_box = (
            float(np.min(warped[:, 0])), float(np.min(warped[:, 1])),
            float(np.max(warped[:, 0])), float(np.max(warped[:, 1]))
        )
        new_box = clip_box(new_box, frame.shape)
        if new_box is None:
            self.prev_gray = gray
            self.points = new_good[inliers].reshape(-1, 1, 2)
            return False, None

        self.box = new_box
        self.prev_gray = gray
        self.points = new_good[inliers].reshape(-1, 1, 2)
        self.frame_index += 1
        if self.frame_index % LK_RESEED_INTERVAL == 0 or len(self.points) < 24:
            reseeded = self._seed_points(gray, new_box)
            if reseeded is not None and len(reseeded) >= LK_MIN_POINTS:
                self.points = reseeded.astype(np.float32)
        return True, new_box


class SingleObjectTracker:
    """CSRT when available, otherwise the in-file Lucas-Kanade implementation."""

    def __init__(self):
        self.backend = None
        self.name = None
        self._make_backend()

    def _make_backend(self):
        if PREFERRED_TRACKER.upper() == "CSRT":
            creators = []
            if hasattr(cv2, "TrackerCSRT_create"):
                creators.append(cv2.TrackerCSRT_create)
            if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
                creators.append(cv2.legacy.TrackerCSRT_create)
            for create in creators:
                try:
                    self.backend = create()
                    self.name = "CSRT"
                    return
                except Exception:
                    pass
        self.backend = LucasKanadeTracker()
        self.name = self.backend.name

    def init(self, frame, box):
        self._make_backend()
        if self.name == "CSRT":
            x, y, w, h = box_xywh(box)
            result = self.backend.init(frame, (int(x), int(y), int(w), int(h)))
            # OpenCV versions differ: init may return None on success.
            return result is not False
        return bool(self.backend.init(frame, box))

    def update(self, frame):
        if self.name == "CSRT":
            ok, rect = self.backend.update(frame)
            if not ok:
                return False, None
            x, y, w, h = rect
            return True, clip_box((x, y, x + w, y + h), frame.shape)
        return self.backend.update(frame)


def run_detector(frame):
    global detector_calls, last_detection_time_ms
    global last_detection_count, last_same_class_count
    global detections_with_selected_class, detections_without_selected_class

    started = time.perf_counter()
    result = model.predict(
        source=frame,
        conf=CONFIDENCE_THRESHOLD,
        imgsz=IMAGE_SIZE,
        max_det=MAX_DETECTIONS,
        verbose=False,
        device=None,
    )[0]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    detector_calls += 1
    inference_ms_values.append(elapsed_ms)
    last_detection_time_ms = elapsed_ms

    found = []
    if result.boxes is not None:
        xyxy = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()
        for box, class_id, confidence in zip(xyxy, classes, confidences):
            x1, y1, x2, y2 = map(float, box.tolist())
            clipped = clip_box((x1, y1, x2, y2), frame.shape)
            if clipped is None:
                continue
            class_id = int(class_id)
            found.append({
                "class": class_id,
                "name": model.names[class_id],
                "confidence": float(confidence),
                "box": clipped,
                "center": box_center(clipped),
            })

    last_detection_count = len(found)
    if selected_class is not None:
        last_same_class_count = sum(d["class"] == selected_class for d in found)
        if last_same_class_count:
            detections_with_selected_class += 1
        else:
            detections_without_selected_class += 1
    else:
        last_same_class_count = 0
    return found


def detection_match_score(candidate, reference_box, reference_hist, frame, lost):
    candidate_hist = make_color_template(frame, candidate["box"])
    app = color_similarity(reference_hist, candidate_hist)
    iou = box_iou(reference_box, candidate["box"]) if reference_box else 0.0
    distance = center_distance(reference_box, candidate["box"]) if reference_box else 0.0
    if reference_box:
        rx1, ry1, rx2, ry2 = reference_box
        scale = max(60.0, math.hypot(rx2 - rx1, ry2 - ry1))
        proximity = math.exp(-distance / scale)
    else:
        proximity = 0.0

    if lost:
        score = 0.72 * app + 0.18 * proximity + 0.10 * candidate["confidence"]
    else:
        score = 0.50 * iou + 0.25 * proximity + 0.20 * app + 0.05 * candidate["confidence"]
    return score, app, iou, distance


def associate_detection(frame, detections, lost):
    """Match raw YOLO boxes to the current selected target, if plausible."""
    if selected_class is None or selected_box is None:
        return None
    candidates = []
    for detection in detections:
        if detection["class"] != selected_class:
            continue
        score, app, iou, distance = detection_match_score(
            detection, selected_box, selected_template, frame, lost
        )
        candidates.append((score, app, iou, distance, detection))
    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    best = candidates[0]
    second_score = candidates[1][0] if len(candidates) > 1 else 0.0
    score, app, iou, distance, detection = best

    if lost:
        # Reacquire only when appearance is credible; avoid snapping to a
        # different same-class object merely because it is the only detection.
        margin_ok = (score - second_score) >= REACQUIRE_MARGIN or score >= 0.80
        if app < MIN_REACQUIRE_APPEARANCE or detection["confidence"] < MIN_REACQUIRE_CONFIDENCE or not margin_ok:
            return None
    else:
        x1, y1, x2, y2 = selected_box
        max_distance = max(70.0, math.hypot(x2 - x1, y2 - y1) * MAX_TRACK_CENTER_DISTANCE_FACTOR)
        if iou < MIN_TRACK_IOU and distance > max_distance:
            return None
        if app < 0.12 and iou < 0.20:
            return None

    detection["appearance_score"] = app
    detection["association_score"] = score
    return detection


def reset_target():
    global selected_class, selected_name, selected_box, selected_template
    global sot, tracker_name, last_visible, loss_started, continuous_start
    global selected_id, longest_loss, longest_continuous
    if continuous_start is not None:
        longest_continuous = max(longest_continuous, time.perf_counter()-continuous_start)
    if loss_started is not None:
        longest_loss = max(longest_loss, time.perf_counter()-loss_started)
    selected_id = None
    selected_class = None
    selected_name = None
    selected_box = None
    selected_template = None
    sot = None
    tracker_name = "not initialized"
    last_visible = False
    loss_started = None
    continuous_start = None


class Scene:
    """Assign session IDs on existing detector passes. Never recycle a number."""
    def __init__(self):
        self.rows = {}
        self.serial = 0
        self.tick = 0

    def assign(self, frame, detections):
        self.tick += 1
        self.rows = {i: row for i, row in self.rows.items()
                     if self.tick - row[0] <= 12 or i == selected_id}
        pairs = []
        for j, d in enumerate(detections):
            d["hist"] = make_color_template(frame, d["box"])
            for i, (seen, old) in self.rows.items():
                if d["class"] != old["class"]:
                    continue
                box = old["box"]
                size = max(60, math.hypot(box[2]-box[0], box[3]-box[1]))
                dist = center_distance(box, d["box"]) / size
                overlap = box_iou(box, d["box"])
                app = color_similarity(old["hist"], d["hist"])
                gap = self.tick - seen
                if gap > 1 and app < .65:
                    continue
                if dist > 1.25 and (gap == 1 or app < .85):
                    continue
                if app < .55 and overlap < .2:
                    continue
                score = .45*overlap + .25*math.exp(-dist) + .30*app
                pairs.append((score, i, j))
        used, taken = set(), set()
        for score, i, j in sorted(pairs, reverse=True):
            if i in used or j in taken:
                continue
            if any(abs(score-s) < REACQUIRE_MARGIN and (k == i or n == j)
                   and (k, n) != (i, j) for s, k, n in pairs):
                continue
            used.add(i)
            taken.add(j)
            detections[j]["id"] = i
        for j, d in enumerate(detections):
            if j not in taken:
                self.serial += 1
                d["id"] = self.serial
            if d["id"] != selected_id:
                self.rows[d["id"]] = (self.tick, d)

    def confirm(self, d):
        self.rows[d["id"]] = (self.tick, d)


scene = Scene()


def mark_lost():
    global last_visible, tracking_losses, continuous_start, loss_started, longest_continuous
    if last_visible:
        now = time.perf_counter()
        tracking_losses += 1
        if continuous_start is not None:
            longest_continuous = max(longest_continuous, now - continuous_start)
        continuous_start = None
        loss_started = now
        last_visible = False
        hold()


def choose(frame, number):
    global selected_class, selected_name, selected_box, selected_template, selected_id
    global sot, tracker_name, last_visible, continuous_start, last_backend
    detection = next((d for d in current_detections if d["id"] == number), None)
    if detection is None:
        say(f"ID {number} is not visible.")
        return
    selected_id = number
    selected_class = detection["class"]
    selected_name = detection["name"]
    selected_box = detection["box"]
    selected_template = make_color_template(frame, selected_box)
    sot = SingleObjectTracker()
    initialized = sot.init(frame, selected_box)
    if not initialized:
        print("Tracker initialization failed: target has too little usable visual texture.")
        reset_target()
        return
    tracker_name = sot.name
    last_visible = True
    loss_started = None
    continuous_start = time.perf_counter()
    last_backend = tracker_name
    print(f"Selected ID {number} {selected_name}. Initialized {tracker_name} tracker.")


def update_tracker(frame):
    global selected_box, last_visible, loss_started, continuous_start
    global longest_continuous, longest_loss, tracker_update_failures
    global tracker_updates, tracking_losses, successful_reacquisitions

    if sot is None or selected_box is None:
        return None
    ok, new_box = sot.update(frame)
    tracker_updates += 1
    if not ok or new_box is None:
        tracker_update_failures += 1
        mark_lost()
        return None
    selected_box = new_box
    last_visible = True
    return new_box


def correct_or_reacquire(frame, detections):
    global selected_box, sot, tracker_name, selected_template
    global last_visible, loss_started, continuous_start, longest_continuous
    global longest_loss, successful_reacquisitions, tracker_corrections

    if selected_class is None or selected_box is None:
        return
    lost = not last_visible
    match = associate_detection(frame, detections, lost)
    if match is None or match["id"] != selected_id:
        mark_lost()
        return
    new_box = match["box"]
    new_tracker = SingleObjectTracker()
    if not new_tracker.init(frame, new_box):
        if lost:
            print("Reinitialization failed, remaining on hold.")
        return

    scene.confirm(match)
    # A matched raw detection is an authoritative correction/reinitialization.
    selected_box = new_box
    sot = new_tracker
    tracker_name = sot.name
    tracker_corrections += 1

    if lost and loss_started is not None:
        now = time.perf_counter()
        successful_reacquisitions += 1
        reacquisition_times.append(now - loss_started)
        longest_loss = max(longest_loss, now - loss_started)
        loss_started = None
        continuous_start = now
    last_visible = True

    # Slowly adapt the appearance reference only after a strong, spatially
    # consistent correction. Do not overwrite it during uncertain reacquisition.
    if not lost and match.get("appearance_score", 0.0) >= 0.68:
        fresh = make_color_template(frame, new_box)
        if fresh is not None and selected_template is not None:
            selected_template = 0.85 * selected_template + 0.15 * fresh
            cv2.normalize(selected_template, selected_template, alpha=1.0, norm_type=cv2.NORM_L1)


def draw_box(frame, box, color, label, thickness=2):
    x1, y1, x2, y2 = box_to_int(box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(
        frame, label, (x1, max(18, y1 - 7)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA
    )


def write_summary():
    elapsed = max(time.perf_counter() - start_time, 0.001)
    camera_fps = 1.0 / mean(camera_intervals) if camera_intervals else 0.0
    visible_rate = 100.0 * target_visible_frames / selected_frames if selected_frames else 0.0
    current_continuous = (
        time.perf_counter() - continuous_start
        if continuous_start is not None and last_visible else 0.0
    )
    longest = max(longest_continuous, current_continuous)
    current_loss = time.perf_counter() - loss_started if loss_started is not None else 0.0

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("SINGLE-OBJECT CAMERA TRACKING BENCHMARK\n")
        f.write("=======================================\n")
        f.write(f"Model: {MODEL_PATH}\n")
        f.write("Detection mode: YOLO predict() with session IDs\n")
        f.write(f"Single-object tracker backend: {last_backend}\n")
        f.write(f"Resolution: {WIDTH}x{HEIGHT}\n")
        f.write(f"Confidence threshold: {CONFIDENCE_THRESHOLD}\n")
        f.write(f"YOLO interval while tracking: every {DETECT_INTERVAL_TRACKING} frames\n")
        f.write(f"YOLO interval while lost: every {DETECT_INTERVAL_LOST} frames\n")
        f.write(f"Run duration: {elapsed:.2f} seconds\n")
        f.write(f"Frames processed: {frame_count}\n\n")

        f.write("VISION PERFORMANCE\n-------------------------\n")
        f.write(f"Recent processing FPS (last 60): {mean(processing_fps_window):.2f}\n")
        f.write(f"Average camera capture FPS: {camera_fps:.2f}\n")
        f.write(f"Average YOLO inference time: {mean(inference_ms_values):.2f} ms\n")
        f.write(f"95th percentile YOLO inference time: {percentile95(inference_ms_values):.2f} ms\n")
        f.write(f"Average process CPU usage: {mean(cpu_values):.1f}%\n")
        f.write(f"Average process RAM: {mean(ram_values):.1f} MB\n\n")

        f.write("TARGET TRACKING\n-------------------------\n")
        f.write(f"Frames with target selected: {selected_frames}\n")
        f.write(f"Frames target tracked: {target_visible_frames}\n")
        f.write(f"Target visible-frame rate: {visible_rate:.2f}%\n")
        f.write(f"Tracker update calls: {tracker_updates}\n")
        f.write(f"Tracker update failures: {tracker_update_failures}\n")
        f.write(f"Tracking loss events: {tracking_losses}\n")
        f.write(f"Lost frames: {lost_frames}\n")
        f.write(f"Longest continuous tracking: {longest:.2f} s\n")
        f.write(f"Longest ongoing/final loss: {max(longest_loss, current_loss):.2f} s\n")
        f.write(f"Successful reacquisitions: {successful_reacquisitions}\n")
        f.write(f"Average reacquisition time: {mean(reacquisition_times):.3f} s\n")
        f.write(f"Average target-center offset from image center: {mean(center_errors):.1f} px\n")
        f.write(f"YOLO detector calls: {detector_calls}\n")
        f.write(f"Detector calls with selected class present: {detections_with_selected_class}\n")
        f.write(f"Detector calls without selected class: {detections_without_selected_class}\n")
        f.write(f"Tracker corrections from YOLO: {tracker_corrections}\n")
        f.write("\nSERVO CONTROL\n-------------------------\n")
        f.write(f"Servos enabled: {ENABLE_SERVOS}\n")
        f.write(f"Servo commands sent: {servo_commands}\n")
        f.write(f"Yaw last command/read: {yaw_position}\n")
        f.write(f"Pitch last command/read: {pitch_position}\n")

    print(f"\nSaved benchmark folder: {os.path.abspath(run_dir)}")
    print(f"Summary: {os.path.abspath(summary_path)}")


def main():
    global model, camera, process, frame_count, last_capture_time
    global current_detections, latest_frame, last_detection_frame
    global selected_frames, target_visible_frames, lost_frames
    global last_visible, loss_started, longest_loss

    global CENTER_X, CENTER_Y, WIDTH, HEIGHT, start_time, reader
    from ultralytics import YOLO
    print(f"Loading {MODEL_PATH}...")
    model = YOLO(MODEL_PATH)
    process = psutil.Process(os.getpid())
    print("F12 STOP and exit | C hold | R center | Q quit | type ID then Enter | V list")
    pending = None
    typed = ""
    out = queue.Queue(maxsize=1)
    start_audio()
    cv2.namedWindow(WINDOW_NAME)
    reader = threading.Thread(target=grab_frames, args=(out,), daemon=True)
    reader.start()
    start_time = time.perf_counter()
    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow([
                "elapsed_s", "frame", "processing_fps", "camera_fps",
                "yolo_ran", "yolo_ms", "raw_detection_count",
                "same_class_detection_count", "target_selected", "target_visible",
                "tracker_backend", "target_x1", "target_y1", "target_x2", "target_y2",
                "target_center_x", "target_center_y", "center_offset_px",
                "tracker_update_failures", "tracker_corrections", "yaw_position", "pitch_position",
                "servo_commands", "cpu_percent", "ram_mb", "target_id"
            ])

            while True:
                frame_started = time.perf_counter()
                captured_at, frame = get_frame(out)
                if frame is None or stopped.is_set():
                    break
                h, w = frame.shape[:2]
                if not frame_count:
                    WIDTH, HEIGHT = w, h
                    CENTER_X, CENTER_Y = w//2, h//2
                    print(f"Actual image {w} x {h}")
                    connect_servos()
                elif (w, h) != (WIDTH, HEIGHT):
                    raise RuntimeError("Resolution changed mid-stream. Restart for new geometry.")
                while not commands.empty():
                    cmd = commands.get_nowait()
                    if cmd == "list":
                        say(". ".join(f"{d['name']}, ID {d['id']}" for d in current_detections)
                            or "No objects detected.")
                    else:
                        reset_target()
                        hold()
                        pause_motion.clear()
                        pending = cmd if isinstance(cmd, int) else None
                        if cmd == "center":
                            center_servos()
                        elif cmd == "stop":
                            say("Tracking stopped.")
                frame_count += 1
                if last_capture_time is not None:
                    camera_intervals.append(captured_at - last_capture_time)
                last_capture_time = captured_at
                # Update the selected-object tracker every camera frame.
                tracked_box = update_tracker(frame) if selected_class is not None and last_visible else None

                # Poll raw YOLO detections at a lower rate while tracking and
                # faster when lost. Idle detections remain frequent enough for selection.
                if selected_class is None:
                    interval = DETECT_INTERVAL_IDLE
                elif last_visible:
                    interval = DETECT_INTERVAL_TRACKING
                else:
                    interval = DETECT_INTERVAL_LOST
                yolo_ran = (frame_count - last_detection_frame) >= interval
                if yolo_ran:
                    current_detections = run_detector(frame)
                    last_detection_frame = frame_count
                    scene.assign(frame, current_detections)
                    if pending is not None:
                        choose(frame, pending)
                        pending = None
                        tracked_box = selected_box if last_visible else None
                    elif selected_class is not None:
                        correct_or_reacquire(frame, current_detections)
                        tracked_box = selected_box if last_visible else None

                visible = selected_class is not None and last_visible and tracked_box is not None
                if selected_class is not None:
                    selected_frames += 1
                    if visible:
                        target_visible_frames += 1
                    else:
                        lost_frames += 1
                        if loss_started is not None:
                            longest_loss = max(longest_loss, time.perf_counter() - loss_started)

                # Render YOLO boxes (green) as selection/reacquisition cues.
                if SHOW_DETECTIONS:
                    for detection in current_detections:
                        if visible and detection["id"] == selected_id:
                            continue
                        draw_box(
                            frame, detection["box"], (0, 180, 0),
                            f"#{detection['id']} {detection['name']} {detection['confidence']:.2f}", 1
                        )

                center_offset = 0.0
                if visible:
                    cx, cy = box_center(tracked_box)
                    dx, dy = cx - CENTER_X, cy - CENTER_Y
                    center_offset = math.hypot(dx, dy)
                    center_errors.append(center_offset)
                    update_servo_control(tracked_box)
                    draw_box(frame, tracked_box, (0, 255, 255), f"TARGET #{selected_id}: {selected_name} [{tracker_name}]")
                    cv2.circle(frame, (int(cx), int(cy)), 4, (0, 0, 255), -1)
                    status = "TRACKING"
                    status_color = (0, 255, 0)
                elif selected_class is not None:
                    status = "TARGET LOST - REACQUIRING"
                    status_color = (0, 165, 255)
                else:
                    status = "WAITING FOR COMMAND"
                    status_color = (255, 255, 255)

                cv2.drawMarker(frame, (CENTER_X, CENTER_Y), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
                elapsed = time.perf_counter() - start_time
                processing_fps = 1.0 / max(time.perf_counter() - frame_started, 1e-6)
                processing_fps_window.append(processing_fps)
                cpu = process.cpu_percent(interval=None)
                ram_mb = process.memory_info().rss / (1024 * 1024)
                cpu_values.append(cpu)
                ram_values.append(ram_mb)
                camera_fps = 1.0 / mean(camera_intervals[-30:]) if camera_intervals else 0.0

                cv2.putText(frame, status + f" | F12 STOP | {typed}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_color, 2, cv2.LINE_AA)
                cv2.putText(frame, f"FPS {mean(processing_fps_window):.1f} | Camera {camera_fps:.1f} | YOLO {last_detection_time_ms:.1f} ms", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, f"Backend: {tracker_name} | Detections: {len(current_detections)}", (10, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                if selected_class is not None:
                    cv2.putText(frame, f"Target visibility: {100.0 * target_visible_frames / max(1, selected_frames):.1f}%", (10, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                servo_text = (
                    f"Servo yaw: {yaw_position} | pitch: {pitch_position} | commands: {servo_commands}"
                    if ENABLE_SERVOS else "Servos disabled"
                )
                cv2.putText(frame, servo_text, (10, 119), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

                box_values = list(tracked_box) if visible else ["", "", "", ""]
                cx_value, cy_value = box_center(tracked_box) if visible else ("", "")
                writer.writerow([
                    f"{elapsed:.3f}", frame_count, f"{mean(processing_fps_window):.2f}",
                    f"{camera_fps:.2f}", int(yolo_ran), f"{last_detection_time_ms:.2f}" if yolo_ran else "",
                    last_detection_count, last_same_class_count, int(selected_class is not None),
                    int(visible), tracker_name, *box_values,
                    f"{cx_value:.1f}" if visible else "", f"{cy_value:.1f}" if visible else "",
                    f"{center_offset:.1f}" if visible else "", tracker_update_failures,
                    tracker_corrections, yaw_position, pitch_position, servo_commands,
                    f"{cpu:.1f}", f"{ram_mb:.1f}", selected_id
                ])
                csv_file.flush()

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27, 32) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("c"):
                    commands.put("stop")
                elif key == ord("r"):
                    commands.put("center")
                elif key == ord("v"):
                    commands.put("list")
                elif 48 <= key <= 57:
                    typed = (typed + chr(key))[-8:]
                elif key == 8:
                    typed = typed[:-1]
                elif key == 13 and typed:
                    commands.put(int(typed))
                    typed = ""
    finally:
        stopped.set()


reader = None


def cleanup():
    global bus
    stopped.set()
    shutdown.set()
    try:
        hold()
    except Exception as exc:
        print("Exit hold failed:", exc)
    with port_lock:
        if bus is not None:
            try:
                bus.close()
            except Exception as exc:
                print("Port close failed:", exc)
            bus = None
    for child in children:
        try:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=1)
        except Exception as exc:
            print("Audio shutdown:", exc)
    for thread in voice_threads:
        thread.join()  # Let any in-flight native inference return before unloading.
    if reader is not None:
        reader.join(timeout=1)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="No serial access or movement")
    parser.add_argument("--no-voice", action="store_true", help="Keyboard only")
    parser.add_argument("--check", action="store_true", help="Check imports and SDK without opening port")
    args = parser.parse_args()
    ENABLE_SERVOS = not args.dry_run
    voice_enabled = not args.no_voice
    if ENABLE_SERVOS or args.check:
        from hiwonder import HiwonderBus, Servo, sync_move
    if args.check:
        import serial, torch, torchvision, ultralytics, faster_whisper, sounddevice
        print(sys.version)
        for module in (serial, torch, torchvision, ultralytics, cv2, psutil, np, faster_whisper, sounddevice):
            print(module.__name__, module.__version__)
        sdk_check()
        sys.exit(0)
    os.makedirs(run_dir, exist_ok=False)
    if sys.platform != "win32":
        sys.exit("This script requires Windows for the STOP key and speech.")
    try:
        launch(watch_key)
        main()
    except KeyboardInterrupt:
        print("Interrupted.")
    except Exception as exc:
        emergency(str(exc))
        raise
    finally:
        try:
            cleanup()
        finally:
            write_summary()