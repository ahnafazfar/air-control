"""
Offline Low-Latency Voice Command Engine for Air Control.

Uses Vosk constrained grammar recognition (`vosk-model-small-en-us-0.15`) + `sounddevice`
so voice commands work 100% offline with ~150-250ms latency and near-zero false triggers.
"""

import json
import os
import queue
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PyQt5 import QtCore

try:
    import sounddevice as sd
except Exception:
    sd = None

try:
    from vosk import KaldiRecognizer, Model as VoskModel, SetLogLevel as _vosk_set_log
    _vosk_set_log(-1)
except Exception:
    KaldiRecognizer = None
    VoskModel = None


MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
VOSK_MODEL_DIR = os.path.join(MODELS_DIR, "vosk-model-small-en-us-0.15")

# Phrase -> (action_id, human_label)
VOICE_COMMAND_MAP: Dict[str, Tuple[str, str]] = {
    "left click": ("left_click", "Left Click"),
    "click": ("left_click", "Left Click"),
    "left": ("left_click", "Left Click"),
    "select": ("left_click", "Left Click"),
    "tap": ("left_click", "Left Click"),
    "right click": ("right_click", "Right Click"),
    "right": ("right_click", "Right Click"),
    "menu": ("right_click", "Right Click"),
    "double click": ("double_click", "Double Click"),
    "double": ("double_click", "Double Click"),
    "open": ("double_click", "Double Click"),
    "middle click": ("middle_click", "Middle Click"),
    "middle": ("middle_click", "Middle Click"),
    "drag": ("drag_start", "Hold / Drag"),
    "hold": ("drag_start", "Hold / Drag"),
    "grab": ("drag_start", "Hold / Drag"),
    "drop": ("drag_end", "Release Drop"),
    "release": ("drag_end", "Release Drop"),
    "let go": ("drag_end", "Release Drop"),
    "scroll up": ("scroll_up", "Scroll Up"),
    "page up": ("scroll_up", "Scroll Up"),
    "scroll down": ("scroll_down", "Scroll Down"),
    "page down": ("scroll_down", "Scroll Down"),
    "calibrate": ("calibrate", "Calibrate Center"),
    "center": ("calibrate", "Calibrate Center"),
    "recenter": ("calibrate", "Calibrate Center"),
    "resume": ("mouse_on", "Mouse Control On"),
    "mouse on": ("mouse_on", "Mouse Control On"),
    "enable mouse": ("mouse_on", "Mouse Control On"),
    "pause": ("mouse_off", "Mouse Control Paused"),
    "stop": ("mouse_off", "Mouse Control Paused"),
    "mouse off": ("mouse_off", "Mouse Control Paused"),
    "copy": ("copy", "Copy (Ctrl+C)"),
    "paste": ("paste", "Paste (Ctrl+V)"),
    "go back": ("back", "Back (Alt+Left)"),
}

# Prefixes that may continue into a 2-word phrase — wait briefly before falling back to 1-word match
_MULTI_WORD_PREFIXES = {
    "left",
    "right",
    "double",
    "middle",
    "scroll",
    "page",
    "mouse",
    "enable",
    "let",
    "go",
}

# Constrained Vosk grammar list: strictly our command phrases + "[unk]" catch-all
VOSK_GRAMMAR: List[str] = sorted(set(VOICE_COMMAND_MAP.keys())) + ["[unk]"]

# Short reference summary for tooltips / UI hints
VOICE_COMMANDS_HINT = (
    'Say: "click" / "left click" • "right click" • "double click" • "middle click" • '
    '"drag" / "drop" • "scroll up" / "scroll down" • "calibrate" • "pause" / "resume" • '
    '"copy" / "paste" / "go back"'
)

# Structured command reference for the viewport Voice Commands context menu
VOICE_COMMAND_GROUPS = [
    (
        "MOUSE CLICKS",
        [
            ("Left Click", '"click", "left", "select"', ("left_click",)),
            ("Right Click", '"right", "menu"', ("right_click",)),
            ("Double Click", '"double", "open"', ("double_click",)),
            ("Middle Click", '"middle"', ("middle_click",)),
        ],
    ),
    (
        "DRAG & SCROLL",
        [
            ("Hold / Drag", '"drag", "hold", "grab"', ("drag_start",)),
            ("Release", '"drop", "release"', ("drag_end",)),
            ("Scroll", '"scroll up" / "down"', ("scroll_up", "scroll_down")),
        ],
    ),
    (
        "CONTROL & SHORTCUTS",
        [
            ("Calibrate", '"calibrate", "center"', ("calibrate",)),
            ("Mouse On / Off", '"resume" / "pause"', ("mouse_on", "mouse_off")),
            ("Clipboard", '"copy", "paste"', ("copy", "paste")),
            ("Navigate", '"go back"', ("back",)),
        ],
    ),
]


def parse_voice_phrase(text: str, is_final: bool = False) -> Optional[Tuple[str, str, str]]:
    """
    Match a recognized Vosk phrase against `VOICE_COMMAND_MAP`.

    Returns `(action_id, label, matched_phrase)` or `None`.
    For partial transcripts, defers ambiguous single-word prefixes (`"left"`, `"right"`, `"double"`, etc.)
    until either the 2nd word arrives or `is_final=True`.
    """
    cleaned = " ".join(w for w in str(text).lower().strip().split() if w != "[unk]")
    if not cleaned:
        return None

    # Exact multi-word match always fires immediately (even on partial!)
    if cleaned in VOICE_COMMAND_MAP:
        if not is_final and cleaned in _MULTI_WORD_PREFIXES:
            return None
        action_id, label = VOICE_COMMAND_MAP[cleaned]
        return action_id, label, cleaned

    # Check longest matching suffix (e.g., if user hesitated before saying "right click")
    words = cleaned.split()
    if len(words) >= 2:
        tail2 = f"{words[-2]} {words[-1]}"
        if tail2 in VOICE_COMMAND_MAP:
            action_id, label = VOICE_COMMAND_MAP[tail2]
            return action_id, label, tail2

    last = words[-1]
    if last in VOICE_COMMAND_MAP:
        if not is_final and last in _MULTI_WORD_PREFIXES:
            return None
        action_id, label = VOICE_COMMAND_MAP[last]
        return action_id, label, last

    return None


def _resample_int16_mono(samples: np.ndarray, src_rate: int, dst_rate: int = 16000) -> bytes:
    """Fast linear resampling of int16 mono PCM to 16 kHz bytes for Vosk."""
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.int16, copy=False).tobytes()
    n_out = max(1, int(round(samples.size * (dst_rate / float(src_rate)))))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    resampled = np.interp(x_new, x_old, samples.astype(np.float32))
    return np.clip(np.round(resampled), -32768, 32767).astype(np.int16).tobytes()


class VoiceCommandEngine(QtCore.QThread):
    """Background offline microphone listener emitting Air Control voice commands."""

    command_detected = QtCore.pyqtSignal(str, str, str)  # (action_id, label, spoken_phrase)
    status_changed = QtCore.pyqtSignal(str, str)         # ("listening"|"stopped"|"error", message)
    level_changed = QtCore.pyqtSignal(float)             # normalized mic RMS level [0..1]

    def __init__(self, model_dir: str = VOSK_MODEL_DIR, device_index: Optional[int] = None, parent=None):
        super().__init__(parent)
        self.model_dir = model_dir
        self._device_index = device_index
        self._running = False
        self._lock = threading.Lock()
        self._model = None
        self._last_action_time: Dict[str, float] = {}
        self._pending_prefix_phrase: Optional[str] = None
        self._pending_prefix_since: float = 0.0
        self._last_level_emit = 0.0

    def is_available(self) -> Tuple[bool, str]:
        if sd is None:
            return False, "sounddevice not installed (pip install sounddevice)"
        if VoskModel is None or KaldiRecognizer is None:
            return False, "vosk not installed (pip install vosk)"
        if not os.path.isdir(self.model_dir):
            return False, "Voice model missing — run: python download_models.py"
        return True, "Ready"

    def stop_listening(self):
        with self._lock:
            self._running = False
        self.wait(2500)

    def _emit_if_ready(self, action_id: str, label: str, phrase: str, now: float) -> bool:
        cooldown = 0.75 if action_id in ("calibrate", "mouse_on", "mouse_off") else 0.36
        last_t = self._last_action_time.get(action_id, 0.0)
        if (now - last_t) < cooldown:
            return False
        self._last_action_time[action_id] = now
        self.command_detected.emit(action_id, label, phrase)
        return True

    def _open_input_stream(self, audio_q: "queue.Queue[np.ndarray]"):
        """Try opening 16 kHz mono stream first; fallback to device default sample rate with resampling."""
        target_rates = [16000]
        try:
            dev = sd.query_devices(self._device_index, "input")
            native_sr = int(round(float(dev.get("default_samplerate", 44100))))
            if native_sr not in target_rates:
                target_rates.append(native_sr)
        except Exception:
            target_rates.extend([44100, 48000])

        last_err = None
        for sr in target_rates:
            blocksize = max(512, int(sr * 0.06))  # ~60 ms frames for snappy latency

            def _cb(indata, frames, time_info, status):
                if frames > 0:
                    audio_q.put(bytes(indata))

            try:
                stream = sd.RawInputStream(
                    samplerate=sr,
                    blocksize=blocksize,
                    device=self._device_index,
                    dtype="int16",
                    channels=1,
                    callback=_cb,
                )
                return stream, sr
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Could not open microphone: {last_err}")

    def run(self):
        ok, msg = self.is_available()
        if not ok:
            self.status_changed.emit("error", msg)
            return

        try:
            if self._model is None:
                self._model = VoskModel(self.model_dir)
            recognizer = KaldiRecognizer(self._model, 16000, json.dumps(VOSK_GRAMMAR))
            recognizer.SetWords(False)
        except Exception as exc:
            self.status_changed.emit("error", f"Voice engine init failed: {exc}")
            return

        audio_q: "queue.Queue[bytes]" = queue.Queue(maxsize=48)
        try:
            stream, sample_rate = self._open_input_stream(audio_q)
        except Exception as exc:
            self.status_changed.emit("error", str(exc))
            return

        with self._lock:
            self._running = True
        self._pending_prefix_phrase = None
        self._pending_prefix_since = 0.0
        self.status_changed.emit("listening", f"Voice Ready ({sample_rate // 1000} kHz offline)")

        try:
            with stream:
                while True:
                    with self._lock:
                        if not self._running:
                            break
                    try:
                        raw = audio_q.get(timeout=0.08)
                    except queue.Empty:
                        # Flush deferred single-word prefix ("left", "right", "double") if user paused >220ms
                        now = time.monotonic()
                        if self._pending_prefix_phrase and (now - self._pending_prefix_since) >= 0.22:
                            m = parse_voice_phrase(self._pending_prefix_phrase, is_final=True)
                            self._pending_prefix_phrase = None
                            if m is not None:
                                self._emit_if_ready(m[0], m[1], m[2], now)
                                recognizer.Reset()
                        continue

                    now = time.monotonic()
                    samples = np.frombuffer(raw, dtype=np.int16)
                    if samples.size > 0 and (now - self._last_level_emit) >= 0.08:
                        rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) / 32768.0
                        level = max(0.0, min(1.0, rms * 6.5))
                        self.level_changed.emit(level)
                        self._last_level_emit = now

                    pcm16 = _resample_int16_mono(samples, sample_rate, 16000)

                    if recognizer.AcceptWaveform(pcm16):
                        res = json.loads(recognizer.Result() or "{}")
                        text = res.get("text", "")
                        self._pending_prefix_phrase = None
                        matched = parse_voice_phrase(text, is_final=True)
                        if matched is not None:
                            self._emit_if_ready(matched[0], matched[1], matched[2], now)
                    else:
                        part = json.loads(recognizer.PartialResult() or "{}")
                        ptext = part.get("partial", "").strip()
                        if not ptext:
                            continue
                        cleaned = " ".join(w for w in ptext.lower().split() if w != "[unk]")
                        if not cleaned:
                            continue

                        matched = parse_voice_phrase(cleaned, is_final=False)
                        if matched is not None:
                            self._pending_prefix_phrase = None
                            if self._emit_if_ready(matched[0], matched[1], matched[2], now):
                                recognizer.Reset()
                        elif cleaned in _MULTI_WORD_PREFIXES and cleaned in VOICE_COMMAND_MAP:
                            if self._pending_prefix_phrase != cleaned:
                                self._pending_prefix_phrase = cleaned
                                self._pending_prefix_since = now
                            elif (now - self._pending_prefix_since) >= 0.24:
                                m2 = parse_voice_phrase(cleaned, is_final=True)
                                self._pending_prefix_phrase = None
                                if m2 is not None and self._emit_if_ready(m2[0], m2[1], m2[2], now):
                                    recognizer.Reset()
        except Exception as exc:
            self.status_changed.emit("error", f"Voice stream error: {exc}")
        finally:
            with self._lock:
                self._running = False
            self.level_changed.emit(0.0)
            self.status_changed.emit("stopped", "Voice Off")
