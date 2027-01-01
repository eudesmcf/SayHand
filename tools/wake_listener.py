"""Passive wake-word listener for SayHand using personalized voice templates."""

from __future__ import annotations

import argparse
import ctypes
import io
import json
import time
import urllib.request
import wave
import winsound
from collections import deque

import numpy as np
import sounddevice as sd

from wake_features import SAMPLE_RATE, SAMPLES_DIR, dtw_distance, extract_features, trim_silence

VK_F8 = 0x77
KEYEVENTF_KEYUP = 0x0002
SAYHAND_WAKE_MAGIC = 0x53415948
WHISPER_URL = "http://127.0.0.1:8787/v1/audio/transcriptions"
WAKE_ALIASES = ("sayhand", "say hand", "sei hand", "seihand", "say end", "ceihand")


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("union", _INPUT_UNION)]


def press_f8(down: bool) -> None:
    flags = 0 if down else KEYEVENTF_KEYUP
    scan = ctypes.windll.user32.MapVirtualKeyW(VK_F8, 0)
    inp = _INPUT(
        type=1,  # INPUT_KEYBOARD
        union=_INPUT_UNION(
            ki=_KEYBDINPUT(wVk=VK_F8, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=SAYHAND_WAKE_MAGIC)
        ),
    )
    sent = ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
    if sent != 1:
        print(f"[wake_listener] SendInput failed (sent={sent}, size={ctypes.sizeof(_INPUT)})", flush=True)


def verify_whisper(audio: np.ndarray) -> bool:
    """Optional fast check against local_whisper.py if it is running."""
    buf = io.BytesIO()
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    boundary = "----wakeverify"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-base\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\npt\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"wake.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
    ).encode() + buf.getvalue() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        WHISPER_URL,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            text = json.loads(resp.read().decode()).get("text", "").lower()
            print(f"  [whisper verify] -> {text!r}", flush=True)
            return any(alias in text for alias in WAKE_ALIASES) or "hand" in text
    except Exception:
        # If local_whisper isn't reachable, trust the personalized voice DTW match
        return True


def load_templates() -> list[np.ndarray]:
    files = sorted(SAMPLES_DIR.glob("sample_*.npy"))
    return [np.load(f) for f in files]


def main() -> None:
    parser = argparse.ArgumentParser(description="SayHand passive wake-word listener")
    parser.add_argument("--threshold", type=float, default=0.32, help="DTW distance threshold (lower = stricter)")
    parser.add_argument("--verify-whisper", action="store_true", help="Confirm wake word via local_whisper.py")
    parser.add_argument("--energy", type=float, default=0.018, help="RMS speech start threshold")
    args = parser.parse_args()

    templates = load_templates()
    if not templates:
        print(f"Nenhuma amostra encontrada em {SAMPLES_DIR}.")
        print("Rode primeiro: uv run --with sounddevice --with numpy --with scipy python tools\\wake_train.py")
        return

    print(f"[wake_listener] {len(templates)} amostras da sua voz carregadas (threshold={args.threshold}).")
    print("[wake_listener] Escuta passiva ativa! Diga 'sayhand' seguido do seu comando...")

    chunk_samples = int(0.05 * SAMPLE_RATE)  # 50 ms
    pre_roll: deque[np.ndarray] = deque(maxlen=6)  # 300 ms
    speaking = False
    voiced_chunks: list[np.ndarray] = []
    silence_chunks = 0
    cooldown_until = 0.0

    # State when F8 is held down for SayHand command capture
    capturing_command = False
    cmd_start = 0.0
    cmd_silence = 0

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=chunk_samples) as stream:
        while True:
            data, _ = stream.read(chunk_samples)
            chunk = data[:, 0].copy()
            rms = float(np.sqrt(np.mean(chunk * chunk)))
            now = time.monotonic()

            if capturing_command:
                if rms >= args.energy:
                    cmd_silence = 0
                else:
                    cmd_silence += 1
                # Release F8 after 1.1s of silence (min 1.5s hold) or 15s max
                elapsed = now - cmd_start
                if (elapsed >= 1.5 and cmd_silence >= 22) or elapsed >= 15.0:
                    press_f8(False)
                    capturing_command = False
                    cooldown_until = time.monotonic() + 1.2
                    print("[wake_listener] Comando enviado! Voltando para escuta passiva...", flush=True)
                continue

            if now < cooldown_until:
                pre_roll.append(chunk)
                continue

            if not speaking:
                pre_roll.append(chunk)
                if rms >= args.energy:
                    speaking = True
                    voiced_chunks = list(pre_roll) + [chunk]
                    silence_chunks = 0
            else:
                voiced_chunks.append(chunk)
                if rms >= args.energy * 0.7:
                    silence_chunks = 0
                else:
                    silence_chunks += 1

                dur_s = len(voiced_chunks) * 0.05
                # End of wake-word burst (~250ms silence) or max 1.8s
                if silence_chunks >= 5 or dur_s >= 1.8:
                    speaking = False
                    audio = trim_silence(np.concatenate(voiced_chunks))
                    voiced_chunks = []
                    if 0.25 <= len(audio) / SAMPLE_RATE <= 1.8:
                        feats = extract_features(audio)
                        best = min(dtw_distance(feats, tpl) for tpl in templates)
                        if best <= args.threshold:
                            if not args.verify_whisper or verify_whisper(audio):
                                print(f"[wake_listener] 'sayhand' detectado! (dist={best:.3f}) -> Ativando F8...", flush=True)
                                winsound.Beep(880, 90)
                                press_f8(True)
                                capturing_command = True
                                cmd_start = time.monotonic()
                                cmd_silence = 0
                                continue
                        elif best <= args.threshold + 0.08:
                            print(f"  [quase] dist={best:.3f} (acima de {args.threshold})", flush=True)


if __name__ == "__main__":
    main()
