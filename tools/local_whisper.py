"""Local OpenAI-compatible speech-to-text server for SayHand using faster-whisper."""

from __future__ import annotations

import io
import os
import sys
import wave
from contextlib import asynccontextmanager

for _p in sys.path:
    _nv = os.path.join(_p, "nvidia")
    if os.path.isdir(_nv):
        for _sub in os.listdir(_nv):
            _b = os.path.join(_nv, _sub, "bin")
            if os.path.isdir(_b):
                os.add_dll_directory(_b)
                os.environ["PATH"] = _b + os.pathsep + os.environ.get("PATH", "")

import ctranslate2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel

MODEL_SIZE = os.environ.get("SAYHAND_WHISPER_MODEL", "base")
DEFAULT_LANG = os.environ.get("SAYHAND_WHISPER_LANG", "pt")
HAS_CUDA = ctranslate2.get_cuda_device_count() > 0
DEVICE = os.environ.get("SAYHAND_WHISPER_DEVICE", "cuda" if HAS_CUDA else "cpu")
COMPUTE_TYPE = os.environ.get("SAYHAND_WHISPER_COMPUTE", "float16" if DEVICE == "cuda" else "int8")
PORT = int(os.environ.get("SAYHAND_WHISPER_PORT", "8787"))

_model: WhisperModel | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _model
    print(f"[local_whisper] Loading faster-whisper '{MODEL_SIZE}' ({DEVICE}/{COMPUTE_TYPE})...")
    _model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    print(f"[local_whisper] Ready on http://127.0.0.1:{PORT}/v1")
    yield


app = FastAPI(title="SayHand Local Whisper", lifespan=lifespan)


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": f"whisper-{MODEL_SIZE}", "object": "model", "owned_by": "local"}],
    }


def _decode_wav_16k(raw: bytes) -> np.ndarray:
    """Decode PCM WAV bytes directly to 16 kHz float32 mono without PyAV."""
    with wave.open(io.BytesIO(raw), "rb") as wf:
        channels = wf.getnchannels()
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != 16000 and len(audio) > 0:
        target_len = int(round(len(audio) * 16000 / rate))
        audio = np.interp(
            np.linspace(0, len(audio) - 1, target_len),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)
    return audio


from pathlib import Path

TERMS_FILE = Path.home() / ".sayhand" / "learned_terms.txt"
DEFAULT_TERMS = "Windows Explorer, explorer, SayHand, Antigravity, VS Code, bloco de notas"


def _load_initial_prompt() -> str:
    if not TERMS_FILE.exists():
        TERMS_FILE.parent.mkdir(parents=True, exist_ok=True)
        TERMS_FILE.write_text(DEFAULT_TERMS, encoding="utf-8")
    return TERMS_FILE.read_text(encoding="utf-8").strip() or DEFAULT_TERMS


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form(default="whisper-small"),
    language: str | None = Form(default=None),
):
    assert _model is not None
    raw = await file.read()
    audio = _decode_wav_16k(raw)
    lang = (language or DEFAULT_LANG).split("-")[0].strip().lower() or "pt"
    segments, _info = _model.transcribe(
        audio,
        language=lang,
        initial_prompt=_load_initial_prompt(),
        vad_filter=False,
        condition_on_previous_text=False,
        without_timestamps=True,
        beam_size=1,
    )
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return JSONResponse({"text": text})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
