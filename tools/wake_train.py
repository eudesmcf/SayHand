"""Interactive wake-word trainer: record your voice saying 'sayhand' 6 times."""

from __future__ import annotations

import wave
import numpy as np
import sounddevice as sd

from wake_features import SAMPLE_RATE, SAMPLES_DIR, extract_features, trim_silence

NUM_SAMPLES = 6
RECORD_SECONDS = 2.0


def save_wav(path, audio: np.ndarray) -> None:
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(SAMPLES_DIR.glob("sample_*.npy"))
    print("==============================================")
    print("   Treinamento de Wake Word - SayHand")
    print("==============================================")
    print(f"Pasta das amostras: {SAMPLES_DIR}")
    if existing:
        ans = input(f"Já existem {len(existing)} amostras. Deseja substituir? (s/N): ").strip().lower()
        if ans == "s":
            for f in SAMPLES_DIR.glob("sample_*"):
                f.unlink()
        else:
            print("Mantendo amostras existentes e adicionando novas...")

    start_idx = len(list(SAMPLES_DIR.glob("sample_*.npy"))) + 1
    recorded = 0
    while recorded < NUM_SAMPLES:
        input(f"\n[{recorded + 1}/{NUM_SAMPLES}] Pressione ENTER e fale 'sayhand' claramente...")
        print("  Gravando (2s)...", flush=True)
        audio = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        sd.wait()
        trimmed = trim_silence(audio.flatten())
        dur = len(trimmed) / SAMPLE_RATE
        if dur < 0.25:
            print(f"  Audio muito curto/baixo ({dur:.2f}s). Tente falar mais perto do microfone.")
            continue
        feats = extract_features(trimmed)
        idx = start_idx + recorded
        np.save(SAMPLES_DIR / f"sample_{idx:02d}.npy", feats)
        save_wav(SAMPLES_DIR / f"sample_{idx:02d}.wav", trimmed)
        print(f"  Salvo sample_{idx:02d} ({dur:.2f}s, {len(feats)} frames)")
        recorded += 1

    print("\nTreinamento concluido! Agora voce pode rodar o modo de escuta passiva (wake_listener.py).")


if __name__ == "__main__":
    main()
