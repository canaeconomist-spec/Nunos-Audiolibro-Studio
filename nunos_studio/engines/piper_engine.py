"""Motor Opcional Latinoamericano: Piper ONNX nativo (es_MX-claude-high, es_MX-ald-medium).

- Modelos de voz con licencias 100 % comerciales:
  * es_MX-claude-high: Apache 2.0
  * es_MX-ald-medium: Unlicense
- Descarga automática bajo demanda en caché temporal de Colab (0 espacio local en PC).
- Compatible con piper-tts 1.3+ / 1.9+ (synthesize_wav + SynthesisConfig) y versiones anteriores.
"""

from __future__ import annotations

import io
import urllib.request
import wave
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from ..config import LOCAL_PIPER_DIR, PACING_PROFILES, PIPER_VOICES, VoiceSpec


def ensure_piper_voice_files(voice_id: str) -> Path:
    """Descarga los archivos .onnx y .onnx.json de la voz Piper si aún no están en caché."""
    if voice_id not in PIPER_VOICES:
        voice_id = "es_MX-claude-high"

    info = PIPER_VOICES[voice_id]
    LOCAL_PIPER_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = LOCAL_PIPER_DIR / f"{voice_id}.onnx"
    json_path = LOCAL_PIPER_DIR / f"{voice_id}.onnx.json"

    for url, dest in ((info["onnx_url"], onnx_path), (info["json_url"], json_path)):
        if not dest.exists() or dest.stat().st_size < 100:
            tmp = dest.with_suffix(dest.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)

    return onnx_path


class PiperEngine:
    """Envoltorio ligero ONNX para Piper TTS en español latinoamericano."""

    def __init__(self) -> None:
        self._loaded_voices: Dict[str, object] = {}

    def _get_voice(self, voice_id: str):
        from piper import PiperVoice

        if voice_id not in PIPER_VOICES:
            voice_id = "es_MX-claude-high"
        if voice_id not in self._loaded_voices:
            onnx_path = ensure_piper_voice_files(voice_id)
            self._loaded_voices[voice_id] = PiperVoice.load(str(onnx_path))
        return self._loaded_voices[voice_id]

    def synthesize(
        self,
        text: str,
        voice: VoiceSpec,
        profile_key: str = "intimo",
    ) -> Tuple[np.ndarray, int]:
        """Sintetiza texto en español mexicano/latinoamericano y devuelve float32 mono."""
        text = text.strip()
        if not text:
            return np.zeros(1102, dtype=np.float32), 22050

        piper_voice = self._get_voice(voice.voice_id)
        profile = PACING_PROFILES.get(profile_key, PACING_PROFILES["intimo"])
        speed_mult = max(0.7, min(1.4, float(voice.speed_multiplier or 1.0)))
        length_scale = max(0.7, min(1.45, profile.piper_length_scale / speed_mult))

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            if hasattr(piper_voice, "synthesize_wav"):
                # API actual de piper-tts >= 1.3 (1.9.0)
                try:
                    from piper.config import SynthesisConfig

                    syn_cfg = SynthesisConfig(
                        volume=1.0,
                        length_scale=length_scale,
                        noise_scale=0.667,
                        noise_w_scale=0.8,
                        normalize_audio=True,
                    )
                    piper_voice.synthesize_wav(text, wav_file, syn_config=syn_cfg)
                except Exception:
                    piper_voice.synthesize_wav(text, wav_file)
            else:
                # Respaldo para versiones legacy de piper-tts
                piper_voice.synthesize(text, wav_file, length_scale=length_scale)

        buf.seek(0)
        with wave.open(buf, "rb") as wav_in:
            sr = wav_in.getframerate()
            frames = wav_in.readframes(wav_in.getnframes())
            pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            if wav_in.getnchannels() > 1:
                pcm = pcm.reshape(-1, wav_in.getnchannels()).mean(axis=1)

        return pcm.astype(np.float32), int(sr)

    def unload(self) -> None:
        self._loaded_voices.clear()
