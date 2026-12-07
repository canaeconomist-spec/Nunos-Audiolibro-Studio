"""Motor Principal: Chatterbox Multilingual (MIT) para GPU NVIDIA T4.

- Licencia 100 % comercial (MIT).
- Soporte nativo de español (language_id="es").
- Clonación zero-shot con muestra limpia de 15-30 s (con caché de embeddings).
- Controles de expresividad (exaggeration), fidelidad prosódica (cfg_weight) y temperatura.
- Checkpoint predeterminado: v3 (t3_mtl23ls_v3.safetensors), con opción v2.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from ..config import LOCAL_CACHE_DIR, VoiceSpec


def _prepare_reference_wav(src_path: str) -> str:
    """Normaliza cualquier audio de referencia (.mp3/.m4a/.wav/.flac) a WAV 24kHz mono limpio."""
    src = Path(src_path)
    if not src.exists():
        raise FileNotFoundError(f"No se encontró el audio de referencia: {src}")

    cache_dir = LOCAL_CACHE_DIR / "prepared_refs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stat = src.stat()
    key = hashlib.md5(f"{src.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:12]
    out_wav = cache_dir / f"{src.stem}_{key}.wav"
    if out_wav.exists() and out_wav.stat().st_size > 1000:
        return str(out_wav)

    # Convertir a WAV 24kHz mono, recortar silencios extremos y limitar a 32 s óptimos
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-t",
        "32",
        "-ac",
        "1",
        "-ar",
        "24000",
        "-af",
        "highpass=f=70,silenceremove=start_periods=1:start_silence=0.15:start_threshold=-42dB",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out_wav.exists():
        # Respaldo simple sin filtro si falla silenceremove
        fallback = [
            "ffmpeg", "-y", "-i", str(src), "-t", "32", "-ac", "1", "-ar", "24000", str(out_wav)
        ]
        subprocess.run(fallback, check=True, capture_output=True)
    return str(out_wav)


class ChatterboxEngine:
    """Envoltorio optimizado para ChatterboxMultilingualTTS en español."""

    def __init__(self, checkpoint: str = "v3", device: Optional[str] = None) -> None:
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        self.checkpoint = checkpoint
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        try:
            self.model = ChatterboxMultilingualTTS.from_pretrained(
                device=self.device,
                t3_model=self.checkpoint,
            )
        except TypeError:
            # Compatibilidad por si la versión instalada no acepta argumento t3_model
            self.model = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
        except Exception:
            if self.checkpoint != "v2":
                self.checkpoint = "v2"
                self.model = ChatterboxMultilingualTTS.from_pretrained(
                    device=self.device,
                    t3_model="v2",
                )
            else:
                raise

        self.sample_rate: int = int(getattr(self.model, "sr", 24000))
        self._builtin_conds = getattr(self.model, "conds", None)
        self._cond_cache: Dict[Tuple[str, float], object] = {}

    def _apply_voice_conditionals(self, audio_prompt_path: Optional[str], exaggeration: float) -> None:
        """Aplica y cachea los embeddings de la voz de referencia para máxima velocidad."""
        exag_key = round(float(exaggeration), 3)
        if not audio_prompt_path:
            if self._builtin_conds is not None:
                self.model.conds = self._builtin_conds
            return

        clean_wav = _prepare_reference_wav(audio_prompt_path)
        cache_key = (clean_wav, exag_key)
        if cache_key in self._cond_cache:
            self.model.conds = self._cond_cache[cache_key]
            return

        self.model.prepare_conditionals(clean_wav, exaggeration=exag_key)
        self._cond_cache[cache_key] = self.model.conds

    def synthesize(self, text: str, voice: VoiceSpec) -> Tuple[np.ndarray, int]:
        """Genera audio float32 mono a partir de un segmento de texto en español."""
        text = text.strip()
        if not text:
            return np.zeros(int(self.sample_rate * 0.05), dtype=np.float32), self.sample_rate

        self._apply_voice_conditionals(voice.audio_prompt_path, voice.exaggeration)

        # Generar pasando audio_prompt_path=None porque ya aplicamos conditionals cacheados
        last_err: Optional[Exception] = None
        for attempt in range(2):
            temp = float(voice.temperature) if attempt == 0 else max(0.55, float(voice.temperature) - 0.15)
            try:
                wav_tensor = self.model.generate(
                    text=text,
                    language_id="es",
                    audio_prompt_path=None,
                    exaggeration=float(voice.exaggeration),
                    cfg_weight=float(voice.cfg_weight),
                    temperature=temp,
                )
                audio = wav_tensor.squeeze().detach().cpu().numpy().astype(np.float32)
                if audio.ndim > 1:
                    audio = audio.mean(axis=0)
                if audio.size > int(self.sample_rate * 0.08):
                    return audio, self.sample_rate
            except Exception as exc:
                last_err = exc

        if last_err is not None:
            raise RuntimeError(f"Error al sintetizar con Chatterbox: {last_err}") from last_err
        return np.zeros(int(self.sample_rate * 0.1), dtype=np.float32), self.sample_rate

    def unload(self) -> None:
        """Libera explícitamente memoria VRAM en Colab T4."""
        self._cond_cache.clear()
        self._builtin_conds = None
        if hasattr(self, "model"):
            del self.model
