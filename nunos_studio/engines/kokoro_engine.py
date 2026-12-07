"""Motor Secundario: Kokoro-82M nativo en Python (Apache 2.0, fp32 real + espeak-ng).

- Licencia 100 % comercial (Apache 2.0).
- Voces nativas en español: ef_dora, em_alex, em_santa.
- Ultra rápido, limpio y estable en GPU T4 o CPU.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..config import PACING_PROFILES, VoiceSpec

VALID_KOKORO_VOICES = {"ef_dora", "em_alex", "em_santa"}


class KokoroEngine:
    """Envoltorio de Kokoro-82M en precisión fp32 para español."""

    def __init__(self, device: Optional[str] = None) -> None:
        import torch
        from kokoro import KPipeline

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.sample_rate = 24000
        # lang_code="e" corresponde a español en Kokoro / Misaki + espeak-ng
        self.pipeline = KPipeline(lang_code="e", device=self.device)
        # Garantizar precisión fp32 real en el modelo acústico
        if hasattr(self.pipeline, "model") and self.pipeline.model is not None:
            self.pipeline.model = self.pipeline.model.float()

    def synthesize(
        self,
        text: str,
        voice: VoiceSpec,
        profile_key: str = "intimo",
    ) -> Tuple[np.ndarray, int]:
        """Sintetiza texto en español en precisión fp32 real."""
        text = text.strip()
        if not text:
            return np.zeros(int(self.sample_rate * 0.05), dtype=np.float32), self.sample_rate

        voice_id = voice.voice_id if voice.voice_id in VALID_KOKORO_VOICES else "ef_dora"
        profile = PACING_PROFILES.get(profile_key, PACING_PROFILES["intimo"])
        speed = max(0.65, min(1.45, profile.kokoro_speed * float(voice.speed_multiplier or 1.0)))

        chunks: List[np.ndarray] = []
        generator = self.pipeline(text, voice=voice_id, speed=speed)
        for _gs, _ps, audio in generator:
            if audio is None:
                continue
            if hasattr(audio, "detach"):
                arr = audio.detach().cpu().numpy().astype(np.float32)
            else:
                arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=0)
            if arr.size > 0:
                chunks.append(arr)

        if not chunks:
            return np.zeros(int(self.sample_rate * 0.1), dtype=np.float32), self.sample_rate

        return np.concatenate(chunks).astype(np.float32), self.sample_rate

    def unload(self) -> None:
        if hasattr(self, "pipeline"):
            del self.pipeline
