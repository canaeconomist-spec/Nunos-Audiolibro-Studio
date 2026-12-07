"""Gestor unificado de motores TTS 100 % comerciales con control de VRAM para T4."""

from __future__ import annotations

import gc
from typing import Optional, Tuple

import numpy as np

from ..config import VoiceSpec


class EngineManager:
    """Carga un motor TTS bajo demanda y libera VRAM automáticamente al cambiar."""

    def __init__(self) -> None:
        self._active_key: Optional[Tuple[str, str]] = None
        self._active_engine: Optional[object] = None

    def _free_gpu(self) -> None:
        if self._active_engine is not None:
            if hasattr(self._active_engine, "unload"):
                try:
                    self._active_engine.unload()
                except Exception:
                    pass
            self._active_engine = None
            self._active_key = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _ensure_engine(self, voice: VoiceSpec):
        engine_name = (voice.engine or "chatterbox").lower()
        sub_key = voice.chatterbox_model if engine_name == "chatterbox" else "default"
        wanted = (engine_name, sub_key)

        if self._active_key == wanted and self._active_engine is not None:
            return self._active_engine

        # Liberar motor anterior para evitar OOM en Colab T4 (15 GB VRAM)
        self._free_gpu()

        if engine_name == "chatterbox":
            from .chatterbox_engine import ChatterboxEngine

            self._active_engine = ChatterboxEngine(checkpoint=sub_key)
        elif engine_name == "kokoro":
            from .kokoro_engine import KokoroEngine

            self._active_engine = KokoroEngine()
        elif engine_name == "piper":
            from .piper_engine import PiperEngine

            self._active_engine = PiperEngine()
        else:
            raise ValueError(
                f"Motor TTS no soportado: '{engine_name}'. "
                "Solo se permiten motores 100 % comerciales: chatterbox, kokoro, piper."
            )

        self._active_key = wanted
        return self._active_engine

    def synthesize_segment(
        self,
        text: str,
        voice: VoiceSpec,
        profile_key: str = "intimo",
    ) -> Tuple[np.ndarray, int]:
        """Sintetiza un segmento de texto y devuelve (float32 mono, sample_rate)."""
        engine = self._ensure_engine(voice)
        if voice.engine == "chatterbox":
            return engine.synthesize(text, voice)
        return engine.synthesize(text, voice, profile_key=profile_key)

    def unload_all(self) -> None:
        self._free_gpu()
