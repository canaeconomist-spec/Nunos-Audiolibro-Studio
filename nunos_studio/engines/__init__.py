"""Gestor unificado de motores TTS 100 % comerciales con caché inteligente para T4.

En GPU T4 (15 GB VRAM), permite mantener en memoria simultáneamente Chatterbox (~3.5 GB)
y Kokoro-82M (~0.35 GB) o Piper (CPU ONNX) para que los guiones dramatizados multi-voz
cambien de personaje al instante sin recargar modelos en cada línea.
Si ocurre falta de memoria GPU (OOM), libera automáticamente y reintenta.
"""

from __future__ import annotations

import gc
from typing import Dict, Tuple

import numpy as np

from ..config import VoiceSpec


class EngineManager:
    """Carga motores TTS bajo demanda con soporte rápido para guiones multi-personaje."""

    def __init__(self) -> None:
        self._engines: Dict[Tuple[str, str], object] = {}

    def _free_key(self, key: Tuple[str, str]) -> None:
        eng = self._engines.pop(key, None)
        if eng is not None and hasattr(eng, "unload"):
            try:
                eng.unload()
            except Exception:
                pass

    def _gc_cuda(self) -> None:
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

        if wanted in self._engines:
            return self._engines[wanted]

        # Nunca mantener dos checkpoints de Chatterbox (v2 y v3) a la vez en VRAM
        if engine_name == "chatterbox":
            for k in list(self._engines.keys()):
                if k[0] == "chatterbox" and k != wanted:
                    self._free_key(k)
            self._gc_cuda()

        def _load():
            if engine_name == "chatterbox":
                from .chatterbox_engine import ChatterboxEngine

                return ChatterboxEngine(checkpoint=sub_key)
            if engine_name == "kokoro":
                from .kokoro_engine import KokoroEngine

                return KokoroEngine()
            if engine_name == "piper":
                from .piper_engine import PiperEngine

                return PiperEngine()
            raise ValueError(
                f"Motor TTS no soportado: '{engine_name}'. "
                "Solo se permiten motores 100 % comerciales: chatterbox, kokoro, piper."
            )

        try:
            inst = _load()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                self.unload_all()
                inst = _load()
            else:
                raise

        self._engines[wanted] = inst
        return inst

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
        for k in list(self._engines.keys()):
            self._free_key(k)
        self._gc_cuda()
