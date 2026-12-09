"""Configuración central de Nunos Audiolibro Studio."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# Ruta estándar del ecosistema Nunos Editorial Workspace en Google Drive
DEFAULT_DRIVE_MOUNT = Path("/content/drive/MyDrive")
DEFAULT_WORKSPACE_DIRNAME = "Nunos Editorial Workspace"
DEFAULT_BRANDS_SUBDIR = "Marcas"
DEFAULT_AUDIOBOOK_SUBDIR = "Audiolibro"
DEFAULT_VOICES_SUBDIR = "Voces_Referencia"

# Carpeta temporal local dentro de Colab (no ocupa disco del PC del usuario)
LOCAL_CACHE_DIR = Path("/content/.nunos_studio_cache")
LOCAL_PIPER_DIR = LOCAL_CACHE_DIR / "piper_voices"
LOCAL_WORK_DIR = LOCAL_CACHE_DIR / "work"

# Estándar de masterización editorial para audiolibros comerciales
MASTER_TARGET_LUFS = -16.0
MASTER_TRUE_PEAK_DB = -1.0
MASTER_LRA = 11.0
MASTER_MP3_BITRATE = "192k"
MASTER_SAMPLE_RATE = 44100
MASTER_CHANNELS = 1  # Mono editorial limpio (menor peso, máxima claridad vocal)


@dataclass(frozen=True)
class PacingProfile:
    """Perfil de ritmo y pausas prosódicas expresivas (en milisegundos)."""

    key: str
    label: str
    description: str
    # Multiplicador de velocidad de locución (1.0 = natural)
    kokoro_speed: float
    piper_length_scale: float  # >1.0 más pausado, <1.0 más ágil
    # Parámetros sugeridos para Chatterbox Multilingual
    chatterbox_exaggeration: float
    chatterbox_cfg_weight: float
    chatterbox_temperature: float
    # Pausas expresivas reales (ms)
    pause_title_before_ms: int
    pause_title_after_ms: int
    pause_subtitle_after_ms: int
    pause_epigraph_before_ms: int
    pause_epigraph_after_ms: int
    pause_scene_break_ms: int
    pause_paragraph_ms: int
    pause_sentence_ms: int
    pause_verse_ms: int
    pause_dialogue_turn_ms: int
    # Límites de segmentación por motor (caracteres)
    max_chars_chatterbox: int = 230
    max_chars_kokoro: int = 340
    max_chars_piper: int = 360


PACING_PROFILES: Dict[str, PacingProfile] = {
    "intimo": PacingProfile(
        key="intimo",
        label="Íntimo / Poético (ideal para obras emotivas como Luz Baja)",
        description="Cadencia pausada, respiraciones amplias en títulos, versos, epígrafes y silencios emocionales.",
        kokoro_speed=0.92,
        piper_length_scale=1.12,
        chatterbox_exaggeration=0.58,
        chatterbox_cfg_weight=0.45,
        chatterbox_temperature=0.78,
        pause_title_before_ms=700,
        pause_title_after_ms=1450,
        pause_subtitle_after_ms=1050,
        pause_epigraph_before_ms=600,
        pause_epigraph_after_ms=1300,
        pause_scene_break_ms=1950,
        pause_paragraph_ms=820,
        pause_sentence_ms=320,
        pause_verse_ms=520,
        pause_dialogue_turn_ms=460,
    ),
    "narrativo": PacingProfile(
        key="narrativo",
        label="Narrativo clásico (novela, ensayo, no ficción)",
        description="Ritmo equilibrado y natural para escucha prolongada sin fatiga.",
        kokoro_speed=0.98,
        piper_length_scale=1.02,
        chatterbox_exaggeration=0.48,
        chatterbox_cfg_weight=0.50,
        chatterbox_temperature=0.75,
        pause_title_before_ms=550,
        pause_title_after_ms=1150,
        pause_subtitle_after_ms=850,
        pause_epigraph_before_ms=450,
        pause_epigraph_after_ms=1000,
        pause_scene_break_ms=1550,
        pause_paragraph_ms=620,
        pause_sentence_ms=230,
        pause_verse_ms=390,
        pause_dialogue_turn_ms=350,
    ),
    "agil": PacingProfile(
        key="agil",
        label="Ágil (guías prácticas, divulgación, cápsulas)",
        description="Locución dinámica y fluida con transiciones limpias y rápidas.",
        kokoro_speed=1.06,
        piper_length_scale=0.93,
        chatterbox_exaggeration=0.42,
        chatterbox_cfg_weight=0.55,
        chatterbox_temperature=0.72,
        pause_title_before_ms=400,
        pause_title_after_ms=850,
        pause_subtitle_after_ms=650,
        pause_epigraph_before_ms=350,
        pause_epigraph_after_ms=750,
        pause_scene_break_ms=1200,
        pause_paragraph_ms=460,
        pause_sentence_ms=170,
        pause_verse_ms=290,
        pause_dialogue_turn_ms=250,
    ),
}

# Catálogo 100 % comercial de motores y voces disponibles
ENGINE_CATALOG: Dict[str, Dict[str, str]] = {
    "chatterbox": {
        "name": "Chatterbox Multilingual (MIT) — Máxima expresividad y clonación",
        "license": "MIT (100 % comercial)",
        "default_checkpoint": "v3",
    },
    "kokoro": {
        "name": "Kokoro-82M fp32 (Apache 2.0) — Rápido, cálido y ultra limpio",
        "license": "Apache 2.0 (100 % comercial)",
    },
    "piper": {
        "name": "Piper Latinoamericano (ONNX) — Español de México / LATAM",
        "license": "Voces Apache 2.0 / Unlicense (100 % comercial)",
    },
}

KOKORO_VOICES: List[Tuple[str, str]] = [
    ("ef_dora", "Dora — Femenina cálida (ef_dora)"),
    ("em_alex", "Álex — Masculina natural (em_alex)"),
    ("em_santa", "Santa — Masculina grave y serena (em_santa)"),
]

PIPER_VOICES: Dict[str, Dict[str, str]] = {
    "es_MX-claude-high": {
        "label": "Claude (es_MX-claude-high — Alta calidad, LATAM)",
        "license": "Apache-2.0",
        "onnx_url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/es/es_MX/claude/high/es_MX-claude-high.onnx",
        "json_url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/es/es_MX/claude/high/es_MX-claude-high.onnx.json",
    },
    "es_MX-ald-medium": {
        "label": "Ald (es_MX-ald-medium — Masculina cálida, LATAM)",
        "license": "Unlicense",
        "onnx_url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/es/es_MX/ald/medium/es_MX-ald-medium.onnx",
        "json_url": "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/es/es_MX/ald/medium/es_MX-ald-medium.onnx.json",
    },
}


@dataclass
class VoiceSpec:
    """Especificación completa de una voz/motor para sintetizar un bloque o capítulo."""

    engine: str = "chatterbox"  # "chatterbox" | "kokoro" | "piper"
    voice_id: str = "chatterbox_default"  # ej. "ef_dora", "es_MX-claude-high", o ruta .wav para clonar
    chatterbox_model: str = "v3"  # "v3" | "v2"
    audio_prompt_path: str | None = None
    exaggeration: float = 0.55
    cfg_weight: float = 0.48
    temperature: float = 0.78
    speed_multiplier: float = 1.0
    label: str = ""

    def resolved_label(self) -> str:
        if self.label:
            return self.label
        if self.engine == "chatterbox":
            if self.audio_prompt_path:
                return f"Chatterbox ({self.chatterbox_model}) · Clon: {Path(self.audio_prompt_path).stem}"
            return f"Chatterbox ({self.chatterbox_model}) · Voz base ES"
        if self.engine == "kokoro":
            return f"Kokoro-82M · {self.voice_id}"
        return f"Piper LATAM · {self.voice_id}"


@dataclass
class ChapterData:
    """Representa un capítulo o episodio listo para locución y seguimiento."""

    index: int
    title: str
    text: str
    source_name: str = ""
    word_count: int = 0
    voice_override: VoiceSpec | None = None
    is_dramatic_script: bool = False
    detected_tags: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.word_count == 0 and self.text:
            self.word_count = len(self.text.split())


@dataclass
class BookMetadata:
    """Metadatos editoriales para ID3v2.3, reproductor HTML5 y paquete .zip."""

    title: str = "Mi Audiolibro"
    author: str = "Autor"
    narrator: str = "Nunos Audiolibro Studio"
    brand: str = "Nunos Editorial"
    year: str = "2026"
    genre: str = "Audiobook"
    language: str = "es"
    description: str = ""
    cover_path: str | None = None
    extra: Dict[str, str] = field(default_factory=dict)
