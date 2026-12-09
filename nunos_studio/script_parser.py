"""Lector de archivos .docx y motor de Guion Expresivo / Dramatizado.

Diseñado para guiones de audiolibro/audiodrama con indicadores de registro vocal y personajes:
- Registros del narrador: {N} normal, {G} grave y lento, {R} rápido y ansioso,
  {F} fuerte, {S} susurro, {A} aire/poseído, {L} lamento, {C} voz Cringe (grave/nasal/gangosa).
- Personajes secundarios: {M} Marisol, {CH} Señora Chela, {AU} Don Aurelio,
  {Q} Señor Quispe, {B} Doctor Benavides (y cualquier {TAG} personalizado).
- Pausas exactas: [p] 1.5 s · [pp] 3.5 s · [ppp] 5.5 s de silencio total.
- Omite automáticamente líneas en negrita (SFX, ⏱, Intro/Outro), Ficha e Índice,
  respetando cualquier pausa [p]/[pp]/[ppp] dentro de ellas.
- Detecta acotaciones actorales entre paréntesis como `(lejos, dulcísima)` o
  `(desde adentro, sin acercarse)` para NO leerlas en voz alta y aplicar acústica espacial.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import BookMetadata, ChapterData, VoiceSpec
from .text_processing import (
    ProsodySegment,
    prepare_for_tts,
    split_into_natural_chunks,
)

_W_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
_W_VAL = f"{{{_W_NS['w']}}}val"

# Pausas exactas según especificación de guion dramatizado (en milisegundos)
SCRIPT_PAUSE_MS: Dict[str, int] = {
    "p": 1500,    # 1–2 s
    "pp": 3500,   # 3–4 s
    "ppp": 5500,  # 5–6 s de silencio total
}


@dataclass(frozen=True)
class VoiceRegisterPreset:
    """Configuración acústica y expresiva para un código de voz `{TAG}`."""

    tag: str
    name: str
    role: str  # "narrator" | "character"
    description: str
    # Ajustes expresivos TTS
    exaggeration: float = 0.50
    cfg_weight: float = 0.48
    temperature: float = 0.76
    speed_multiplier: float = 1.00
    # Modelado acústico en post-proceso (ffmpeg)
    pitch_semitones: float = 0.0
    gain_db: float = 0.0
    dsp_style: str = "none"  # none | deep | urgent | strong | whisper | possessed | lament | cringe | warm_elder
    # Voz sugerida en modo Elenco Multi-Voz (cuando no se asigna clon propio)
    multicast_engine: Optional[str] = None
    multicast_voice_id: Optional[str] = None
    # Cambio de pitch sugerido en modo Narrador Único Actuado
    single_narrator_pitch: float = 0.0


VOICE_REGISTER_PRESETS: Dict[str, VoiceRegisterPreset] = {
    # --- 8 registros expresivos del narrador principal (Gonzalo) ---
    "N": VoiceRegisterPreset(
        tag="N",
        name="Normal expresivo",
        role="narrator",
        description="Voz natural, cálida, ritmo de conversación.",
        exaggeration=0.48,
        cfg_weight=0.50,
        temperature=0.75,
        speed_multiplier=1.00,
        pitch_semitones=0.0,
        gain_db=0.0,
        dsp_style="none",
    ),
    "G": VoiceRegisterPreset(
        tag="G",
        name="Grave y lento",
        role="narrator",
        description="Tono más grave, sílabas pausadas, atmósfera perturbadora.",
        exaggeration=0.58,
        cfg_weight=0.40,
        temperature=0.74,
        speed_multiplier=0.88,
        pitch_semitones=-2.0,
        gain_db=0.3,
        dsp_style="deep",
    ),
    "R": VoiceRegisterPreset(
        tag="R",
        name="Rápido y ansioso",
        role="narrator",
        description="Ritmo acelerado, paranoia, deducciones nerviosas.",
        exaggeration=0.70,
        cfg_weight=0.56,
        temperature=0.80,
        speed_multiplier=1.14,
        pitch_semitones=0.4,
        gain_db=0.6,
        dsp_style="urgent",
    ),
    "F": VoiceRegisterPreset(
        tag="F",
        name="Fuerte / clímax",
        role="narrator",
        description="Énfasis intenso, sustos, discusiones y clímax.",
        exaggeration=0.84,
        cfg_weight=0.46,
        temperature=0.82,
        speed_multiplier=1.02,
        pitch_semitones=0.0,
        gain_db=2.5,
        dsp_style="strong",
    ),
    "S": VoiceRegisterPreset(
        tag="S",
        name="Susurro",
        role="narrator",
        description="Muy cerca del micrófono, íntimo y contenido.",
        exaggeration=0.42,
        cfg_weight=0.38,
        temperature=0.72,
        speed_multiplier=0.90,
        pitch_semitones=0.0,
        gain_db=-3.5,
        dsp_style="whisper",
    ),
    "A": VoiceRegisterPreset(
        tag="A",
        name="Aire / poseído",
        role="narrator",
        description="Voz agotada, rasposa, hipnótica cuando el contagio habla.",
        exaggeration=0.56,
        cfg_weight=0.36,
        temperature=0.78,
        speed_multiplier=0.86,
        pitch_semitones=-1.5,
        gain_db=-1.5,
        dsp_style="possessed",
    ),
    "L": VoiceRegisterPreset(
        tag="L",
        name="Lamento",
        role="narrator",
        description="Voz quebrada, carga emocional de pérdida o culpa.",
        exaggeration=0.78,
        cfg_weight=0.38,
        temperature=0.80,
        speed_multiplier=0.87,
        pitch_semitones=-0.5,
        gain_db=-1.0,
        dsp_style="lament",
    ),
    "C": VoiceRegisterPreset(
        tag="C",
        name="VOZ CRINGE",
        role="narrator",
        description="Grave (-3 st), nasal, gangosa y arrastrada (vocales largas).",
        exaggeration=0.90,
        cfg_weight=0.32,
        temperature=0.88,
        speed_multiplier=0.84,
        pitch_semitones=-3.0,
        gain_db=-0.5,
        dsp_style="cringe",
    ),
    # --- 5 personajes secundarios ---
    "M": VoiceRegisterPreset(
        tag="M",
        name="Marisol",
        role="character",
        description="Femenina cálida, práctica y ligeramente más aguda y ágil.",
        exaggeration=0.56,
        cfg_weight=0.50,
        temperature=0.76,
        speed_multiplier=1.04,
        pitch_semitones=0.0,
        gain_db=0.0,
        dsp_style="none",
        multicast_engine="kokoro",
        multicast_voice_id="ef_dora",
        single_narrator_pitch=2.5,
    ),
    "CH": VoiceRegisterPreset(
        tag="CH",
        name="Señora Chela",
        role="character",
        description="Femenina mayor, dulce, lenta e imperturbable.",
        exaggeration=0.45,
        cfg_weight=0.42,
        temperature=0.72,
        speed_multiplier=0.85,
        pitch_semitones=-1.4,
        gain_db=-0.5,
        dsp_style="warm_elder",
        multicast_engine="kokoro",
        multicast_voice_id="ef_dora",
        single_narrator_pitch=1.2,
    ),
    "AU": VoiceRegisterPreset(
        tag="AU",
        name="Don Aurelio",
        role="character",
        description="Anciano del tercer piso, susurro seco y entrecortado.",
        exaggeration=0.44,
        cfg_weight=0.40,
        temperature=0.72,
        speed_multiplier=0.86,
        pitch_semitones=-1.2,
        gain_db=-2.8,
        dsp_style="whisper",
        multicast_engine="kokoro",
        multicast_voice_id="em_santa",
        single_narrator_pitch=-1.8,
    ),
    "Q": VoiceRegisterPreset(
        tag="Q",
        name="Señor Quispe",
        role="character",
        description="Dueño de la casa, apurado, evasivo y rápido.",
        exaggeration=0.60,
        cfg_weight=0.52,
        temperature=0.78,
        speed_multiplier=1.12,
        pitch_semitones=0.4,
        gain_db=0.2,
        dsp_style="none",
        multicast_engine="kokoro",
        multicast_voice_id="em_alex",
        single_narrator_pitch=0.9,
    ),
    "B": VoiceRegisterPreset(
        tag="B",
        name="Doctor Benavides",
        role="character",
        description="Psiquiatra del Pabellón B, neutro, clínico y sereno.",
        exaggeration=0.38,
        cfg_weight=0.54,
        temperature=0.70,
        speed_multiplier=0.94,
        pitch_semitones=-0.6,
        gain_db=0.0,
        dsp_style="none",
        multicast_engine="kokoro",
        multicast_voice_id="em_santa",
        single_narrator_pitch=-1.0,
    ),
}


def detect_dramatic_script(text: str) -> bool:
    """Detecta si un texto contiene anotaciones de guion expresivo ({N}, {G}, {S}, [p], etc.)."""
    if not text:
        return False
    tags = re.findall(r"\{(?:N|G|R|F|S|A|L|C|M|CH|AU|Q|B|[A-Z]{1,3})\}", text)
    return len(tags) >= 2 or (len(tags) >= 1 and bool(re.search(r"\[p{1,3}\]", text)))


def _infer_spatial_fx(acting_note: str) -> str:
    low = acting_note.lower()
    if any(k in low for k in ("metálic", "metalic", "teléfono", "telefono", "grabación", "grabacion", "computadora")):
        return "metallic"
    if any(k in low for k in ("lejos", "arriba", "desde adentro", "desde el fondo", "rejilla", "cuarto once", "pasillo")):
        return "distant"
    return ""


def _read_docx_core_metadata(zf: zipfile.ZipFile, fallback_title: str) -> BookMetadata:
    title = fallback_title
    author = "Autor"
    if "docProps/core.xml" in zf.namelist():
        try:
            core = ET.fromstring(zf.read("docProps/core.xml"))
            for el in core.iter():
                tag = el.tag.split("}")[-1].lower()
                val = (el.text or "").strip()
                if tag == "title" and val:
                    title = val
                elif tag == "creator" and val:
                    author = val
        except Exception:
            pass
    return BookMetadata(title=title, author=author)


def read_docx_paragraphs(docx_path: Path) -> Tuple[List[Tuple[str, bool, str]], BookMetadata]:
    """Lee todos los párrafos de un .docx con su estilo (Heading1/2) y flag de negrita."""
    with zipfile.ZipFile(docx_path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError(f"El archivo {docx_path.name} no es un documento Word (.docx) válido.")
        meta = _read_docx_core_metadata(zf, fallback_title=docx_path.stem.replace("_", " ").strip())
        root = ET.fromstring(zf.read("word/document.xml"))

    paras: List[Tuple[str, bool, str]] = []
    for para in root.findall(".//w:p", _W_NS):
        style_el = para.find(".//w:pStyle", _W_NS)
        style = style_el.attrib.get(_W_VAL, "") if style_el is not None else ""
        runs = para.findall(".//w:r", _W_NS)
        texts: List[str] = []
        bold_chars = 0
        total_chars = 0
        for r in runs:
            rtxt = "".join(t.text for t in r.findall(".//w:t", _W_NS) if t.text)
            if not rtxt:
                continue
            rpr = r.find("w:rPr", _W_NS)
            is_bold = False
            if rpr is not None:
                b = rpr.find("w:b", _W_NS)
                if b is not None and b.attrib.get(_W_VAL, "true") not in ("false", "0"):
                    is_bold = True
            texts.append(rtxt)
            stripped_len = len(rtxt.strip())
            total_chars += stripped_len
            if is_bold:
                bold_chars += stripped_len
        line = "".join(texts).strip()
        if line:
            all_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.85
            paras.append((style, all_bold, line))

    return paras, meta


_EPISODE_H1_RE = re.compile(
    r"^(?:ep(?:isodio)?\.?\s*\d+|cap[ií]tulo\s+(?:\d+|[ivxlcdm]+))\b",
    re.IGNORECASE,
)


def _extract_untagged_spoken_line(line: str) -> Optional[str]:
    """Convierte líneas especiales con diálogo citado sin {TAG} (p. ej. pistas ocultas) a formato {TAG}."""
    m = re.search(r"[\"“«]([^\"”»]+)[\"”»]", line)
    if not m:
        return None
    spoken = m.group(1).strip()
    prefix = line[: m.start()].strip()
    suffix = line[m.end() :].strip()
    pauses = " ".join(re.findall(r"\[p{1,3}\]", suffix))
    low = prefix.lower()
    if "niña" in low or "susurr" in low:
        tag = "S"
    elif "marisol" in low:
        tag = "M"
    elif "chela" in low:
        tag = "CH"
    else:
        tag = "N"
    note_clean = prefix.strip("() :—-")
    note_part = f"({note_clean}) " if note_clean else ""
    tail = f" {pauses}" if pauses else ""
    return f"{{{tag}}} {note_part}{spoken}{tail}".strip()


def load_docx_file(docx_path: Path) -> Tuple[List[ChapterData], BookMetadata, bool]:
    """Carga un .docx (Guion Expresivo dramatizado o prosa normal) en capítulos listos para producir."""
    paras, meta = read_docx_paragraphs(docx_path)
    full_sample = "\n".join(t for _, _, t in paras)
    is_script = len(re.findall(r"\{(?:N|G|R|F|S|A|L|C|M|CH|AU|Q|B)\}", full_sample)) >= 5

    if not is_script:
        # Prosa normal (ej. versión Ebook): reconstruir Markdown limpio y dividir capítulos
        from .manuscript_loader import split_text_into_chapters

        md_lines: List[str] = []
        for style, _all_bold, text in paras:
            if style == "Heading1":
                md_lines.append(f"# {text}")
            elif style in ("Heading2", "Heading3"):
                md_lines.append(f"## {text}")
            else:
                md_lines.append(text)
        chapters = split_text_into_chapters("\n\n".join(md_lines), default_title=meta.title)
        for ch in chapters:
            ch.source_name = docx_path.name
        return chapters, meta, False

    # --- Modo Guion Expresivo / Dramatizado ---
    # 1. Localizar encabezados de episodio (evitando el índice/guía inicial)
    ep_starts: List[Tuple[int, str]] = []
    for idx, (style, _all_bold, text) in enumerate(paras):
        if style == "Heading1" and _EPISODE_H1_RE.match(text):
            # Si el párrafo anterior también era Heading1 del mismo episodio (ej. "Ep 01 — ..." + "Episodio 1 — ..."),
            # conservar el título largo "Episodio 1 — ..." como inicio único.
            if ep_starts and idx - ep_starts[-1][0] <= 2:
                ep_starts[-1] = (idx, text)
            else:
                ep_starts.append((idx, text))

    # Fallback si no usó Heading1 para episodios
    if not ep_starts:
        ep_starts = [(0, meta.title)]

    # Si el título del documento viene en el primer Heading1 largo
    for style, _b, text in paras[:5]:
        if style == "Heading1" and "índice" not in text.lower() and not _EPISODE_H1_RE.match(text):
            meta.title = text
            break

    chapters: List[ChapterData] = []
    for pos, (start_idx, ep_title) in enumerate(ep_starts):
        end_idx = ep_starts[pos + 1][0] if pos + 1 < len(ep_starts) else len(paras)
        # Si justo antes del siguiente episodio hay un Heading1 corto "Ep 02 — ...", detenerse antes de él
        if pos + 1 < len(ep_starts) and end_idx > start_idx + 1:
            if paras[end_idx - 1][0] == "Heading1" and _EPISODE_H1_RE.match(paras[end_idx - 1][2]):
                end_idx -= 1

        script_lines: List[str] = []
        tags_seen: List[str] = []
        in_ficha = False

        for p_idx in range(start_idx + 1, end_idx):
            style, all_bold, text = paras[p_idx]

            # Saltar bloque "Ficha" (Duración objetivo, Efectos que usa, Leyenda, Personajes)
            if style == "Heading2":
                in_ficha = text.strip().lower().startswith("ficha")
                continue
            if style.startswith("Heading"):
                continue
            if in_ficha:
                continue
            if text.lower().startswith("guion de lectura"):
                continue

            # Regla del guion: "Las líneas en negrita no se leen: son efectos (SFX), música y marcas de minuto (⏱)."
            # Pero si contienen pausas explícitas [p]/[pp]/[ppp], las conservamos como silencio dramático.
            if all_bold or text.startswith(("⏱", "SFX ")):
                pauses = re.findall(r"\[p{1,3}\]", text)
                if pauses:
                    script_lines.append(" ".join(pauses))
                continue

            # Línea hablada estándar con etiqueta {TAG}
            if re.search(r"\{[A-Z]{1,3}\}", text):
                script_lines.append(text)
                for tg in re.findall(r"\{([A-Z]{1,3})\}", text):
                    if tg not in tags_seen:
                        tags_seen.append(tg)
                continue

            # Líneas no-negrita especiales con diálogo entrecomillado (ej. pistas ocultas / cierre)
            converted = _extract_untagged_spoken_line(text)
            if converted:
                script_lines.append(converted)
                for tg in re.findall(r"\{([A-Z]{1,3})\}", converted):
                    if tg not in tags_seen:
                        tags_seen.append(tg)

        body = "\n\n".join(script_lines).strip()
        if not body:
            continue

        # Calcular palabras habladas reales (sin etiquetas {TAG}, [p] ni acotaciones entre paréntesis)
        spoken_only = re.sub(r"\{[A-Z]{1,3}\}", "", body)
        spoken_only = re.sub(r"\[p{1,3}\]", "", spoken_only)
        spoken_only = re.sub(r"\([^)]{1,70}\)", "", spoken_only)
        word_count = len(spoken_only.split())

        chapters.append(
            ChapterData(
                index=len(chapters) + 1,
                title=ep_title.strip(),
                text=body,
                source_name=docx_path.name,
                word_count=word_count,
                is_dramatic_script=True,
                detected_tags=tags_seen,
            )
        )

    return chapters, meta, True


# ---------------------------------------------------------------------------
# Conversión de un episodio/texto de Guion Expresivo -> ProsodySegment[]
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"(\{[A-Z]{1,3}\}|\[p{1,3}\])")
_LEADING_ACTING_NOTE_RE = re.compile(r"^\s*\(([^)]{1,80})\)\s*")


def parse_dramatic_script_to_segments(
    text: str,
    engine: str = "chatterbox",
    chapter_title: Optional[str] = None,
    read_title_aloud: bool = False,
    expand_numbers: bool = True,
    max_chars_override: Optional[int] = None,
) -> List[ProsodySegment]:
    """Convierte un guion con etiquetas `{N}/{G}/{S}/{C}/...` y `[p]/[pp]/[ppp]` en segmentos exactos."""
    max_chars = max_chars_override or (225 if engine == "chatterbox" else 320)
    segments: List[ProsodySegment] = []

    if read_title_aloud and chapter_title:
        spoken_title = prepare_for_tts(chapter_title, engine=engine, expand_numbers=expand_numbers)
        if spoken_title:
            segments.append(
                ProsodySegment(
                    kind="title",
                    text=spoken_title,
                    pause_before_ms=600,
                    pause_after_ms=1500,
                    raw_text=chapter_title,
                    voice_tag="G",
                )
            )

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    paragraphs = [p.strip() for p in re.split(r"\n+", normalized) if p.strip()]

    current_tag = "N"

    for para in paragraphs:
        # Omitir líneas de dirección técnica si el usuario pegó texto directo en Laboratorio Rápido
        if para.startswith(("⏱", "SFX ", "OUTRO:", "INTRO:", "Duración objetivo:", "Efectos que usa:", "Leyenda:")):
            pauses = re.findall(r"\[p{1,3}\]", para)
            for p_tok in pauses:
                ms = SCRIPT_PAUSE_MS.get(p_tok.strip("[]"), 1500)
                segments.append(ProsodySegment(kind="scene_break", text="", pause_after_ms=ms, raw_text=p_tok))
            continue

        tokens = _TOKEN_RE.split(para)
        pending_pause_before = 0
        last_para_seg_idx: Optional[int] = None

        for tok in tokens:
            if not tok or not tok.strip():
                continue

            # 1. Cambio de etiqueta vocal {TAG}
            m_tag = re.fullmatch(r"\{([A-Z]{1,3})\}", tok.strip())
            if m_tag:
                current_tag = m_tag.group(1)
                continue

            # 2. Pausa explícita [p], [pp], [ppp]
            m_pause = re.fullmatch(r"\[(p{1,3})\]", tok.strip())
            if m_pause:
                ms = SCRIPT_PAUSE_MS.get(m_pause.group(1), 1500)
                if last_para_seg_idx is not None:
                    segments[last_para_seg_idx].pause_after_ms = max(segments[last_para_seg_idx].pause_after_ms, ms)
                elif segments:
                    segments[-1].pause_after_ms = max(segments[-1].pause_after_ms, ms)
                else:
                    pending_pause_before += ms
                continue

            # 3. Texto hablado: extraer acotación actoral entre paréntesis al inicio si existe
            raw_chunk = tok.strip()
            acting_note = ""
            spatial_fx = ""
            m_note = _LEADING_ACTING_NOTE_RE.match(raw_chunk)
            if m_note:
                acting_note = m_note.group(1).strip()
                spatial_fx = _infer_spatial_fx(acting_note)
                raw_chunk = raw_chunk[m_note.end() :].strip()

            # Quitar comillas envolventes redundantes de acotación ("Ya voy, mi rey.")
            if len(raw_chunk) >= 2 and raw_chunk[0] in '"“«' and raw_chunk[-1] in '"”»':
                raw_chunk = raw_chunk[1:-1].strip()

            if not raw_chunk:
                continue

            spoken = prepare_for_tts(raw_chunk, engine=engine, expand_numbers=expand_numbers)
            if not spoken:
                continue

            # Dividir en frases naturales respetando límite del motor
            chunks = split_into_natural_chunks(spoken, max_chars=max_chars)
            preset = VOICE_REGISTER_PRESETS.get(current_tag, VOICE_REGISTER_PRESETS["N"])
            # En registro rápido {R}, pausas internas más cortas y tensas
            intra_pause = 140 if current_tag == "R" else (340 if current_tag in ("G", "S", "A", "L") else 240)
            end_para_pause = 320 if current_tag == "R" else (700 if current_tag in ("G", "A", "L") else 520)

            for c_idx, ch_text in enumerate(chunks):
                is_first = c_idx == 0
                is_last = c_idx == len(chunks) - 1
                seg = ProsodySegment(
                    kind="script_line",
                    text=ch_text,
                    pause_before_ms=pending_pause_before if is_first else 0,
                    pause_after_ms=end_para_pause if is_last else intra_pause,
                    raw_text=raw_chunk if is_first else ch_text,
                    voice_tag=preset.tag if current_tag in VOICE_REGISTER_PRESETS else current_tag,
                    spatial_fx=spatial_fx,
                    acting_note=acting_note if is_first else "",
                )
                segments.append(seg)
                last_para_seg_idx = len(segments) - 1
                pending_pause_before = 0

    return segments


def resolve_voice_for_tag(
    tag: str,
    base_voice: VoiceSpec,
    cast_mode: str = "multicast",  # "multicast" | "single_narrator"
    custom_character_voices: Optional[Dict[str, VoiceSpec]] = None,
) -> Tuple[VoiceSpec, VoiceRegisterPreset]:
    """Resuelve el VoiceSpec exacto y el preset acústico DSP para una etiqueta `{TAG}`."""
    preset = VOICE_REGISTER_PRESETS.get(tag, VOICE_REGISTER_PRESETS["N"])

    # 1. Si el usuario configuró una voz personalizada específica para este personaje/etiqueta
    if custom_character_voices and tag in custom_character_voices:
        custom = custom_character_voices[tag]
        return custom, preset

    # 2. Personajes secundarios en modo Elenco Multi-Voz (voces diferenciadas automáticamente)
    if (
        cast_mode == "multicast"
        and preset.role == "character"
        and preset.multicast_engine
        and preset.multicast_voice_id
    ):
        char_voice = VoiceSpec(
            engine=preset.multicast_engine,
            voice_id=preset.multicast_voice_id,
            chatterbox_model=base_voice.chatterbox_model,
            audio_prompt_path=None,
            exaggeration=preset.exaggeration,
            cfg_weight=preset.cfg_weight,
            temperature=preset.temperature,
            speed_multiplier=preset.speed_multiplier * (base_voice.speed_multiplier or 1.0),
            label=f"{preset.name} ({preset.multicast_voice_id})",
        )
        return char_voice, preset

    # 3. Registros del narrador principal (o modo Narrador Único Actuado)
    # Conserva la voz base (incluida tu voz clonada de Chatterbox) y modula expresividad por registro
    effective_voice = VoiceSpec(
        engine=base_voice.engine,
        voice_id=base_voice.voice_id,
        chatterbox_model=base_voice.chatterbox_model,
        audio_prompt_path=base_voice.audio_prompt_path,
        exaggeration=preset.exaggeration,
        cfg_weight=preset.cfg_weight,
        temperature=preset.temperature,
        speed_multiplier=preset.speed_multiplier * (base_voice.speed_multiplier or 1.0),
        label=f"{base_voice.resolved_label()} · {{{preset.tag}}} {preset.name}",
    )
    return effective_voice, preset
