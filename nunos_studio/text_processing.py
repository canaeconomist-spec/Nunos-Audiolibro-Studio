"""Motor de Prosodia Editorial en español para Nunos Audiolibro Studio.

Limpia formato/Markdown, expande números, romanos y abreviaturas en español,
clasifica elementos estructurales (títulos, subtítulos, epígrafes, versos,
diálogos con raya —, saltos de escena y párrafos) y segmenta sin cortar frases.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Optional

from .config import PACING_PROFILES, PacingProfile

try:
    from num2words import num2words as _num2words
except ImportError:
    _num2words = None


@dataclass
class ProsodySegment:
    """Unidad mínima de locución con pausas expresivas, etiqueta de voz y efecto espacial."""

    kind: str  # title | subtitle | epigraph | scene_break | dialogue | verse | paragraph | script_line
    text: str  # Texto listo para el motor TTS (vacío si kind == "scene_break")
    pause_before_ms: int = 0
    pause_after_ms: int = 0
    raw_text: str = ""
    voice_tag: Optional[str] = None  # Ej. "N", "G", "S", "R", "C", "M", "CH", "AU", "Q", "B"
    spatial_fx: str = ""  # "" | "distant" | "metallic"
    acting_note: str = ""  # Acotación actoral limpiada (no se lee, solo para guion_locucion)


# ---------------------------------------------------------------------------
# Conversión de números y números romanos a español hablado
# ---------------------------------------------------------------------------

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_ROMAN_VALID_RE = re.compile(
    r"^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$"
)

_ORDINALS_MASC = {
    1: "primero", 2: "segundo", 3: "tercero", 4: "cuarto", 5: "quinto",
    6: "sexto", 7: "séptimo", 8: "octavo", 9: "noveno", 10: "décimo",
    11: "undécimo", 12: "duodécimo", 13: "decimotercero", 14: "decimocuarto",
    15: "decimoquinto", 16: "decimosexto", 17: "decimoséptimo",
    18: "decimoctavo", 19: "decimonoveno", 20: "vigésimo",
}

_ORDINALS_FEM = {
    1: "primera", 2: "segunda", 3: "tercera", 4: "cuarta", 5: "quinta",
    6: "sexta", 7: "séptima", 8: "octava", 9: "novena", 10: "décima",
    11: "undécima", 12: "duodécima", 13: "decimotercera", 14: "decimocuarta",
    15: "decimoquinta", 16: "decimosexta", 17: "decimoséptima",
    18: "decimoctava", 19: "decimonovena", 20: "vigésima",
}

_ABBREV_MAP = [
    (r"\bSr\.", "Señor"),
    (r"\bSra\.", "Señora"),
    (r"\bSrta\.", "Señorita"),
    (r"\bDr\.", "Doctor"),
    (r"\bDra\.", "Doctora"),
    (r"\bProf\.", "Profesor"),
    (r"\bUd\.", "Usted"),
    (r"\bUds\.", "Ustedes"),
    (r"\bVd\.", "Usted"),
    (r"\bVds\.", "Ustedes"),
    (r"\bCap\.", "Capítulo"),
    (r"\bcap\.", "capítulo"),
    (r"\bPág\.", "Página"),
    (r"\bpág\.", "página"),
    (r"\bpágs\.", "páginas"),
    (r"\bNúm\.", "Número"),
    (r"\bnúm\.", "número"),
    (r"\bVol\.", "Volumen"),
    (r"\bvol\.", "volumen"),
    (r"\bp\.\s*ej\.", "por ejemplo"),
    (r"\betc\.", "etcétera"),
    (r"\bAv\.", "Avenida"),
    (r"\bSt\.", "Santo"),
    (r"\bSta\.", "Santa"),
    (r"\bEE\.\s*UU\.", "Estados Unidos"),
]


def roman_to_int(roman: str) -> Optional[int]:
    """Convierte un número romano válido (I..MMMCMXCIX) a entero."""
    s = roman.strip().upper()
    if not s or not _ROMAN_VALID_RE.match(s):
        return None
    total = 0
    prev = 0
    for ch in reversed(s):
        val = _ROMAN_VALUES[ch]
        if val < prev:
            total -= val
        else:
            total += val
        prev = val
    return total if total > 0 else None


def _int_to_spanish_fallback(n: int) -> str:
    """Respaldo en Python puro para enteros en español si falta num2words."""
    if n < 0:
        return f"menos {_int_to_spanish_fallback(-n)}"
    units = [
        "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
        "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete",
        "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés",
        "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve",
    ]
    if n < 30:
        return units[n]
    tens = ["", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"]
    if n < 100:
        t, u = divmod(n, 10)
        return tens[t] if u == 0 else f"{tens[t]} y {units[u]}"
    if n == 100:
        return "cien"
    hundreds = [
        "", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos",
        "seiscientos", "setecientos", "ochocientos", "novecientos",
    ]
    if n < 1000:
        h, rem = divmod(n, 100)
        return hundreds[h] if rem == 0 else f"{hundreds[h]} {_int_to_spanish_fallback(rem)}"
    if n < 1_000_000:
        th, rem = divmod(n, 1000)
        prefix = "mil" if th == 1 else f"{_int_to_spanish_fallback(th)} mil"
        return prefix if rem == 0 else f"{prefix} {_int_to_spanish_fallback(rem)}"
    return str(n)


def number_to_spanish(n: int) -> str:
    """Convierte un entero a palabras en español natural."""
    if _num2words is not None:
        try:
            return _num2words(n, lang="es")
        except Exception:
            pass
    return _int_to_spanish_fallback(n)


def expand_spanish_numbers_and_romans(text: str) -> str:
    """Expande capítulos romanos, siglos, ordinales, porcentajes, monedas y cifras en español."""
    if not text:
        return text

    out = text

    # 1. Abreviaturas frecuentes en libros en español
    for pattern, repl in _ABBREV_MAP:
        out = re.sub(pattern, repl, out)

    # 2. Encabezados con números romanos: "Capítulo IV", "Parte II", "Siglo XXI", "Libro III"
    heading_words = (
        r"Cap[ií]tulo|Parte|Libro|Tomo|Secci[oó]n|Acto|Escena|Canto|Salmo|Siglo|Anexo|Ap[eé]ndice|Volumen"
    )

    def _replace_heading_roman(match: re.Match) -> str:
        word = match.group(1)
        rom = match.group(2)
        val = roman_to_int(rom)
        if val is None or val > 3999:
            return match.group(0)
        return f"{word} {number_to_spanish(val)}"

    out = re.sub(
        rf"\b({heading_words})\s+([IVXLCDM]+)\b",
        _replace_heading_roman,
        out,
        flags=re.IGNORECASE,
    )

    # 3. Número romano aislado como título único (ej. "IV" o "XII.")
    stripped = out.strip().rstrip(".")
    if re.fullmatch(r"[IVXLCDM]{1,7}", stripped):
        val = roman_to_int(stripped)
        if val is not None and val <= 200:
            return number_to_spanish(val).capitalize()

    # 4. Ordinales escritos: 1.º, 2º, 3.ª, 4ª, 5°
    def _replace_ordinal(match: re.Match) -> str:
        num = int(match.group(1))
        suf = "a" if match.group(2) == "ª" else "o"
        table = _ORDINALS_FEM if suf == "a" else _ORDINALS_MASC
        return table.get(num, number_to_spanish(num))

    out = re.sub(r"\b(\d{1,2})\.?([ºª°])(?![A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9])", _replace_ordinal, out)

    # 5. Porcentajes: "100 %", "12,5%"
    def _replace_percent(match: re.Match) -> str:
        raw_num = match.group(1).replace(".", "").replace(",", ".")
        if "." in raw_num:
            ent, dec = raw_num.split(".", 1)
            return f"{number_to_spanish(int(ent))} coma {number_to_spanish(int(dec))} por ciento"
        val = int(raw_num)
        return "cien por ciento" if val == 100 else f"{number_to_spanish(val)} por ciento"

    out = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*%", _replace_percent, out)

    # 6. Monedas comunes: "$150", "€20"
    def _replace_currency(match: re.Match) -> str:
        sym = match.group(1)
        val = int(match.group(2).replace(".", "").replace(",", ""))
        unit = "dólar" if sym == "$" and val == 1 else (
            "dólares" if sym == "$" else ("euro" if val == 1 else "euros")
        )
        return f"{number_to_spanish(val)} {unit}"

    out = re.sub(r"([$€])\s*(\d{1,3}(?:[.,]\d{3})*|\d+)\b", _replace_currency, out)

    # 7. Horas: "14:30", "08:00"
    def _replace_time(match: re.Match) -> str:
        hh = int(match.group(1))
        mm = int(match.group(2))
        if hh > 23 or mm > 59:
            return match.group(0)
        h_txt = "una" if hh == 1 else number_to_spanish(hh)
        if mm == 0:
            return f"{h_txt} en punto"
        if mm == 15:
            return f"{h_txt} y cuarto"
        if mm == 30:
            return f"{h_txt} y media"
        return f"{h_txt} y {number_to_spanish(mm)}"

    out = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", _replace_time, out)

    # 8. Separadores de miles en español (ej. "14.300" o "14 300")
    out = re.sub(
        r"\b(\d{1,3}(?:\.\d{3})+)\b",
        lambda m: number_to_spanish(int(m.group(1).replace(".", ""))),
        out,
    )
    out = re.sub(
        r"\b(\d{2,3})[ \u00a0](\d{3})\b",
        lambda m: number_to_spanish(int(m.group(1) + m.group(2))),
        out,
    )

    # 9. Decimales con coma: "3,5"
    def _replace_decimal(match: re.Match) -> str:
        ent = int(match.group(1))
        dec = match.group(2)
        dec_spoken = " ".join(number_to_spanish(int(d)) for d in dec) if dec.startswith("0") else number_to_spanish(int(dec))
        return f"{number_to_spanish(ent)} coma {dec_spoken}"

    out = re.sub(r"\b(\d+),(\d+)\b", _replace_decimal, out)

    # 10. Enteros restantes (años, cantidades, páginas)
    def _replace_int(match: re.Match) -> str:
        val = int(match.group(0))
        if val > 999_999_999:
            return match.group(0)
        return number_to_spanish(val)

    out = re.sub(r"\b\d+\b", _replace_int, out)

    return out


# ---------------------------------------------------------------------------
# Limpieza de Markdown y clasificación de bloques editoriales
# ---------------------------------------------------------------------------

_SCENE_BREAK_RE = re.compile(
    r"^\s*(?:(\*\s*){3,}|(-\s*){3,}|(_\s*){3,}|(~\s*){3,}|[❦❧•·✦✧❖◆◇▪▫]{1,5})\s*$"
)
_CHAPTER_TITLE_RE = re.compile(
    r"^(?:cap[ií]tulo|pr[oó]logo|ep[ií]logo|introducci[oó]n|prefacio|dedicatoria|"
    r"agradecimientos|parte|libro|acto|interludio|nota\s+del\s+autor)\b",
    re.IGNORECASE,
)


def clean_inline_markdown(text: str) -> str:
    """Elimina marcas visuales de Markdown/HTML preservando la puntuación expresiva."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    # Imágenes y enlaces Markdown: ![alt](url) -> "", [texto](url) -> texto
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    # Etiquetas HTML residuales
    s = re.sub(r"<[^>]+>", " ", s)
    # Notas al pie numéricas entre corchetes [1], [12]
    s = re.sub(r"\[\d+\]", "", s)
    # Código inline, negritas, cursivas y tachados
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"(\*\*\*|___)(.*?)\1", r"\2", s)
    s = re.sub(r"(\*\*|__)(.*?)\1", r"\2", s)
    s = re.sub(r"(?<!\w)(\*|_)(?!\s)(.*?)(?<!\s)\1(?!\w)", r"\2", s)
    s = re.sub(r"~~(.*?)~~", r"\1", s)
    # Normalizar comillas tipográficas y puntos suspensivos
    s = s.replace("«", '"').replace("»", '"')
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = s.replace("…", "...")
    # Normalizar raya de diálogo al inicio de línea (-- o –) a raya española —
    s = re.sub(r"^\s*(?:--|–)\s*", "—", s)
    # Eliminar espacios duplicados
    s = re.sub(r"[ \t]+", " ", s).strip()
    return s


def prepare_for_tts(text: str, engine: str = "chatterbox", expand_numbers: bool = True) -> str:
    """Ajusta puntuación y cifras para que el motor TTS pronuncie de forma natural."""
    s = clean_inline_markdown(text)
    if not s:
        return ""
    if expand_numbers:
        s = expand_spanish_numbers_and_romans(s)

    # En diálogos con raya española: "—Hola —dijo ella—. ¿Cómo estás?"
    # Convertir incisos de narrador "—dijo ella—" en pausas suaves para evitar cortes secos.
    if s.startswith("—"):
        s = s.lstrip("—").strip()
    s = re.sub(r"\s*—\s*([^—]{2,80}?)\s*—", r", \1,", s)
    s = s.replace("—", ", ")

    # Evitar signos duplicados o comas antes de punto
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r",\s*,+", ", ", s)
    s = re.sub(r",\s*\.", ".", s)
    s = re.sub(r"[ \t]{2,}", " ", s).strip()

    # Asegurar cierre prosódico suave al final del segmento
    if s and s[-1] not in ".!?…,:;\"'":
        if engine == "chatterbox":
            s += "."
        else:
            s += "."
    return s


# ---------------------------------------------------------------------------
# Segmentación natural de oraciones (sin cortar frases a la mitad)
# ---------------------------------------------------------------------------

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[A-ZÁÉÍÓÚÜÑ¿¡\"'—])")


def split_into_natural_chunks(text: str, max_chars: int = 230) -> List[str]:
    """Divide texto en oraciones completas respetando límites del motor TTS.

    Si una sola oración supera `max_chars`, busca una pausa natural (`;`, `:`, `—`, `,`)
    cerca de la mitad para que la respiración suene humana y sin fragmentos enanos.
    """
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    # 1. Separar por oraciones completas
    raw_sentences = _SENTENCE_SPLIT_RE.split(text)
    pieces: List[str] = []
    for sent in raw_sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) <= max_chars:
            pieces.append(sent)
        else:
            pieces.extend(_split_long_sentence(sent, max_chars))

    # 2. Reagrupar oraciones cortas para fluidez prosódica sin exceder max_chars
    merged: List[str] = []
    buffer = ""
    for piece in pieces:
        if not buffer:
            buffer = piece
        elif len(buffer) + 1 + len(piece) <= max_chars:
            buffer = f"{buffer} {piece}"
        else:
            merged.append(buffer)
            buffer = piece
    if buffer:
        merged.append(buffer)

    return merged


def _split_long_sentence(sentence: str, max_chars: int) -> List[str]:
    """Divide una oración muy larga solo en pausas sintácticas naturales."""
    if len(sentence) <= max_chars:
        return [sentence]

    # Buscar delimitadores por orden de fuerza sintáctica
    mid = len(sentence) // 2
    for delim in ["; ", ": ", " — ", ", ", " y ", " pero ", " que ", " "]:
        candidates = [
            m.end()
            for m in re.finditer(re.escape(delim), sentence)
            if 25 <= m.end() <= len(sentence) - 20
        ]
        if candidates:
            # Elegir el corte más cercano al centro que deje la primera parte <= max_chars
            valid = [c for c in candidates if c <= max_chars]
            cut = max(valid) if valid else min(candidates, key=lambda c: abs(c - mid))
            left = sentence[:cut].strip()
            right = sentence[cut:].strip()
            if left and right:
                return _split_long_sentence(left, max_chars) + _split_long_sentence(right, max_chars)

    # Último recurso si no hay espacios (muy improbable)
    return [sentence[:max_chars].strip(), sentence[max_chars:].strip()]


# ---------------------------------------------------------------------------
# Análisis estructural completo de un capítulo -> lista de ProsodySegment
# ---------------------------------------------------------------------------

def _is_poetry_block(lines: List[str]) -> bool:
    """Detecta si un bloque de varias líneas cortas corresponde a versos/poesía."""
    if len(lines) < 2:
        return False
    if any(l.lstrip().startswith(("—", "-", "•", "#")) for l in lines):
        return False
    lengths = [len(l) for l in lines]
    # Bloques de líneas cortas (<= 68 caracteres promedio y máximo <= 85) suelen ser versos
    return (sum(lengths) / len(lengths)) <= 62 and max(lengths) <= 85


def parse_chapter_to_segments(
    text: str,
    profile_key: str = "intimo",
    engine: str = "chatterbox",
    chapter_title: Optional[str] = None,
    read_title_aloud: bool = True,
    expand_numbers: bool = True,
) -> List[ProsodySegment]:
    """Convierte el texto de un capítulo en segmentos prosódicos con pausas editoriales."""
    profile: PacingProfile = PACING_PROFILES.get(profile_key, PACING_PROFILES["intimo"])
    max_chars = (
        profile.max_chars_chatterbox
        if engine == "chatterbox"
        else (profile.max_chars_kokoro if engine == "kokoro" else profile.max_chars_piper)
    )

    segments: List[ProsodySegment] = []

    # Normalizar saltos de línea
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()

    # Si se pidió leer el título y el cuerpo no comienza ya con él, añadirlo al inicio
    first_nonempty = next((l.strip() for l in normalized.splitlines() if l.strip()), "")
    if read_title_aloud and chapter_title:
        clean_first = re.sub(r"^#+\s*", "", first_nonempty).strip().lower()
        if clean_first != chapter_title.strip().lower():
            spoken_title = prepare_for_tts(chapter_title, engine=engine, expand_numbers=expand_numbers)
            if spoken_title:
                segments.append(
                    ProsodySegment(
                        kind="title",
                        text=spoken_title,
                        pause_before_ms=profile.pause_title_before_ms,
                        pause_after_ms=profile.pause_title_after_ms,
                        raw_text=chapter_title,
                    )
                )

    # Dividir en bloques separados por líneas en blanco
    raw_blocks = re.split(r"\n\s*\n+", normalized)

    for block in raw_blocks:
        lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue

        # 1. Salto de escena explícito (***, ---, ❦)
        if len(lines) == 1 and _SCENE_BREAK_RE.match(lines[0]):
            segments.append(
                ProsodySegment(
                    kind="scene_break",
                    text="",
                    pause_before_ms=0,
                    pause_after_ms=profile.pause_scene_break_ms,
                    raw_text=lines[0].strip(),
                )
            )
            continue

        # 2. Encabezado Markdown o título de capítulo/sección
        first = lines[0].strip()
        if len(lines) == 1 and first.startswith("#"):
            hashes = len(first) - len(first.lstrip("#"))
            title_clean = first.lstrip("#").strip()
            spoken = prepare_for_tts(title_clean, engine=engine, expand_numbers=expand_numbers)
            if spoken:
                is_main = hashes <= 1
                segments.append(
                    ProsodySegment(
                        kind="title" if is_main else "subtitle",
                        text=spoken,
                        pause_before_ms=profile.pause_title_before_ms if is_main else profile.pause_paragraph_ms // 2,
                        pause_after_ms=profile.pause_title_after_ms if is_main else profile.pause_subtitle_after_ms,
                        raw_text=title_clean,
                    )
                )
            continue

        if len(lines) == 1 and len(first) <= 95 and (
            _CHAPTER_TITLE_RE.match(first)
            or (first.isupper() and len(first) >= 3 and any(c.isalpha() for c in first))
            or re.fullmatch(r"[IVXLCDM]{1,7}", first.rstrip("."))
        ):
            spoken = prepare_for_tts(first, engine=engine, expand_numbers=expand_numbers)
            if spoken:
                segments.append(
                    ProsodySegment(
                        kind="title",
                        text=spoken,
                        pause_before_ms=profile.pause_title_before_ms,
                        pause_after_ms=profile.pause_title_after_ms,
                        raw_text=first,
                    )
                )
            continue

        # 3. Epígrafe o cita en bloque (líneas que comienzan con '>')
        if all(ln.lstrip().startswith(">") for ln in lines):
            epigraph_text = " ".join(ln.lstrip(">").strip() for ln in lines)
            chunks = split_into_natural_chunks(
                prepare_for_tts(epigraph_text, engine=engine, expand_numbers=expand_numbers),
                max_chars=max_chars,
            )
            for idx, ch in enumerate(chunks):
                segments.append(
                    ProsodySegment(
                        kind="epigraph",
                        text=ch,
                        pause_before_ms=profile.pause_epigraph_before_ms if idx == 0 else 0,
                        pause_after_ms=profile.pause_epigraph_after_ms if idx == len(chunks) - 1 else profile.pause_sentence_ms,
                        raw_text=epigraph_text if idx == 0 else ch,
                    )
                )
            continue

        # 4. Bloque de diálogos con raya (—)
        if any(ln.lstrip().startswith(("—", "--", "– ")) for ln in lines):
            for ln in lines:
                raw_ln = ln.strip()
                if not raw_ln:
                    continue
                is_dial = raw_ln.startswith(("—", "--", "– "))
                spoken = prepare_for_tts(raw_ln, engine=engine, expand_numbers=expand_numbers)
                chunks = split_into_natural_chunks(spoken, max_chars=max_chars)
                for idx, ch in enumerate(chunks):
                    is_last = idx == len(chunks) - 1
                    segments.append(
                        ProsodySegment(
                            kind="dialogue" if is_dial else "paragraph",
                            text=ch,
                            pause_before_ms=0,
                            pause_after_ms=(
                                (profile.pause_dialogue_turn_ms if is_dial else profile.pause_paragraph_ms)
                                if is_last
                                else profile.pause_sentence_ms
                            ),
                            raw_text=raw_ln if idx == 0 else ch,
                        )
                    )
            continue

        # 5. Bloque de versos / poesía
        if _is_poetry_block(lines):
            for v_idx, ln in enumerate(lines):
                spoken = prepare_for_tts(ln.strip(), engine=engine, expand_numbers=expand_numbers)
                if not spoken:
                    continue
                is_last_verse = v_idx == len(lines) - 1
                segments.append(
                    ProsodySegment(
                        kind="verse",
                        text=spoken,
                        pause_before_ms=0,
                        pause_after_ms=profile.pause_paragraph_ms if is_last_verse else profile.pause_verse_ms,
                        raw_text=ln.strip(),
                    )
                )
            continue

        # 6. Párrafo narrativo estándar (unir líneas envueltas dentro del mismo párrafo)
        paragraph = " ".join(ln.strip() for ln in lines)
        spoken = prepare_for_tts(paragraph, engine=engine, expand_numbers=expand_numbers)
        chunks = split_into_natural_chunks(spoken, max_chars=max_chars)
        for idx, ch in enumerate(chunks):
            is_last = idx == len(chunks) - 1
            segments.append(
                ProsodySegment(
                    kind="paragraph",
                    text=ch,
                    pause_before_ms=0,
                    pause_after_ms=profile.pause_paragraph_ms if is_last else profile.pause_sentence_ms,
                    raw_text=paragraph if idx == 0 else ch,
                )
            )

    return segments


def render_locution_script(chapter_title: str, segments: List[ProsodySegment]) -> str:
    """Genera el guion de locución legible con anotaciones de pausas para archivo/revisión."""
    lines = [
        f"====================================================================",
        f"CAPÍTULO: {chapter_title}",
        f"Segmentos totales: {len(segments)}",
        f"====================================================================",
        "",
    ]
    kind_labels = {
        "title": "TÍTULO",
        "subtitle": "SUBTÍTULO",
        "epigraph": "EPÍGRAFE",
        "scene_break": "SALTO DE ESCENA",
        "dialogue": "DIÁLOGO",
        "verse": "VERSO",
        "paragraph": "NARRACIÓN",
        "script_line": "GUION",
    }
    for i, seg in enumerate(segments, 1):
        label = f"{{{seg.voice_tag}}}" if seg.voice_tag else kind_labels.get(seg.kind, seg.kind.upper())
        fx_note = f" [{seg.spatial_fx}]" if seg.spatial_fx else ""
        act_note = f" ({seg.acting_note})" if seg.acting_note else ""
        if seg.kind == "scene_break" or not seg.text.strip():
            lines.append(f"[{i:03d}] (SILENCIO) [pausa {seg.pause_before_ms + seg.pause_after_ms} ms]")
        else:
            pre = f"[pausa {seg.pause_before_ms} ms] " if seg.pause_before_ms else ""
            post = f" [pausa {seg.pause_after_ms} ms]" if seg.pause_after_ms else ""
            lines.append(f"[{i:03d}] ({label}{fx_note}{act_note}) {pre}{seg.text}{post}")
    lines.append("")
    return "\n".join(lines)
