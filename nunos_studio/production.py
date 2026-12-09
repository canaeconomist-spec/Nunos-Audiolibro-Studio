"""Pipeline de producción de audiolibros con guardado inmediato en Drive y reanudación segura.

Características:
- Laboratorio rápido (5-10 s) y cápsula promocional MP3 con portada ID3.
- Producción de un solo capítulo o libro completo con barra de progreso en vivo.
- Guardado atómico en .../Audiolibro dentro de Google Drive tras cada capítulo.
- Checkpoint persistente (`estado_produccion.json`) para reanudar libros largos sin perder avance.
- Asignación flexible de distinta voz/motor por capítulo.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .audio_mastering import (
    assemble_prosodic_track,
    format_duration,
    master_to_mp3,
    mix_procedural_fan_ambience,
    probe_duration_seconds,
    write_id3_tags,
)
from .config import BookMetadata, ChapterData, LOCAL_WORK_DIR, VoiceSpec
from .engines import EngineManager
from .manuscript_loader import ensure_cover_copy, sanitize_filename
from .script_parser import (
    detect_dramatic_script,
    parse_dramatic_script_to_segments,
    resolve_voice_for_tag,
)
from .text_processing import (
    ProsodySegment,
    parse_chapter_to_segments,
    render_locution_script,
)

CHECKPOINT_FILENAME = "estado_produccion.json"

ProgressCallback = Callable[[float, str], None]


@dataclass
class ProducedTrack:
    index: int
    title: str
    filename: str
    path: Path
    duration_sec: float
    voice_label: str
    word_count: int
    resumed: bool = False


@dataclass
class ProductionReport:
    output_dir: Path
    tracks: List[ProducedTrack] = field(default_factory=list)
    total_duration_sec: float = 0.0
    resumed_count: int = 0
    generated_count: int = 0
    tracklist_path: Optional[Path] = None
    script_path: Optional[Path] = None
    cover_path: Optional[Path] = None
    elapsed_sec: float = 0.0


def _chapter_signature(chapter: ChapterData, voice: VoiceSpec, profile_key: str) -> str:
    """Firma determinista del contenido + voz + perfil para validar reanudación."""
    payload = "|".join(
        [
            chapter.title.strip(),
            chapter.text.strip(),
            voice.engine,
            voice.voice_id,
            voice.chatterbox_model,
            str(voice.audio_prompt_path or ""),
            profile_key,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_checkpoint(output_dir: Path) -> Dict[str, dict]:
    ckpt_file = output_dir / CHECKPOINT_FILENAME
    if not ckpt_file.exists():
        return {"chapters": {}}
    try:
        data = json.loads(ckpt_file.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "chapters" in data:
            return data
    except Exception:
        pass
    return {"chapters": {}}


def save_checkpoint(output_dir: Path, state: Dict[str, dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = output_dir / CHECKPOINT_FILENAME
    tmp = output_dir / f"{CHECKPOINT_FILENAME}.tmp"
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(ckpt_file)


def chapter_mp3_filename(index: int, title: str) -> str:
    return f"{index:02d}_{sanitize_filename(title, max_len=50)}.mp3"


def _render_segments_with_expression(
    segments: List[ProsodySegment],
    base_voice: VoiceSpec,
    profile_key: str,
    engine_manager: EngineManager,
    is_dramatic: bool = False,
    cast_mode: str = "multicast",
    custom_character_voices: Optional[Dict[str, VoiceSpec]] = None,
    apply_register_dsp: bool = True,
    step_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[List[Tuple[ProsodySegment, Optional[np.ndarray], int]], List[Optional[dict]]]:
    """Sintetiza todos los segmentos aplicando cambios de voz y DSP acústico cuando es guion dramatizado."""
    rendered: List[Tuple[ProsodySegment, Optional[np.ndarray], int]] = []
    dsp_specs: List[Optional[dict]] = []
    total = max(1, len(segments))

    for idx, seg in enumerate(segments):
        if seg.kind == "scene_break" or not seg.text.strip():
            rendered.append((seg, None, 24000))
            dsp_specs.append(None)
            continue

        if is_dramatic and seg.voice_tag:
            seg_voice, preset = resolve_voice_for_tag(
                tag=seg.voice_tag,
                base_voice=base_voice,
                cast_mode=cast_mode,
                custom_character_voices=custom_character_voices,
            )
            if step_cb:
                step_cb(idx, total, f"{{{seg.voice_tag}}} {preset.name} ({seg_voice.engine})")
            audio, sr = engine_manager.synthesize_segment(seg.text, seg_voice, profile_key=profile_key)

            dsp: Optional[dict] = None
            if apply_register_dsp:
                is_single_char = (
                    cast_mode == "single_narrator"
                    and preset.role == "character"
                    and not (custom_character_voices and seg.voice_tag in custom_character_voices)
                )
                pitch = preset.single_narrator_pitch if is_single_char else preset.pitch_semitones
                # Chatterbox no tiene speed nativo -> aplicar tempo sutil en ffmpeg según el registro
                tempo = preset.speed_multiplier if seg_voice.engine == "chatterbox" else 1.0
                dsp = {
                    "pitch_semitones": pitch,
                    "tempo": tempo,
                    "gain_db": preset.gain_db,
                    "dsp_style": preset.dsp_style,
                    "spatial_fx": seg.spatial_fx,
                }
            rendered.append((seg, audio, sr))
            dsp_specs.append(dsp)
        else:
            if step_cb:
                step_cb(idx, total, base_voice.resolved_label())
            audio, sr = engine_manager.synthesize_segment(seg.text, base_voice, profile_key=profile_key)
            rendered.append((seg, audio, sr))
            dsp_specs.append({"spatial_fx": seg.spatial_fx} if seg.spatial_fx else None)

    return rendered, dsp_specs


def synthesize_quick_sample(
    text: str,
    voice: VoiceSpec,
    profile_key: str,
    engine_manager: EngineManager,
    metadata: Optional[BookMetadata] = None,
    capsule_title: str = "Muestra promocional",
    output_path: Optional[Path] = None,
    expand_numbers: bool = True,
    cast_mode: str = "multicast",
    custom_character_voices: Optional[Dict[str, VoiceSpec]] = None,
    apply_register_dsp: bool = True,
    add_fan_ambience: bool = False,
    fan_level_db: float = -33.0,
) -> Tuple[Path, float, str]:
    """Genera una prueba rápida o cápsula MP3 promocional (soporta guiones expresivos con {TAG} y [p])."""
    is_dramatic = detect_dramatic_script(text)
    if is_dramatic:
        segments = parse_dramatic_script_to_segments(
            text=text,
            engine=voice.engine,
            chapter_title=None,
            read_title_aloud=False,
            expand_numbers=expand_numbers,
        )
    else:
        segments = parse_chapter_to_segments(
            text=text,
            profile_key=profile_key,
            engine=voice.engine,
            chapter_title=None,
            read_title_aloud=False,
            expand_numbers=expand_numbers,
        )
    if not segments:
        raise ValueError("Escribe o pega al menos una frase para generar la muestra.")

    rendered, dsp_specs = _render_segments_with_expression(
        segments=segments,
        base_voice=voice,
        profile_key=profile_key,
        engine_manager=engine_manager,
        is_dramatic=is_dramatic,
        cast_mode=cast_mode,
        custom_character_voices=custom_character_voices,
        apply_register_dsp=apply_register_dsp,
    )

    track = assemble_prosodic_track(
        rendered,
        intro_silence_ms=220,
        outro_silence_ms=450,
        segment_dsp_specs=dsp_specs,
    )
    if add_fan_ambience:
        track = mix_procedural_fan_ambience(track, level_db=fan_level_db)

    out_mp3 = output_path or (
        LOCAL_WORK_DIR
        / "quick_lab"
        / f"muestra_{voice.engine}_{int(time.time())}.mp3"
    )
    master_to_mp3(track, out_mp3)

    meta = metadata or BookMetadata(title=capsule_title)
    write_id3_tags(
        mp3_path=out_mp3,
        metadata=meta,
        track_title=capsule_title,
        track_number=1,
        total_tracks=1,
        narrator_label=voice.resolved_label(),
    )
    dur = probe_duration_seconds(out_mp3)
    script_preview = render_locution_script(capsule_title, segments)
    return out_mp3, dur, script_preview


def produce_audiobook(
    chapters: List[ChapterData],
    metadata: BookMetadata,
    default_voice: VoiceSpec,
    profile_key: str,
    output_dir: Path,
    engine_manager: EngineManager,
    chapter_voices: Optional[Dict[int, VoiceSpec]] = None,
    selected_indices: Optional[List[int]] = None,
    resume: bool = True,
    read_titles_aloud: bool = True,
    expand_numbers: bool = True,
    cast_mode: str = "multicast",
    custom_character_voices: Optional[Dict[str, VoiceSpec]] = None,
    apply_register_dsp: bool = True,
    add_fan_ambience: bool = False,
    fan_base_level_db: float = -34.0,
    progress_cb: Optional[ProgressCallback] = None,
) -> ProductionReport:
    """Produce uno o varios capítulos/episodios guardando cada MP3 inmediatamente en Drive.

    Soporta tanto libros narrativos estándar como guiones dramatizados expresivos con
    códigos `{N}/{G}/{R}/{F}/{S}/{A}/{L}/{C}/{M}/{CH}/{AU}/{Q}/{B}` y pausas `[p]/[pp]/[ppp]`.
    """
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = ProductionReport(output_dir=output_dir)

    # Preparar portada limpia dentro de la carpeta Audiolibro
    cover_dest = ensure_cover_copy(metadata.cover_path, output_dir / "portada.jpg")
    effective_meta = BookMetadata(
        title=metadata.title,
        author=metadata.author,
        narrator=metadata.narrator,
        brand=metadata.brand,
        year=metadata.year,
        genre=metadata.genre,
        language=metadata.language,
        description=metadata.description,
        cover_path=str(cover_dest) if cover_dest else metadata.cover_path,
    )
    report.cover_path = cover_dest

    ckpt = load_checkpoint(output_dir)
    ckpt.setdefault("book_title", effective_meta.title)
    ckpt.setdefault("author", effective_meta.author)
    ckpt.setdefault("chapters", {})

    voice_map = chapter_voices or {}
    target_chapters = (
        [ch for ch in chapters if ch.index in set(selected_indices)]
        if selected_indices
        else list(chapters)
    )
    if not target_chapters:
        raise ValueError("No hay capítulos seleccionados para producir.")

    total_book_tracks = len(chapters)
    total_targets = len(target_chapters)
    all_scripts: List[str] = []

    for pos, ch in enumerate(target_chapters):
        ch_voice = ch.voice_override or voice_map.get(ch.index) or default_voice
        filename = chapter_mp3_filename(ch.index, ch.title)
        mp3_path = output_dir / filename
        sig = _chapter_signature(ch, ch_voice, profile_key)
        ckpt_key = str(ch.index)

        is_dramatic = ch.is_dramatic_script or detect_dramatic_script(ch.text)
        if is_dramatic:
            segments = parse_dramatic_script_to_segments(
                text=ch.text,
                engine=ch_voice.engine,
                chapter_title=ch.title,
                read_title_aloud=read_titles_aloud,
                expand_numbers=expand_numbers,
            )
        else:
            segments = parse_chapter_to_segments(
                text=ch.text,
                profile_key=profile_key,
                engine=ch_voice.engine,
                chapter_title=ch.title,
                read_title_aloud=read_titles_aloud,
                expand_numbers=expand_numbers,
            )
        all_scripts.append(render_locution_script(f"{ch.index:02d}. {ch.title}", segments))

        # Verificar si ya existe un capítulo completo válido para reanudar sin regenerar
        prev_info = ckpt["chapters"].get(ckpt_key, {})
        existing_file = output_dir / prev_info.get("filename", filename)
        can_resume = (
            resume
            and existing_file.exists()
            and existing_file.stat().st_size > 12_000
            and (prev_info.get("status") == "done" or existing_file == mp3_path)
        )

        if can_resume:
            dur = float(prev_info.get("duration_sec") or probe_duration_seconds(existing_file))
            report.tracks.append(
                ProducedTrack(
                    index=ch.index,
                    title=ch.title,
                    filename=existing_file.name,
                    path=existing_file,
                    duration_sec=dur,
                    voice_label=prev_info.get("voice_label", ch_voice.resolved_label()),
                    word_count=ch.word_count,
                    resumed=True,
                )
            )
            report.resumed_count += 1
            if progress_cb:
                progress_cb(
                    (pos + 1) / total_targets,
                    f"Reanudado (ya existía): {existing_file.name} ({format_duration(dur)})",
                )
            continue

        # Sintetizar cada segmento del capítulo/episodio con progreso en vivo
        def _seg_step(s_idx: int, n_segs: int, voice_desc: str):
            if progress_cb:
                frac = (pos + (s_idx / n_segs) * 0.9) / total_targets
                progress_cb(
                    frac,
                    f"Ep./Cap. {ch.index}/{total_book_tracks} «{ch.title}» — "
                    f"bloque {s_idx + 1}/{n_segs} ({voice_desc})",
                )

        rendered, dsp_specs = _render_segments_with_expression(
            segments=segments,
            base_voice=ch_voice,
            profile_key=profile_key,
            engine_manager=engine_manager,
            is_dramatic=is_dramatic,
            cast_mode=cast_mode,
            custom_character_voices=custom_character_voices,
            apply_register_dsp=apply_register_dsp,
            step_cb=_seg_step,
        )

        if progress_cb:
            progress_cb(
                (pos + 0.93) / total_targets,
                f"Masterizando -16 LUFS / 192 kbps: {filename}...",
            )

        assembled = assemble_prosodic_track(rendered, segment_dsp_specs=dsp_specs)
        if add_fan_ambience:
            # Sube sutilmente por acto (+0.5 dB por episodio, tope -26 dB)
            ep_fan_db = min(-26.0, float(fan_base_level_db) + (ch.index - 1) * 0.55)
            assembled = mix_procedural_fan_ambience(assembled, level_db=ep_fan_db)

        master_to_mp3(assembled, mp3_path)
        voice_summary = (
            f"Guion Expresivo ({cast_mode}) · {ch_voice.resolved_label()}"
            if is_dramatic
            else ch_voice.resolved_label()
        )
        write_id3_tags(
            mp3_path=mp3_path,
            metadata=effective_meta,
            track_title=ch.title,
            track_number=ch.index,
            total_tracks=total_book_tracks,
            narrator_label=voice_summary,
        )
        dur = probe_duration_seconds(mp3_path)

        # Guardar checkpoint inmediatamente tras cada capítulo (protección ante pausas de Colab)
        ckpt["chapters"][ckpt_key] = {
            "index": ch.index,
            "title": ch.title,
            "filename": filename,
            "duration_sec": round(dur, 2),
            "word_count": ch.word_count,
            "voice_label": voice_summary,
            "signature": sig,
            "status": "done",
            "completed_at": datetime.now().isoformat(timespec="seconds"),
        }
        save_checkpoint(output_dir, ckpt)

        report.tracks.append(
            ProducedTrack(
                index=ch.index,
                title=ch.title,
                filename=filename,
                path=mp3_path,
                duration_sec=dur,
                voice_label=voice_summary,
                word_count=ch.word_count,
                resumed=False,
            )
        )
        report.generated_count += 1

        if progress_cb:
            progress_cb(
                (pos + 1) / total_targets,
                f"Guardado en Drive: {filename} ({format_duration(dur)})",
            )

    # Ordenar pistas por índice y guardar guion_locucion.txt y lista_de_pistas.txt
    report.tracks.sort(key=lambda t: t.index)
    report.total_duration_sec = sum(t.duration_sec for t in report.tracks)
    report.elapsed_sec = time.time() - t0

    script_path = output_dir / "guion_locucion.txt"
    script_header = (
        f"GUION DE LOCUCIÓN — {effective_meta.title}\n"
        f"Autor: {effective_meta.author} | Sello: {effective_meta.brand}\n"
        f"Perfil de ritmo: {profile_key}\n\n"
    )
    script_path.write_text(script_header + "\n".join(all_scripts), encoding="utf-8")
    report.script_path = script_path

    tracklist_path = write_tracklist_file(output_dir, effective_meta, report.tracks)
    report.tracklist_path = tracklist_path
    return report


def write_tracklist_file(
    output_dir: Path,
    metadata: BookMetadata,
    tracks: List[ProducedTrack],
) -> Path:
    """Genera lista_de_pistas.txt legible para distribución y archivo editorial."""
    total_sec = sum(t.duration_sec for t in tracks)
    lines = [
        f"AUDIOLIBRO: {metadata.title}",
        f"AUTOR: {metadata.author}",
        f"SELLO / MARCA: {metadata.brand}",
        f"AÑO: {metadata.year}",
        f"PISTAS TOTALES: {len(tracks)}",
        f"DURACIÓN TOTAL: {format_duration(total_sec)}",
        "MASTERIZACIÓN: -16 LUFS / -1 dBTP · MP3 192 kbps · ID3v2.3 con portada",
        "",
        "LISTA DE PISTAS",
        "--------------------------------------------------------------------",
    ]
    for t in tracks:
        lines.append(
            f"{t.index:02d}. {t.title}  [{format_duration(t.duration_sec)}]  -> {t.filename}  ({t.voice_label})"
        )
    lines.append("")
    out = output_dir / "lista_de_pistas.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
