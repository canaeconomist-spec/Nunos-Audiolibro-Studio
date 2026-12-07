"""Masterización de estudio editorial (pydub + ffmpeg 2-pass loudnorm + mutagen ID3v2.3).

Incluye:
- Recorte inteligente de silencios muertos sin cortar consonantes ni respiraciones suaves.
- Fades suaves anti-clic en cada transición de segmento.
- Ensamblaje con pausas prosódicas reales de precisión milimétrica.
- Normalización de sonoridad estándar para audiolibros (-16 LUFS / -1.0 dBTP / LRA 11).
- Codificación MP3 192 kbps (CBR) con etiquetas ID3v2.3 y portada incrustada.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from pydub import AudioSegment
from pydub.silence import detect_leading_silence

from .config import (
    BookMetadata,
    MASTER_CHANNELS,
    MASTER_LRA,
    MASTER_MP3_BITRATE,
    MASTER_SAMPLE_RATE,
    MASTER_TARGET_LUFS,
    MASTER_TRUE_PEAK_DB,
)
from .text_processing import ProsodySegment


def numpy_to_audiosegment(audio: np.ndarray, sample_rate: int, target_sr: int = 24000) -> AudioSegment:
    """Convierte un vector float32 [-1, 1] mono a AudioSegment PCM 16-bit."""
    if audio.size == 0:
        return AudioSegment.silent(duration=50, frame_rate=target_sr)

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=0)
    # Quitar offset DC y evitar clipping duro antes de cuantizar
    arr = arr - float(np.mean(arr))
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.99:
        arr = arr * (0.98 / peak)

    pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    seg = AudioSegment(
        data=pcm16.tobytes(),
        sample_width=2,
        frame_rate=int(sample_rate),
        channels=1,
    )
    if seg.frame_rate != target_sr:
        seg = seg.set_frame_rate(target_sr)
    return seg


def trim_dead_silence(
    segment: AudioSegment,
    silence_thresh_db: float = -46.0,
    keep_margin_ms: int = 28,
) -> AudioSegment:
    """Recorta silencios muertos al inicio y final preservando una respiración natural."""
    if len(segment) <= 120:
        return segment
    start_trim = detect_leading_silence(segment, silence_threshold=silence_thresh_db, chunk_size=10)
    end_trim = detect_leading_silence(segment.reverse(), silence_threshold=silence_thresh_db, chunk_size=10)

    start_idx = max(0, start_trim - keep_margin_ms)
    end_idx = len(segment) - max(0, end_trim - keep_margin_ms)
    if end_idx - start_idx < 80:
        return segment
    return segment[start_idx:end_idx]


def apply_anticlick_fades(segment: AudioSegment, fade_in_ms: int = 12, fade_out_ms: int = 18) -> AudioSegment:
    """Aplica fades suaves para eliminar clics o saltos de fase entre frases."""
    dur = len(segment)
    if dur <= 40:
        return segment
    fi = min(fade_in_ms, dur // 4)
    fo = min(fade_out_ms, dur // 4)
    return segment.fade_in(fi).fade_out(fo)


def assemble_prosodic_track(
    rendered_segments: List[Tuple[ProsodySegment, Optional[np.ndarray], int]],
    intro_silence_ms: int = 350,
    outro_silence_ms: int = 900,
    assembly_sr: int = 24000,
) -> AudioSegment:
    """Ensambla todos los segmentos con pausas reales, recorte de silencios y fades anti-clic."""
    pieces: List[AudioSegment] = []
    if intro_silence_ms > 0:
        pieces.append(AudioSegment.silent(duration=intro_silence_ms, frame_rate=assembly_sr))

    for seg_meta, audio_arr, sr in rendered_segments:
        if seg_meta.pause_before_ms > 0:
            pieces.append(AudioSegment.silent(duration=seg_meta.pause_before_ms, frame_rate=assembly_sr))

        if seg_meta.kind != "scene_break" and audio_arr is not None and audio_arr.size > 0:
            clip = numpy_to_audiosegment(audio_arr, sr, target_sr=assembly_sr)
            clip = trim_dead_silence(clip)
            clip = apply_anticlick_fades(clip)
            pieces.append(clip)

        if seg_meta.pause_after_ms > 0:
            pieces.append(AudioSegment.silent(duration=seg_meta.pause_after_ms, frame_rate=assembly_sr))

    if outro_silence_ms > 0:
        pieces.append(AudioSegment.silent(duration=outro_silence_ms, frame_rate=assembly_sr))

    if not pieces:
        return AudioSegment.silent(duration=500, frame_rate=assembly_sr)

    track = pieces[0]
    for p in pieces[1:]:
        track += p
    return track


def _extract_loudnorm_json(stderr_text: str) -> Optional[dict]:
    """Extrae el bloque JSON de medición EBU R128 de la salida stderr de ffmpeg."""
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_text, flags=re.DOTALL)
    if not matches:
        return None
    try:
        return json.loads(matches[-1])
    except json.JSONDecodeError:
        return None


def master_to_mp3(
    track: AudioSegment,
    output_mp3: Path,
    target_lufs: float = MASTER_TARGET_LUFS,
    true_peak_db: float = MASTER_TRUE_PEAK_DB,
    lra: float = MASTER_LRA,
    bitrate: str = MASTER_MP3_BITRATE,
    sample_rate: int = MASTER_SAMPLE_RATE,
    channels: int = MASTER_CHANNELS,
) -> Path:
    """Masteriza a -16 LUFS / -1 dBTP (2-pass EBU R128) y exporta MP3 192 kbps."""
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = output_mp3.with_suffix(".tmp.mp3")

    with tempfile.TemporaryDirectory(prefix="nunos_master_") as tmpdir:
        raw_wav = Path(tmpdir) / "raw.wav"
        track.export(raw_wav, format="wav")

        # Filtro base: elimina retumbes subgraves (<65 Hz) sin afectar calidez vocal
        pre_filter = "highpass=f=65"
        pass1_af = f"{pre_filter},loudnorm=I={target_lufs}:TP={true_peak_db}:LRA={lra}:print_format=json"

        # Pasada 1: medición exacta de sonoridad integrada y true peak
        p1 = subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_wav), "-af", pass1_af, "-f", "null", "-"],
            capture_output=True,
            text=True,
        )
        measured = _extract_loudnorm_json(p1.stderr) if p1.returncode == 0 else None

        # Verificar que los valores medidos sean finitos (clips muy cortos pueden devolver -inf)
        use_linear = False
        if measured:
            try:
                vals = [
                    float(measured["input_i"]),
                    float(measured["input_tp"]),
                    float(measured["input_lra"]),
                    float(measured["input_thresh"]),
                    float(measured["target_offset"]),
                ]
                use_linear = all(np.isfinite(v) and v > -65.0 for v in vals[:1]) and all(np.isfinite(v) for v in vals)
            except Exception:
                use_linear = False

        if use_linear and measured:
            pass2_af = (
                f"{pre_filter},"
                f"loudnorm=I={target_lufs}:TP={true_peak_db}:LRA={lra}:"
                f"measured_I={measured['input_i']}:"
                f"measured_TP={measured['input_tp']}:"
                f"measured_LRA={measured['input_lra']}:"
                f"measured_thresh={measured['input_thresh']}:"
                f"offset={measured['target_offset']}:"
                f"linear=true:print_format=summary"
            )
        else:
            pass2_af = f"{pre_filter},loudnorm=I={target_lufs}:TP={true_peak_db}:LRA={lra}"

        # Pasada 2: renderizado de estudio a MP3 192 kbps CBR 44.1 kHz
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_wav),
            "-af",
            pass2_af,
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-c:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            "-id3v2_version",
            "3",
            str(tmp_mp3),
        ]
        p2 = subprocess.run(cmd, capture_output=True, text=True)
        if p2.returncode != 0 or not tmp_mp3.exists():
            raise RuntimeError(f"Error en masterización ffmpeg: {p2.stderr[-500:]}")

    # Escritura atómica en destino (crucial para guardado seguro en Google Drive)
    tmp_mp3.replace(output_mp3)
    return output_mp3


def write_id3_tags(
    mp3_path: Path,
    metadata: BookMetadata,
    track_title: str,
    track_number: int,
    total_tracks: int,
    narrator_label: Optional[str] = None,
) -> None:
    """Incrusta etiquetas ID3v2.3 completas y la portada del libro en el MP3."""
    from mutagen.id3 import (
        APIC,
        COMM,
        ID3,
        ID3NoHeaderError,
        TALB,
        TCOM,
        TCON,
        TDRC,
        TIT2,
        TPE1,
        TPE2,
        TPUB,
        TRCK,
    )

    try:
        tags = ID3(str(mp3_path))
    except ID3NoHeaderError:
        tags = ID3()

    tags.delall("APIC")
    tags["TIT2"] = TIT2(encoding=3, text=track_title)
    tags["TPE1"] = TPE1(encoding=3, text=metadata.author or "Autor")
    tags["TPE2"] = TPE2(encoding=3, text=metadata.brand or "Nunos Editorial")
    tags["TALB"] = TALB(encoding=3, text=metadata.title or "Audiolibro")
    tags["TRCK"] = TRCK(encoding=3, text=f"{track_number:02d}/{total_tracks:02d}")
    tags["TCON"] = TCON(encoding=3, text=metadata.genre or "Audiobook")
    tags["TDRC"] = TDRC(encoding=3, text=str(metadata.year or "2026"))
    tags["TPUB"] = TPUB(encoding=3, text=metadata.brand or "Nunos Editorial")
    tags["TCOM"] = TCOM(encoding=3, text=narrator_label or metadata.narrator or "Nunos Audiolibro Studio")
    tags["COMM"] = COMM(
        encoding=3,
        lang="spa",
        desc="Nunos Studio",
        text="Producido con Nunos Audiolibro Studio (-16 LUFS / 192 kbps)",
    )

    if metadata.cover_path and Path(metadata.cover_path).exists():
        cover_file = Path(metadata.cover_path)
        mime = "image/png" if cover_file.suffix.lower() == ".png" else "image/jpeg"
        img_bytes = cover_file.read_bytes()
        tags.add(
            APIC(
                encoding=3,
                mime=mime,
                type=3,  # Front Cover
                desc="Portada",
                data=img_bytes,
            )
        )

    # ID3v2.3 garantiza compatibilidad universal con reproductores, móviles y plataformas
    tags.save(str(mp3_path), v2_version=3)


def probe_duration_seconds(audio_path: Path) -> float:
    """Obtiene la duración exacta en segundos de un archivo MP3/WAV con ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip():
        try:
            return float(res.stdout.strip())
        except ValueError:
            pass
    try:
        return len(AudioSegment.from_file(audio_path)) / 1000.0
    except Exception:
        return 0.0


def format_duration(seconds: float) -> str:
    """Formatea segundos como MM:SS o HH:MM:SS."""
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"
