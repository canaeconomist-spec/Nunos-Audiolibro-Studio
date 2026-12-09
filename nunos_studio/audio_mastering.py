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


def apply_vocal_register_dsp(
    segment: AudioSegment,
    pitch_semitones: float = 0.0,
    tempo: float = 1.0,
    gain_db: float = 0.0,
    dsp_style: str = "none",
    spatial_fx: str = "",
) -> AudioSegment:
    """Aplica modelado acústico de estudio por registro vocal ({G}, {S}, {R}, {A}, {C}, etc.).

    Usa filtros nativos de ffmpeg (sin dependencias externas) para:
    - Cambio de tono en semitonos (ej. -3 st para Voz Cringe o -2 st para Grave).
    - Ajuste suave de tempo para motores sin parámetro nativo de velocidad (Chatterbox).
    - Texturas acústicas: susurro íntimo, voz nasal/gangosa Cringe, poseído, distancia/rejilla.
    """
    needs_pitch = abs(pitch_semitones) >= 0.15
    needs_tempo = abs(tempo - 1.0) >= 0.03
    needs_style = dsp_style not in ("", "none")
    needs_spatial = spatial_fx in ("distant", "metallic")
    needs_gain = abs(gain_db) >= 0.2

    if not (needs_pitch or needs_tempo or needs_style or needs_spatial or needs_gain):
        return segment

    # Si solo requiere ajuste de volumen, pydub es instantáneo
    if needs_gain and not (needs_pitch or needs_tempo or needs_style or needs_spatial):
        return segment.apply_gain(gain_db)

    sr = segment.frame_rate or 24000
    filters: List[str] = []

    if needs_pitch:
        pitch_clamped = max(-6.0, min(6.0, float(pitch_semitones)))
        ratio = 2.0 ** (pitch_clamped / 12.0)
        new_sr = max(8000, int(round(sr * ratio)))
        inv_ratio = max(0.5, min(2.0, 1.0 / ratio))
        filters.append(f"asetrate={new_sr},aresample={sr},atempo={inv_ratio:.4f}")

    if needs_tempo:
        t_clamped = max(0.75, min(1.30, float(tempo)))
        filters.append(f"atempo={t_clamped:.4f}")

    if dsp_style == "deep":
        filters.append("equalizer=f=160:t=q:w=1.0:g=3.0")
    elif dsp_style == "whisper":
        filters.append("highpass=f=220,equalizer=f=4800:t=q:w=1.2:g=3.5,acompressor=threshold=-22dB:ratio=3:attack=5:release=60")
    elif dsp_style == "possessed":
        filters.append("equalizer=f=900:t=q:w=2.0:g=3.0,aecho=0.8:0.72:35:0.18")
    elif dsp_style == "cringe":
        # Nasal/gangoso + ligera caja resonante + distancia inquietante
        filters.append("equalizer=f=1150:t=q:w=1.8:g=5.5,equalizer=f=520:t=q:w=1.4:g=2.5,aecho=0.8:0.7:45:0.16")
    elif dsp_style == "warm_elder":
        filters.append("lowpass=f=6200,equalizer=f=260:t=q:w=1.2:g=2.0")
    elif dsp_style == "strong":
        filters.append("acompressor=threshold=-16dB:ratio=2.5:attack=4:release=50")

    if spatial_fx == "distant":
        filters.append("highpass=f=240,lowpass=f=2600,aecho=0.8:0.7:65:0.22,volume=-3.5dB")
    elif spatial_fx == "metallic":
        filters.append("highpass=f=420,lowpass=f=3200,equalizer=f=1800:t=q:w=1.5:g=4.0")

    if needs_gain:
        filters.append(f"volume={gain_db:+.1f}dB")

    with tempfile.TemporaryDirectory(prefix="nunos_dsp_") as tmpdir:
        in_wav = Path(tmpdir) / "in.wav"
        out_wav = Path(tmpdir) / "out.wav"
        segment.export(in_wav, format="wav")
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(in_wav),
            "-af",
            ",".join(filters),
            "-ar",
            str(sr),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 200:
            return AudioSegment.from_wav(out_wav)

    return segment.apply_gain(gain_db) if needs_gain else segment


def mix_procedural_fan_ambience(
    track: AudioSegment,
    level_db: float = -32.0,
    clac_interval_sec: float = 11.0,
) -> AudioSegment:
    """Mezcla opcional de cama sutil de ventilador + clac mecánico exacto cada 11 s (100 % libre de derechos)."""
    sr = track.frame_rate or 24000
    total_sec = len(track) / 1000.0
    if total_sec < 1.5:
        return track

    # Generar un bucle limpio de exactamente 11.000 s (zumbido motor + aire suave + clac)
    n_loop = int(round(sr * clac_interval_sec))
    t = np.arange(n_loop, dtype=np.float32) / float(sr)

    # Zumbido suave de motor de ventilador (118 Hz + armónico 236 Hz + ligera oscilación)
    lfo = 1.0 + 0.08 * np.sin(2.0 * np.pi * 0.45 * t)
    hum = (0.35 * np.sin(2.0 * np.pi * 118.0 * t) + 0.14 * np.sin(2.0 * np.pi * 236.0 * t)) * lfo

    # Ruido de aire filtrado por media móvil (sonido cálido, nada áspero)
    rng = np.random.default_rng(11)
    white = rng.standard_normal(n_loop).astype(np.float32)
    kernel = np.ones(18, dtype=np.float32) / 18.0
    air = np.convolve(white, kernel, mode="same") * 0.55

    loop = hum + air

    # Pequeño "clac" mecánico exacto al segundo 10.75 del ciclo (15 ms de pulso amortiguado)
    clac_len = int(sr * 0.018)
    clac_pos = max(0, n_loop - int(sr * 0.25))
    tc = np.arange(clac_len, dtype=np.float32) / float(sr)
    clac_wave = np.exp(-tc * 240.0) * (
        0.9 * np.sin(2.0 * np.pi * 1450.0 * tc) + 0.5 * np.sin(2.0 * np.pi * 2900.0 * tc)
    )
    if clac_pos + clac_len < n_loop:
        loop[clac_pos : clac_pos + clac_len] += clac_wave.astype(np.float32) * 0.65

    # Normalizar el bucle y convertirlo a AudioSegment repetido
    peak = float(np.max(np.abs(loop))) or 1.0
    loop = (loop / peak) * 0.35
    loop_seg = numpy_to_audiosegment(loop, sr, target_sr=sr).apply_gain(level_db)

    repeats = int(total_sec // clac_interval_sec) + 2
    bed = (loop_seg * repeats)[: len(track)]
    bed = bed.fade_in(1200).fade_out(1500)
    return track.overlay(bed)


def assemble_prosodic_track(
    rendered_segments: List[Tuple[ProsodySegment, Optional[np.ndarray], int]],
    intro_silence_ms: int = 350,
    outro_silence_ms: int = 900,
    assembly_sr: int = 24000,
    segment_dsp_specs: Optional[List[Optional[dict]]] = None,
) -> AudioSegment:
    """Ensambla todos los segmentos con pausas reales, DSP vocal por registro, recorte y fades."""
    pieces: List[AudioSegment] = []
    if intro_silence_ms > 0:
        pieces.append(AudioSegment.silent(duration=intro_silence_ms, frame_rate=assembly_sr))

    for idx, (seg_meta, audio_arr, sr) in enumerate(rendered_segments):
        if seg_meta.pause_before_ms > 0:
            pieces.append(AudioSegment.silent(duration=seg_meta.pause_before_ms, frame_rate=assembly_sr))

        if seg_meta.kind != "scene_break" and audio_arr is not None and audio_arr.size > 0:
            clip = numpy_to_audiosegment(audio_arr, sr, target_sr=assembly_sr)
            clip = trim_dead_silence(clip)
            dsp = segment_dsp_specs[idx] if (segment_dsp_specs and idx < len(segment_dsp_specs)) else None
            if dsp:
                clip = apply_vocal_register_dsp(
                    clip,
                    pitch_semitones=float(dsp.get("pitch_semitones", 0.0)),
                    tempo=float(dsp.get("tempo", 1.0)),
                    gain_db=float(dsp.get("gain_db", 0.0)),
                    dsp_style=str(dsp.get("dsp_style", "none")),
                    spatial_fx=str(dsp.get("spatial_fx", "")),
                )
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
