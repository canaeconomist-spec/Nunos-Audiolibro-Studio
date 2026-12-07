"""Empaquetador comercial de audiolibros (.zip + reproductor HTML5 offline)."""

from __future__ import annotations

import html as html_lib
import json
import zipfile
from pathlib import Path
from typing import List, Optional

from .audio_mastering import probe_duration_seconds
from .config import BookMetadata
from .manuscript_loader import ensure_cover_copy, natural_sort_key, sanitize_filename
from .production import ProducedTrack, load_checkpoint, write_tracklist_file

TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "templates" / "reproductor_audiolibro.html"


def discover_produced_tracks(output_dir: Path) -> List[ProducedTrack]:
    """Descubre todas las pistas MP3 terminadas dentro de una carpeta Audiolibro."""
    ckpt = load_checkpoint(output_dir)
    by_filename = {
        info.get("filename"): info
        for info in ckpt.get("chapters", {}).values()
        if isinstance(info, dict) and info.get("filename")
    }

    mp3s = sorted(
        [p for p in output_dir.glob("*.mp3") if not p.name.endswith(".tmp.mp3")],
        key=lambda p: natural_sort_key(p.name),
    )
    tracks: List[ProducedTrack] = []
    for idx, mp3 in enumerate(mp3s, 1):
        info = by_filename.get(mp3.name, {})
        dur = float(info.get("duration_sec") or probe_duration_seconds(mp3))
        title = info.get("title") or mp3.stem.lstrip("0123456789_ ").replace("_", " ").strip() or f"Capítulo {idx}"
        tracks.append(
            ProducedTrack(
                index=int(info.get("index") or idx),
                title=title,
                filename=mp3.name,
                path=mp3,
                duration_sec=dur,
                voice_label=info.get("voice_label", "Nunos Audiolibro Studio"),
                word_count=int(info.get("word_count") or 0),
                resumed=True,
            )
        )
    tracks.sort(key=lambda t: t.index)
    return tracks


def render_offline_html_player(
    output_dir: Path,
    metadata: BookMetadata,
    tracks: List[ProducedTrack],
    cover_filename: Optional[str] = None,
) -> Path:
    """Genera reproductor_audiolibro.html listo para abrir offline o desde un QR."""
    if not TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"No se encontró la plantilla del reproductor: {TEMPLATE_PATH}")

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    payload = {
        "title": metadata.title or "Audiolibro",
        "author": metadata.author or "",
        "brand": metadata.brand or "Nunos Editorial",
        "year": metadata.year or "2026",
        "cover": cover_filename or "",
        "total_duration_sec": round(sum(t.duration_sec for t in tracks), 2),
        "tracks": [
            {
                "index": t.index,
                "title": t.title,
                "file": t.filename,
                "duration_sec": round(t.duration_sec, 2),
            }
            for t in tracks
        ],
    }

    safe_title = html_lib.escape(metadata.title or "Audiolibro")
    safe_json = json.dumps(payload, ensure_ascii=False, indent=2).replace("</", "<\\/")
    html = template.replace("__BOOK_TITLE__", safe_title).replace(
        "__AUDIOBOOK_JSON__",
        safe_json,
    )
    out_html = output_dir / "reproductor_audiolibro.html"
    out_html.write_text(html, encoding="utf-8")
    return out_html


def build_commercial_zip(
    output_dir: Path,
    metadata: BookMetadata,
    tracks: Optional[List[ProducedTrack]] = None,
    zip_filename: Optional[str] = None,
) -> Path:
    """Crea el Paquete Audiolibro Comercial (.zip) directamente en output_dir (Drive).

    Contiene:
    - Pistas MP3 numeradas con portada ID3v2.3 (`01_Prologo.mp3`, ...)
    - `portada.jpg` (si existe)
    - `lista_de_pistas.txt`
    - `guion_locucion.txt` (si existe)
    - `reproductor_audiolibro.html` (reproductor HTML5 offline autocontenido)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    track_list = tracks if tracks is not None else discover_produced_tracks(output_dir)
    if not track_list:
        raise ValueError(f"No hay pistas MP3 terminadas en {output_dir} para empaquetar.")

    # Asegurar portada.jpg
    cover_file = output_dir / "portada.jpg"
    if not cover_file.exists() and metadata.cover_path:
        ensure_cover_copy(metadata.cover_path, cover_file)
    has_cover = cover_file.exists()

    # Asegurar lista_de_pistas.txt actualizada
    tracklist_file = write_tracklist_file(output_dir, metadata, track_list)
    script_file = output_dir / "guion_locucion.txt"

    # Generar reproductor_audiolibro.html
    player_html = render_offline_html_player(
        output_dir=output_dir,
        metadata=metadata,
        tracks=track_list,
        cover_filename="portada.jpg" if has_cover else None,
    )

    safe_title = sanitize_filename(metadata.title or "Audiolibro", max_len=50)
    final_zip = output_dir / (zip_filename or f"Audiolibro_{safe_title}_Comercial.zip")
    tmp_zip = final_zip.with_suffix(".tmp.zip")

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for tr in track_list:
            if tr.path.exists():
                # MP3 ya está comprimido -> ZIP_STORED es mucho más rápido y sin pérdida
                zf.write(tr.path, arcname=tr.filename, compress_type=zipfile.ZIP_STORED)

        if has_cover:
            zf.write(cover_file, arcname="portada.jpg", compress_type=zipfile.ZIP_STORED)
        if tracklist_file.exists():
            zf.write(tracklist_file, arcname="lista_de_pistas.txt")
        if script_file.exists():
            zf.write(script_file, arcname="guion_locucion.txt")
        zf.write(player_html, arcname="reproductor_audiolibro.html")

    tmp_zip.replace(final_zip)
    return final_zip
