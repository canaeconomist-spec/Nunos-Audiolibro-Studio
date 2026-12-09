"""Integración con Google Drive (Nunos Editorial Workspace) y carga de manuscritos.

Soporta:
- Navegación jerárquica: Nunos Editorial Workspace / Marcas / {Marca} / {Proyecto} / {Obra}
- Archivos .txt / .md (con detección automática de capítulos)
- Archivos .epub (lector limpio en Python puro + BeautifulSoup, sin dependencias AGPL)
- Carpetas con capítulos numerados (.txt / .md)
- Detección automática de portada (portada.jpg/png, cover.jpg/png o portada embebida en .epub)
- Detección de muestras de voz de referencia en Drive (.wav/.mp3/.m4a/.flac)
"""

from __future__ import annotations

import os
import posixpath
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from bs4 import BeautifulSoup

from .config import (
    BookMetadata,
    ChapterData,
    DEFAULT_AUDIOBOOK_SUBDIR,
    DEFAULT_BRANDS_SUBDIR,
    DEFAULT_DRIVE_MOUNT,
    DEFAULT_VOICES_SUBDIR,
    DEFAULT_WORKSPACE_DIRNAME,
    LOCAL_WORK_DIR,
)
from .script_parser import detect_dramatic_script, load_docx_file

# Archivos que nunca deben leerse como capítulos del manuscrito
_IGNORED_FILENAMES = {
    "readme.md",
    "readme.txt",
    "lista_de_pistas.txt",
    "guion_locucion.txt",
    "notas.txt",
    "license.txt",
}

_COVER_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
_AUDIO_REF_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}

_CHAPTER_HEADING_RE = re.compile(
    r"^(?:#{1,2}\s+.+|"
    r"(?:cap[ií]tulo|pr[oó]logo|ep[ií]logo|introducci[oó]n|prefacio|"
    r"dedicatoria|agradecimientos|parte|libro|interludio|nota\s+del\s+autor)\b[^\n]{0,80}|"
    r"[IVXLCDM]{1,7}\.?)$",
    re.IGNORECASE,
)


@dataclass
class LoadedWork:
    """Resultado completo al cargar una obra desde Drive, archivo subido o texto libre."""

    chapters: List[ChapterData]
    metadata: BookMetadata
    output_dir: Path
    source_summary: str
    discovered_cover: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


def natural_sort_key(text: str) -> List[object]:
    """Ordenamiento natural (ej. 1, 2, 10 en lugar de 1, 10, 2)."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def sanitize_filename(name: str, max_len: int = 60) -> str:
    """Genera un nombre de archivo seguro y legible (ej. 01_Prologo)."""
    import unicodedata

    nfkd = unicodedata.normalize("NFKD", name)
    ascii_str = "".join(c for c in nfkd if not unicodedata.combining(c))
    ascii_str = re.sub(r"[^A-Za-z0-9]+", "_", ascii_str).strip("_")
    return (ascii_str or "Capitulo")[:max_len]


# ---------------------------------------------------------------------------
# Explorador de Google Drive (Nunos Editorial Workspace)
# ---------------------------------------------------------------------------

def get_workspace_root(custom_root: Optional[str] = None) -> Path:
    """Devuelve la ruta raíz de Nunos Editorial Workspace en Drive."""
    if custom_root:
        return Path(custom_root).expanduser()
    env_root = os.environ.get("NUNOS_WORKSPACE_ROOT")
    if env_root:
        return Path(env_root).expanduser()
    return DEFAULT_DRIVE_MOUNT / DEFAULT_WORKSPACE_DIRNAME


def is_drive_mounted(workspace_root: Optional[Path] = None) -> bool:
    root = workspace_root or get_workspace_root()
    return root.exists() or DEFAULT_DRIVE_MOUNT.exists()


def _list_subdirs(path: Path) -> List[str]:
    if not path.exists() or not path.is_dir():
        return []
    dirs = [
        p.name
        for p in path.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name != DEFAULT_AUDIOBOOK_SUBDIR
    ]
    return sorted(dirs, key=natural_sort_key)


def list_brands(workspace_root: Optional[Path] = None) -> List[str]:
    root = workspace_root or get_workspace_root()
    return _list_subdirs(root / DEFAULT_BRANDS_SUBDIR)


def list_projects(brand: str, workspace_root: Optional[Path] = None) -> List[str]:
    if not brand:
        return []
    root = workspace_root or get_workspace_root()
    return _list_subdirs(root / DEFAULT_BRANDS_SUBDIR / brand)


def list_works(brand: str, project: str, workspace_root: Optional[Path] = None) -> List[str]:
    if not brand or not project:
        return []
    root = workspace_root or get_workspace_root()
    return _list_subdirs(root / DEFAULT_BRANDS_SUBDIR / brand / project)


def get_work_dir(brand: str, project: str, work: str, workspace_root: Optional[Path] = None) -> Path:
    root = workspace_root or get_workspace_root()
    return root / DEFAULT_BRANDS_SUBDIR / brand / project / work


def list_drive_voice_references(
    workspace_root: Optional[Path] = None,
    work_dir: Optional[Path] = None,
) -> List[Tuple[str, str]]:
    """Lista grabaciones de voz de referencia en Drive (.wav/.mp3/.m4a/.flac)."""
    root = workspace_root or get_workspace_root()
    search_dirs = [root / DEFAULT_VOICES_SUBDIR]
    if work_dir and work_dir.exists():
        search_dirs.append(work_dir)
        search_dirs.append(work_dir / DEFAULT_VOICES_SUBDIR)

    found: List[Tuple[str, str]] = []
    seen = set()
    for d in search_dirs:
        if not d.exists() or not d.is_dir():
            continue
        for f in sorted(d.iterdir(), key=lambda p: natural_sort_key(p.name)):
            if f.is_file() and f.suffix.lower() in _AUDIO_REF_EXTENSIONS and str(f) not in seen:
                seen.add(str(f))
                rel = f.name if d == root / DEFAULT_VOICES_SUBDIR else f"{d.name}/{f.name}"
                found.append((rel, str(f)))
    return found


def find_cover_in_dir(directory: Path) -> Optional[str]:
    """Busca una portada probable en la carpeta de la obra (o subcarpeta Portada/Cover)."""
    if not directory.exists():
        return None

    candidates: List[Path] = []
    search_dirs = [directory]
    for sub_name in ("Portada", "portada", "Cover", "cover", "Arte", "Imagenes"):
        sub = directory / sub_name
        if sub.is_dir():
            search_dirs.append(sub)

    for d in search_dirs:
        for p in d.iterdir():
            if p.is_file() and p.suffix.lower() in _COVER_EXTENSIONS:
                candidates.append(p)

    if not candidates:
        return None

    # Priorizar archivos cuyo nombre contenga 'portada' o 'cover'
    def _priority(p: Path) -> Tuple[int, str]:
        low = p.stem.lower()
        if "portada" in low or "cover" in low:
            return (0, p.name.lower())
        return (1, p.name.lower())

    candidates.sort(key=_priority)
    return str(candidates[0])


# ---------------------------------------------------------------------------
# Lectores de manuscritos (.txt / .md, .epub, carpeta de capítulos)
# ---------------------------------------------------------------------------

def split_text_into_chapters(raw_text: str, default_title: str = "Capítulo 1") -> List[ChapterData]:
    """Divide un texto largo (.txt/.md o pegado) en capítulos si tiene encabezados claros."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    lines = text.splitlines()
    split_indices: List[Tuple[int, str]] = []

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        prev_blank = i == 0 or not lines[i - 1].strip()
        next_blank = i == len(lines) - 1 or not lines[i + 1].strip()
        if prev_blank and _CHAPTER_HEADING_RE.match(stripped):
            # Evitar falsos positivos en líneas cortas dentro de un poema salvo si tienen '#'
            if stripped.startswith("#") or next_blank or len(stripped) <= 65:
                clean_title = stripped.lstrip("#").strip()
                split_indices.append((i, clean_title))

    # Si no hay suficientes encabezados claros, conservar como un único capítulo
    if len(split_indices) == 0:
        return [ChapterData(index=1, title=default_title, text=text)]

    chapters: List[ChapterData] = []
    # Si hay contenido previo sustancial antes del primer encabezado (ej. epígrafe o prólogo sin título)
    first_idx = split_indices[0][0]
    preamble = "\n".join(lines[:first_idx]).strip()
    if len(preamble.split()) >= 15:
        chapters.append(ChapterData(index=len(chapters) + 1, title="Inicio", text=preamble))

    for pos, (start_line, heading_title) in enumerate(split_indices):
        end_line = split_indices[pos + 1][0] if pos + 1 < len(split_indices) else len(lines)
        body_lines = lines[start_line + 1 : end_line]
        body = "\n".join(body_lines).strip()
        if not body:
            # Si dos encabezados consecutivos (ej. "CAPÍTULO I" seguido de "El silencio"), unirlos
            if pos + 1 < len(split_indices) and split_indices[pos + 1][0] - start_line <= 3:
                split_indices[pos + 1] = (
                    split_indices[pos + 1][0],
                    f"{heading_title}: {split_indices[pos + 1][1]}",
                )
            continue
        chapters.append(
            ChapterData(
                index=len(chapters) + 1,
                title=heading_title,
                text=body,
            )
        )

    if not chapters:
        return [ChapterData(index=1, title=default_title, text=text)]
    return chapters


def load_txt_file(file_path: Path, auto_split: bool = True) -> List[ChapterData]:
    """Lee un archivo .txt o .md en UTF-8 (con fallback latin-1)."""
    try:
        content = file_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        content = file_path.read_text(encoding="latin-1")

    default_title = file_path.stem.replace("_", " ").strip()
    if auto_split:
        chapters = split_text_into_chapters(content, default_title=default_title)
        for ch in chapters:
            ch.source_name = file_path.name
        return chapters
    return [ChapterData(index=1, title=default_title, text=content.strip(), source_name=file_path.name)]


def _html_to_editorial_text(html_bytes: bytes) -> Tuple[Optional[str], str]:
    """Extrae título y texto estructurado (preservando párrafos, citas y versos) desde XHTML de EPUB."""
    soup = BeautifulSoup(html_bytes, "html.parser")
    for tag in soup(["script", "style", "nav"]):
        tag.decompose()

    heading_tag = soup.find(["h1", "h2", "h3"])
    heading = heading_tag.get_text(" ", strip=True) if heading_tag else None

    blocks: List[str] = []
    body = soup.body or soup
    for el in body.find_all(["h1", "h2", "h3", "h4", "p", "blockquote", "li", "hr"], recursive=True):
        # Evitar duplicar párrafos contenidos dentro de un blockquote ya procesado
        if el.name == "p" and el.find_parent("blockquote") is not None:
            continue
        if el.name == "hr":
            blocks.append("***")
            continue

        # Preservar saltos <br> como saltos de línea (útil para poesía/versos)
        for br in el.find_all("br"):
            br.replace_with("\n")

        raw = el.get_text(" ", strip=False)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        clean = "\n".join(ln for ln in lines if ln)
        if not clean:
            continue

        if el.name == "h1":
            blocks.append(f"# {clean}")
        elif el.name in ("h2", "h3", "h4"):
            blocks.append(f"## {clean}")
        elif el.name == "blockquote":
            quoted = "\n".join(f"> {ln}" for ln in clean.splitlines())
            blocks.append(quoted)
        else:
            blocks.append(clean)

    if not blocks:
        fallback = re.sub(r"\n{3,}", "\n\n", body.get_text("\n", strip=True))
        return heading, fallback
    return heading, "\n\n".join(blocks)


def load_epub_file(
    epub_path: Path,
    cover_extract_dir: Optional[Path] = None,
) -> Tuple[List[ChapterData], BookMetadata]:
    """Lee un archivo .epub en orden de lectura (spine) y extrae metadatos y portada."""
    metadata = BookMetadata(title=epub_path.stem.replace("_", " ").strip())
    chapters: List[ChapterData] = []

    with zipfile.ZipFile(epub_path, "r") as zf:
        # 1. Localizar archivo OPF desde META-INF/container.xml
        opf_path = None
        if "META-INF/container.xml" in zf.namelist():
            container_xml = ET.fromstring(zf.read("META-INF/container.xml"))
            for elem in container_xml.iter():
                if elem.tag.endswith("rootfile") and "full-path" in elem.attrib:
                    opf_path = elem.attrib["full-path"]
                    break
        if not opf_path:
            opf_candidates = [n for n in zf.namelist() if n.lower().endswith(".opf")]
            if not opf_candidates:
                raise ValueError(f"El archivo {epub_path.name} no contiene un manifiesto OPF válido.")
            opf_path = opf_candidates[0]

        opf_dir = posixpath.dirname(opf_path)
        opf_root = ET.fromstring(zf.read(opf_path))

        # 2. Leer metadatos DC (título, autor, descripción, portada)
        cover_meta_id = None
        for elem in opf_root.iter():
            tag = elem.tag.split("}")[-1].lower()
            text_val = (elem.text or "").strip()
            if tag == "title" and text_val and metadata.title == epub_path.stem.replace("_", " ").strip():
                metadata.title = text_val
            elif tag == "creator" and text_val and metadata.author == "Autor":
                metadata.author = text_val
            elif tag == "description" and text_val and not metadata.description:
                metadata.description = BeautifulSoup(text_val, "html.parser").get_text(" ", strip=True)
            elif tag == "meta" and elem.attrib.get("name") == "cover":
                cover_meta_id = elem.attrib.get("content")

        # 3. Mapear manifest (id -> href, media-type, properties)
        manifest: Dict[str, Tuple[str, str, str]] = {}
        for elem in opf_root.iter():
            if elem.tag.split("}")[-1].lower() == "item" and "id" in elem.attrib and "href" in elem.attrib:
                href = posixpath.normpath(posixpath.join(opf_dir, elem.attrib["href"]))
                manifest[elem.attrib["id"]] = (
                    href,
                    elem.attrib.get("media-type", ""),
                    elem.attrib.get("properties", ""),
                )

        # 4. Extraer portada embebida del EPUB si existe
        cover_href = None
        if cover_meta_id and cover_meta_id in manifest:
            cover_href = manifest[cover_meta_id][0]
        else:
            for _id, (href, mtype, props) in manifest.items():
                if "cover-image" in props or (mtype.startswith("image/") and "cover" in href.lower()):
                    cover_href = href
                    break

        if cover_href and cover_href in zf.namelist():
            dest_dir = cover_extract_dir or (LOCAL_WORK_DIR / "epub_covers")
            dest_dir.mkdir(parents=True, exist_ok=True)
            ext = Path(cover_href).suffix.lower() or ".jpg"
            cover_out = dest_dir / f"{sanitize_filename(metadata.title)}_portada{ext}"
            cover_out.write_bytes(zf.read(cover_href))
            metadata.cover_path = str(cover_out)

        # 5. Leer títulos desde NCX (si existe) para nombres limpios de capítulos
        toc_titles: Dict[str, str] = {}
        for _id, (href, mtype, _props) in manifest.items():
            if mtype == "application/x-dtbncx+xml" or href.lower().endswith(".ncx"):
                if href in zf.namelist():
                    try:
                        ncx_root = ET.fromstring(zf.read(href))
                        ncx_dir = posixpath.dirname(href)
                        for np in ncx_root.iter():
                            if np.tag.split("}")[-1].lower() == "navpoint":
                                lbl = ""
                                src = ""
                                for child in np.iter():
                                    ctag = child.tag.split("}")[-1].lower()
                                    if ctag == "text" and child.text and not lbl:
                                        lbl = child.text.strip()
                                    elif ctag == "content" and "src" in child.attrib:
                                        src = child.attrib["src"].split("#")[0]
                                if lbl and src:
                                    full_src = posixpath.normpath(posixpath.join(ncx_dir, src))
                                    toc_titles.setdefault(full_src, lbl)
                    except Exception:
                        pass

        # 6. Recorrer spine en orden
        spine_ids: List[str] = []
        for elem in opf_root.iter():
            if elem.tag.split("}")[-1].lower() == "itemref" and "idref" in elem.attrib:
                spine_ids.append(elem.attrib["idref"])

        for idref in spine_ids:
            if idref not in manifest:
                continue
            href, mtype, props = manifest[idref]
            if "nav" in props:
                continue
            if not (mtype.endswith("html") or href.lower().endswith((".xhtml", ".html", ".htm"))):
                continue
            if href not in zf.namelist():
                continue

            heading, text = _html_to_editorial_text(zf.read(href))
            # Descartar páginas vacías o puramente de portada/copyright mínimo (< 8 palabras)
            if len(text.split()) < 8:
                continue

            title = toc_titles.get(href) or heading or f"Capítulo {len(chapters) + 1}"
            chapters.append(
                ChapterData(
                    index=len(chapters) + 1,
                    title=title.strip(),
                    text=text.strip(),
                    source_name=Path(href).name,
                )
            )

    return chapters, metadata


def load_work_from_directory(
    work_dir: Path,
    brand: str = "",
    project: str = "",
    preferred_file: Optional[str] = None,
) -> LoadedWork:
    """Carga automáticamente una obra desde su carpeta en Google Drive."""
    if not work_dir.exists() or not work_dir.is_dir():
        raise FileNotFoundError(f"No se encontró la carpeta de la obra: {work_dir}")

    output_dir = work_dir / DEFAULT_AUDIOBOOK_SUBDIR
    warnings: List[str] = []
    meta = BookMetadata(
        title=work_dir.name,
        brand=brand or "Nunos Editorial",
    )
    cover = find_cover_in_dir(work_dir)
    if cover:
        meta.cover_path = cover

    # Buscar manuscritos en la carpeta principal y subcarpetas editoriales típicas
    candidate_dirs = [work_dir]
    for sub in ("Manuscrito", "manuscrito", "Capitulos", "Capítulos", "Texto", "EPUB", "epub", "Final"):
        p = work_dir / sub
        if p.is_dir():
            candidate_dirs.append(p)

    # Si el usuario eligió un archivo específico
    if preferred_file:
        chosen = Path(preferred_file)
        if not chosen.is_absolute():
            chosen = work_dir / preferred_file
        if chosen.suffix.lower() == ".docx":
            chapters, docx_meta, is_script = load_docx_file(chosen)
            meta.title = docx_meta.title or meta.title
            if docx_meta.author != "Autor":
                meta.author = docx_meta.author
            kind_lbl = "Guion Expresivo DOCX" if is_script else "DOCX"
            return LoadedWork(
                chapters=chapters,
                metadata=meta,
                output_dir=output_dir,
                source_summary=f"{kind_lbl}: {chosen.name} ({len(chapters)} episodios/capítulos)",
                discovered_cover=meta.cover_path,
                warnings=warnings,
            )
        if chosen.suffix.lower() == ".epub":
            chapters, epub_meta = load_epub_file(chosen, cover_extract_dir=output_dir)
            meta.title = epub_meta.title or meta.title
            if epub_meta.author != "Autor":
                meta.author = epub_meta.author
            meta.description = epub_meta.description
            meta.cover_path = meta.cover_path or epub_meta.cover_path
            return LoadedWork(
                chapters=chapters,
                metadata=meta,
                output_dir=output_dir,
                source_summary=f"EPUB: {chosen.name} ({len(chapters)} capítulos)",
                discovered_cover=meta.cover_path,
                warnings=warnings,
            )
        chapters = load_txt_file(chosen, auto_split=True)
        return LoadedWork(
            chapters=chapters,
            metadata=meta,
            output_dir=output_dir,
            source_summary=f"Texto: {chosen.name} ({len(chapters)} capítulos)",
            discovered_cover=meta.cover_path,
            warnings=warnings,
        )

    # Descubrimiento automático: primero Guion Expresivo .docx, luego .epub, luego .docx normal, luego .txt/.md
    docxs: List[Path] = []
    epubs: List[Path] = []
    txts: List[Path] = []
    for d in candidate_dirs:
        for f in sorted(d.iterdir(), key=lambda p: natural_sort_key(p.name)):
            if not f.is_file():
                continue
            low = f.name.lower()
            if low in _IGNORED_FILENAMES or low.startswith(".") or low.startswith("~$"):
                continue
            if f.suffix.lower() == ".docx":
                docxs.append(f)
            elif f.suffix.lower() == ".epub":
                epubs.append(f)
            elif f.suffix.lower() in (".txt", ".md"):
                txts.append(f)

    # Priorizar .docx de guiones si existe en la carpeta (ej. "CRINGE — Guiones T1.docx")
    if docxs:
        docxs.sort(key=lambda p: (0 if "guion" in p.stem.lower() else 1, natural_sort_key(p.name)))
        chosen_docx = docxs[0]
        chapters, docx_meta, is_script = load_docx_file(chosen_docx)
        meta.title = docx_meta.title or meta.title
        if docx_meta.author != "Autor":
            meta.author = docx_meta.author
        kind_lbl = "Guion Expresivo DOCX en Drive" if is_script else "DOCX en Drive"
        if len(docxs) > 1:
            warnings.append(f"Se encontraron {len(docxs)} archivos DOCX; se cargó {chosen_docx.name}.")
        return LoadedWork(
            chapters=chapters,
            metadata=meta,
            output_dir=output_dir,
            source_summary=f"{kind_lbl}: {chosen_docx.name} ({len(chapters)} episodios/capítulos)",
            discovered_cover=meta.cover_path,
            warnings=warnings,
        )

    if epubs:
        chosen_epub = epubs[0]
        chapters, epub_meta = load_epub_file(chosen_epub, cover_extract_dir=output_dir)
        meta.title = epub_meta.title or meta.title
        if epub_meta.author != "Autor":
            meta.author = epub_meta.author
        meta.description = epub_meta.description
        meta.cover_path = meta.cover_path or epub_meta.cover_path
        if len(epubs) > 1:
            warnings.append(f"Se encontraron {len(epubs)} archivos EPUB; se cargó {chosen_epub.name}.")
        return LoadedWork(
            chapters=chapters,
            metadata=meta,
            output_dir=output_dir,
            source_summary=f"EPUB en Drive: {chosen_epub.name} ({len(chapters)} capítulos)",
            discovered_cover=meta.cover_path,
            warnings=warnings,
        )

    if len(txts) > 1:
        chapters: List[ChapterData] = []
        for idx, f in enumerate(txts, 1):
            sub = load_txt_file(f, auto_split=False)
            if sub and sub[0].text.strip():
                ch = sub[0]
                ch.index = len(chapters) + 1
                # Limpiar prefijos numéricos del nombre de archivo ("01_Prologo" -> "Prologo")
                clean_title = re.sub(r"^\d+[\s._-]+", "", ch.title).strip() or ch.title
                ch.title = clean_title
                chapters.append(ch)
        return LoadedWork(
            chapters=chapters,
            metadata=meta,
            output_dir=output_dir,
            source_summary=f"Carpeta de capítulos ({len(chapters)} archivos .txt/.md)",
            discovered_cover=meta.cover_path,
            warnings=warnings,
        )

    if len(txts) == 1:
        chapters = load_txt_file(txts[0], auto_split=True)
        return LoadedWork(
            chapters=chapters,
            metadata=meta,
            output_dir=output_dir,
            source_summary=f"Manuscrito único: {txts[0].name} ({len(chapters)} capítulos detectados)",
            discovered_cover=meta.cover_path,
            warnings=warnings,
        )

    raise FileNotFoundError(
        f"No se encontraron archivos .docx, .epub, .txt ni .md en {work_dir}. "
        "Puedes subir un archivo o pegar el texto directamente."
    )


def list_manuscript_files_in_work(work_dir: Path) -> List[str]:
    """Lista los archivos .docx, .epub, .txt y .md disponibles dentro de la carpeta de una obra."""
    if not work_dir.exists():
        return []
    found: List[str] = []
    for root, dirs, files in os.walk(work_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != DEFAULT_AUDIOBOOK_SUBDIR]
        for fname in sorted(files, key=natural_sort_key):
            p = Path(root) / fname
            if p.name.lower() in _IGNORED_FILENAMES or p.name.startswith("~$"):
                continue
            if p.suffix.lower() in (".docx", ".epub", ".txt", ".md"):
                found.append(str(p.relative_to(work_dir)))
    return found


def load_from_uploaded_files(
    file_paths: List[str],
    work_title: str = "Mi Audiolibro",
    output_dir: Optional[Path] = None,
) -> LoadedWork:
    """Carga uno o varios archivos subidos desde la interfaz Gradio (.docx, .epub, .txt, .md)."""
    paths = [Path(p) for p in file_paths if p]
    if not paths:
        raise ValueError("No se proporcionó ningún archivo.")

    out_dir = output_dir or (LOCAL_WORK_DIR / sanitize_filename(work_title))
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(paths) == 1 and paths[0].suffix.lower() == ".docx":
        chapters, meta, is_script = load_docx_file(paths[0])
        kind_lbl = "Guion Expresivo DOCX subido" if is_script else "DOCX subido"
        return LoadedWork(
            chapters=chapters,
            metadata=meta,
            output_dir=out_dir,
            source_summary=f"{kind_lbl}: {paths[0].name} ({len(chapters)} episodios/capítulos)",
            discovered_cover=meta.cover_path,
        )

    if len(paths) == 1 and paths[0].suffix.lower() == ".epub":
        chapters, meta = load_epub_file(paths[0], cover_extract_dir=out_dir)
        return LoadedWork(
            chapters=chapters,
            metadata=meta,
            output_dir=out_dir,
            source_summary=f"EPUB subido: {paths[0].name} ({len(chapters)} capítulos)",
            discovered_cover=meta.cover_path,
        )

    if len(paths) == 1:
        chapters = load_txt_file(paths[0], auto_split=True)
        for ch in chapters:
            if detect_dramatic_script(ch.text):
                ch.is_dramatic_script = True
        meta = BookMetadata(title=work_title or paths[0].stem)
        return LoadedWork(
            chapters=chapters,
            metadata=meta,
            output_dir=out_dir,
            source_summary=f"Archivo subido: {paths[0].name} ({len(chapters)} capítulos)",
        )

    # Varios archivos .txt/.md subidos como capítulos
    sorted_paths = sorted(paths, key=lambda p: natural_sort_key(p.name))
    chapters: List[ChapterData] = []
    for p in sorted_paths:
        if p.suffix.lower() in (".txt", ".md"):
            sub = load_txt_file(p, auto_split=False)
            if sub and sub[0].text.strip():
                ch = sub[0]
                ch.index = len(chapters) + 1
                ch.title = re.sub(r"^\d+[\s._-]+", "", ch.title).strip() or ch.title
                chapters.append(ch)
    meta = BookMetadata(title=work_title or "Mi Audiolibro")
    return LoadedWork(
        chapters=chapters,
        metadata=meta,
        output_dir=out_dir,
        source_summary=f"{len(chapters)} archivos de capítulos subidos",
    )


def ensure_cover_copy(cover_src: Optional[str], dest_path: Path) -> Optional[Path]:
    """Copia o convierte la portada a JPEG limpio en dest_path."""
    if not cover_src or not Path(cover_src).exists():
        return None
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        with Image.open(cover_src) as img:
            rgb = img.convert("RGB")
            # Limitar a 1600 px máximo para ID3 ligero y alta nitidez en reproductores
            rgb.thumbnail((1600, 1600))
            rgb.save(dest_path, format="JPEG", quality=90, optimize=True)
        return dest_path
    except Exception:
        shutil.copy2(cover_src, dest_path)
        return dest_path
