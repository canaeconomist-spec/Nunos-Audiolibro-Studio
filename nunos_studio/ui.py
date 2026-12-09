"""Interfaz visual Gradio para Nunos Audiolibro Studio.

Diseñada para Google Colab (GPU T4) y usable desde PC, tablet y teléfono
con tema claro/oscuro, 3 módulos claros:
1. Laboratorio rápido (prueba 5-10 s, comparador de voces A/B y cápsula MP3 promocional).
2. Producción de capítulo o libro completo (Drive, .epub/.txt/carpeta, voces por capítulo y reanudación).
3. Paquete Audiolibro Comercial (.zip + reproductor HTML5 offline en Drive).
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr

from .audio_mastering import format_duration
from .config import (
    BookMetadata,
    ChapterData,
    DEFAULT_AUDIOBOOK_SUBDIR,
    KOKORO_VOICES,
    LOCAL_WORK_DIR,
    PACING_PROFILES,
    PIPER_VOICES,
    VoiceSpec,
)
from .engines import EngineManager
from .manuscript_loader import (
    LoadedWork,
    get_work_dir,
    get_workspace_root,
    is_drive_mounted,
    list_brands,
    list_drive_voice_references,
    list_manuscript_files_in_work,
    list_projects,
    list_works,
    load_from_uploaded_files,
    load_work_from_directory,
    sanitize_filename,
    split_text_into_chapters,
)
from .packager import build_commercial_zip, discover_produced_tracks
from .production import load_checkpoint, produce_audiobook, synthesize_quick_sample
from .script_parser import detect_dramatic_script

SAMPLE_EXCERPT = (
    "{N} ¿Ya está grabando? [p] La lucecita roja. Sí. Ya está.\n\n"
    "{G} Esto no empezó con un asesinato. Ni con una casa embrujada. [p] Empezó un día cualquiera. Con un ruido.\n\n"
    "{S} Bzzzzzzzzzz... clac. [p]\n\n"
    "{C} (desde arriba, arrastrado) Maaaamiiii..."
)

CAST_MODE_CHOICES = [
    ("Elenco Multi-Voz (Narrador principal + personajes con voces diferenciadas)", "multicast"),
    ("Narrador Único Actuado (1 sola voz modulada con DSP por registro y personaje)", "single_narrator"),
]

ENGINE_CHOICES = [
    ("Chatterbox Multilingual (MIT) — Máxima expresividad / Clonación", "chatterbox"),
    ("Kokoro-82M fp32 (Apache 2.0) — Rápido, cálido y ultra limpio", "kokoro"),
    ("Piper Latinoamericano (ONNX) — Español MX / LATAM", "piper"),
]

PROFILE_CHOICES = [(p.label, key) for key, p in PACING_PROFILES.items()]
KOKORO_CHOICES = [(label, vid) for vid, label in KOKORO_VOICES]
PIPER_CHOICES = [(info["label"], vid) for vid, info in PIPER_VOICES.items()]

CUSTOM_CSS = """
.nunos-header {
    background: linear-gradient(135deg, rgba(212, 165, 98, 0.14), rgba(59, 130, 246, 0.08));
    border: 1px solid rgba(212, 165, 98, 0.32);
    border-radius: 16px;
    padding: 18px 22px;
    margin-bottom: 12px;
}
.nunos-header h1 {
    margin: 0 0 6px 0;
    font-size: 1.55rem;
    letter-spacing: -0.01em;
}
.nunos-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
}
.nunos-badge {
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    background: rgba(212, 165, 98, 0.18);
    border: 1px solid rgba(212, 165, 98, 0.38);
}
.nunos-note {
    font-size: 0.88rem;
    opacity: 0.88;
}
"""

THEME_TOGGLE_JS = """
() => {
    const body = document.body;
    const isDark = body.classList.contains('dark');
    if (isDark) {
        body.classList.remove('dark');
    } else {
        body.classList.add('dark');
    }
    return isDark ? "Modo claro activo (cambiar a oscuro)" : "Modo oscuro activo (cambiar a claro)";
}
"""


def _detect_hardware_badge() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            return f"GPU activa: {name} ({vram:.1f} GB VRAM)"
    except Exception:
        pass
    return "Modo CPU (activa GPU T4 en Colab para máxima velocidad)"


def _parse_index_selection(spec: str, max_index: int) -> List[int]:
    """Convierte selecciones como '1, 3-5, 8' en una lista ordenada de índices."""
    if not spec or not spec.strip():
        return []
    result = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            try:
                a, b = int(bounds[0].strip()), int(bounds[1].strip())
                for k in range(min(a, b), max(a, b) + 1):
                    if 1 <= k <= max_index:
                        result.add(k)
            except ValueError:
                continue
        else:
            try:
                k = int(part)
                if 1 <= k <= max_index:
                    result.add(k)
            except ValueError:
                continue
    return sorted(result)


def _build_voice_spec(
    engine: str,
    chatterbox_ckpt: str,
    kokoro_voice: str,
    piper_voice: str,
    ref_upload: Optional[str],
    ref_drive: Optional[str],
    exaggeration: float,
    cfg_weight: float,
    temperature: float,
    speed_mult: float,
) -> VoiceSpec:
    audio_prompt = ref_upload or (ref_drive if ref_drive and ref_drive != "Ninguna (voz base)" else None)
    if engine == "chatterbox":
        vid = Path(audio_prompt).stem if audio_prompt else "chatterbox_default"
    elif engine == "kokoro":
        vid = kokoro_voice or "ef_dora"
    else:
        vid = piper_voice or "es_MX-claude-high"

    return VoiceSpec(
        engine=engine,
        voice_id=vid,
        chatterbox_model=chatterbox_ckpt or "v3",
        audio_prompt_path=audio_prompt,
        exaggeration=float(exaggeration),
        cfg_weight=float(cfg_weight),
        temperature=float(temperature),
        speed_multiplier=float(speed_mult),
    )


def _format_chapters_table(
    chapters: List[ChapterData],
    output_dir: Optional[Path],
    voice_mode: str = "single",
    voice_b_indices_str: str = "",
) -> List[List[object]]:
    ckpt = load_checkpoint(output_dir) if output_dir and output_dir.exists() else {"chapters": {}}
    b_set = set(_parse_index_selection(voice_b_indices_str, len(chapters)))
    rows: List[List[object]] = []
    for ch in chapters:
        info = ckpt.get("chapters", {}).get(str(ch.index), {})
        done = False
        if output_dir and info.get("filename"):
            f = output_dir / info["filename"]
            done = f.exists() and f.stat().st_size > 12_000
        status = f"Listo ({format_duration(float(info.get('duration_sec', 0)))})" if done else "Pendiente"

        if ch.is_dramatic_script:
            tags_preview = ",".join(ch.detected_tags[:6])
            v_label = f"Guion ({tags_preview})" if tags_preview else "Guion Expresivo"
        elif voice_mode == "alternate":
            v_label = "Voz A" if ch.index % 2 == 1 else "Voz B"
        elif voice_mode == "custom":
            v_label = "Voz B" if ch.index in b_set else "Voz A"
        else:
            v_label = "Voz A"

        rows.append([ch.index, ch.title, ch.word_count, v_label, status])
    return rows


def _build_custom_cast_map(
    base_voice: VoiceSpec,
    char_ref_c: Optional[str],
    char_ref_m: Optional[str],
    char_ref_ch: Optional[str],
    char_ref_au: Optional[str],
    char_ref_q: Optional[str],
    char_ref_b: Optional[str],
) -> Dict[str, VoiceSpec]:
    """Construye overrides opcionales de voces clonadas de Chatterbox por personaje."""
    mapping: Dict[str, VoiceSpec] = {}
    entries = [
        ("C", char_ref_c, 0.90, 0.32, 0.88),
        ("M", char_ref_m, 0.56, 0.50, 0.76),
        ("CH", char_ref_ch, 0.45, 0.42, 0.72),
        ("AU", char_ref_au, 0.44, 0.40, 0.72),
        ("Q", char_ref_q, 0.60, 0.52, 0.78),
        ("B", char_ref_b, 0.38, 0.54, 0.70),
    ]
    for tag, ref_path, exag, cfg, temp in entries:
        if ref_path and ref_path != "Automático (reparto inteligente)":
            mapping[tag] = VoiceSpec(
                engine="chatterbox",
                voice_id=Path(ref_path).stem,
                chatterbox_model=base_voice.chatterbox_model,
                audio_prompt_path=ref_path,
                exaggeration=exag,
                cfg_weight=cfg,
                temperature=temp,
                label=f"Clon {tag}: {Path(ref_path).stem}",
            )
    return mapping


def build_studio_app(workspace_root: Optional[str] = None) -> gr.Blocks:
    """Construye la aplicación Gradio completa de Nunos Audiolibro Studio."""
    ws_root = get_workspace_root(workspace_root)
    engine_manager = EngineManager()

    drive_ok = is_drive_mounted(ws_root)
    hw_badge = _detect_hardware_badge()
    drive_badge = (
        f"Drive conectado: {ws_root}"
        if ws_root.exists()
        else ("Google Drive montado (crea 'Nunos Editorial Workspace')" if drive_ok else "Modo local / sin Drive montado")
    )

    initial_brands = list_brands(ws_root)
    drive_voice_refs = list_drive_voice_references(ws_root)
    initial_voice_refs = [("Ninguna (voz base)", "Ninguna (voz base)")] + drive_voice_refs
    initial_cast_refs = [("Automático (reparto inteligente)", "Automático (reparto inteligente)")] + drive_voice_refs

    with gr.Blocks(title="Nunos Audiolibro Studio") as demo:
        # Estado compartido de la obra cargada
        loaded_work_state = gr.State(value=None)

        # Cabecera principal
        with gr.Row():
            with gr.Column(scale=5):
                gr.HTML(
                    f"""
                    <div class="nunos-header">
                        <h1>Nunos Audiolibro Studio</h1>
                        <div class="nunos-note">
                            Producción de audiolibros en español 100 % comerciales · $0 en Google Colab GPU T4 · Masterización -16 LUFS / 192 kbps
                        </div>
                        <div class="nunos-badges">
                            <span class="nunos-badge">{hw_badge}</span>
                            <span class="nunos-badge">{drive_badge}</span>
                            <span class="nunos-badge">Chatterbox MIT · Kokoro Apache 2.0 · Piper LATAM</span>
                        </div>
                    </div>
                    """
                )
            with gr.Column(scale=1, min_width=180):
                theme_btn = gr.Button("Cambiar claro / oscuro", variant="secondary")
                free_vram_btn = gr.Button("Liberar VRAM GPU", variant="secondary")
                vram_status = gr.Markdown("", elem_classes=["nunos-note"])

        theme_btn.click(fn=None, inputs=[], outputs=[theme_btn], js=THEME_TOGGLE_JS)

        def _free_vram():
            engine_manager.unload_all()
            return "Memoria GPU liberada."

        free_vram_btn.click(fn=_free_vram, outputs=[vram_status])

        # =====================================================================
        # PESTAÑAS PRINCIPALES
        # =====================================================================
        with gr.Tabs():
            # -----------------------------------------------------------------
            # TAB 1: LABORATORIO RÁPIDO Y CÁPSULA PROMOCIONAL
            # -----------------------------------------------------------------
            with gr.Tab("1. Laboratorio rápido y cápsula promo"):
                gr.Markdown(
                    "Prueba cualquier fragmento en segundos, compara **Voz A vs Voz B** y descarga una **cápsula MP3 promocional** masterizada con portada ID3."
                )

                lab_text = gr.Textbox(
                    label="Fragmento de prueba (admite guion expresivo {N}/{G}/{S}/{R}/{C}/{M} + [p]/[pp]/[ppp] o texto normal)",
                    value=SAMPLE_EXCERPT,
                    lines=6,
                )

                with gr.Row():
                    lab_profile = gr.Dropdown(
                        label="Perfil de ritmo y prosodia",
                        choices=PROFILE_CHOICES,
                        value="intimo",
                    )
                    lab_cast_mode = gr.Dropdown(
                        label="Modo reparto (si hay etiquetas {N}/{G}/{C}/{M}...)",
                        choices=CAST_MODE_CHOICES,
                        value="multicast",
                    )
                with gr.Row():
                    lab_expand_nums = gr.Checkbox(
                        label="Expandir números y capítulos romanos en español",
                        value=True,
                    )
                    lab_apply_dsp = gr.Checkbox(
                        label="Modelado acústico por registro ({G} grave, {S} susurro, {C} -3 st nasal, distancia)",
                        value=True,
                    )
                    lab_fan_fx = gr.Checkbox(
                        label="Cama sutil de ventilador + clac cada 11 s (procedimental)",
                        value=False,
                    )

                with gr.Row():
                    # Voz A
                    with gr.Column():
                        gr.Markdown("### Voz A (Principal)")
                        lab_a_engine = gr.Dropdown(label="Motor TTS", choices=ENGINE_CHOICES, value="chatterbox")
                        lab_a_ckpt = gr.Radio(
                            label="Checkpoint Chatterbox",
                            choices=[("v3 (recomendado)", "v3"), ("v2", "v2")],
                            value="v3",
                        )
                        lab_a_kokoro = gr.Dropdown(label="Voz Kokoro (ES)", choices=KOKORO_CHOICES, value="ef_dora", visible=False)
                        lab_a_piper = gr.Dropdown(label="Voz Piper (LATAM)", choices=PIPER_CHOICES, value="es_MX-claude-high", visible=False)
                        lab_a_ref_drive = gr.Dropdown(
                            label="Voz de referencia en Drive (opcional, 15-30 s)",
                            choices=initial_voice_refs,
                            value="Ninguna (voz base)",
                        )
                        lab_a_ref_upload = gr.Audio(
                            label="O sube/graba muestra limpia de tu voz (15-30 s)",
                            type="filepath",
                        )
                        with gr.Accordion("Ajustes de expresividad (Voz A)", open=False):
                            lab_a_exag = gr.Slider(0.15, 1.0, value=0.55, step=0.05, label="Expresividad / emoción (exaggeration)")
                            lab_a_cfg = gr.Slider(0.15, 1.0, value=0.48, step=0.05, label="Fidelidad prosódica (cfg_weight)")
                            lab_a_temp = gr.Slider(0.40, 1.10, value=0.78, step=0.02, label="Temperatura")
                            lab_a_speed = gr.Slider(0.80, 1.25, value=1.0, step=0.02, label="Velocidad (Kokoro / Piper)")

                        lab_a_btn = gr.Button("Generar prueba Voz A", variant="primary")
                        lab_a_audio = gr.Audio(label="Resultado Voz A (MP3 192 kbps · -16 LUFS)", type="filepath")

                    # Voz B (Comparador)
                    with gr.Column():
                        gr.Markdown("### Voz B (Comparador rápido)")
                        lab_b_engine = gr.Dropdown(label="Motor TTS", choices=ENGINE_CHOICES, value="kokoro")
                        lab_b_ckpt = gr.Radio(
                            label="Checkpoint Chatterbox",
                            choices=[("v3 (recomendado)", "v3"), ("v2", "v2")],
                            value="v3",
                            visible=False,
                        )
                        lab_b_kokoro = gr.Dropdown(label="Voz Kokoro (ES)", choices=KOKORO_CHOICES, value="em_alex", visible=True)
                        lab_b_piper = gr.Dropdown(label="Voz Piper (LATAM)", choices=PIPER_CHOICES, value="es_MX-claude-high", visible=False)
                        lab_b_ref_drive = gr.Dropdown(
                            label="Voz de referencia en Drive (opcional)",
                            choices=initial_voice_refs,
                            value="Ninguna (voz base)",
                            visible=False,
                        )
                        lab_b_ref_upload = gr.Audio(
                            label="O sube muestra para Voz B",
                            type="filepath",
                            visible=False,
                        )
                        with gr.Accordion("Ajustes de expresividad (Voz B)", open=False):
                            lab_b_exag = gr.Slider(0.15, 1.0, value=0.50, step=0.05, label="Expresividad (exaggeration)")
                            lab_b_cfg = gr.Slider(0.15, 1.0, value=0.50, step=0.05, label="Fidelidad (cfg_weight)")
                            lab_b_temp = gr.Slider(0.40, 1.10, value=0.75, step=0.02, label="Temperatura")
                            lab_b_speed = gr.Slider(0.80, 1.25, value=1.0, step=0.02, label="Velocidad (Kokoro / Piper)")

                        lab_b_btn = gr.Button("Generar prueba Voz B", variant="secondary")
                        lab_b_audio = gr.Audio(label="Resultado Voz B (MP3 192 kbps · -16 LUFS)", type="filepath")

                with gr.Accordion("Cápsula MP3 promocional con portada ID3 y guion prosódico", open=False):
                    with gr.Row():
                        promo_title = gr.Textbox(label="Título de la obra / cápsula", value="Luz Baja — Adelanto")
                        promo_author = gr.Textbox(label="Autor", value="Nunos Editorial")
                        promo_cover = gr.Image(label="Portada para incrustar en el MP3", type="filepath")
                    lab_download_a = gr.File(label="Descargar cápsula MP3 (Voz A)")
                    lab_script_out = gr.Textbox(label="Vista previa del guion prosódico detectado", lines=6)

                lab_status = gr.Markdown("")

                def _toggle_engine_fields(eng: str):
                    is_cb = eng == "chatterbox"
                    is_kk = eng == "kokoro"
                    is_pp = eng == "piper"
                    return (
                        gr.update(visible=is_cb),
                        gr.update(visible=is_kk),
                        gr.update(visible=is_pp),
                        gr.update(visible=is_cb),
                        gr.update(visible=is_cb),
                    )

                lab_a_engine.change(
                    _toggle_engine_fields,
                    inputs=[lab_a_engine],
                    outputs=[lab_a_ckpt, lab_a_kokoro, lab_a_piper, lab_a_ref_drive, lab_a_ref_upload],
                )
                lab_b_engine.change(
                    _toggle_engine_fields,
                    inputs=[lab_b_engine],
                    outputs=[lab_b_ckpt, lab_b_kokoro, lab_b_piper, lab_b_ref_drive, lab_b_ref_upload],
                )

                def _run_lab_sample(
                    text, profile, cast_mode, expand_nums, apply_dsp, fan_fx, eng, ckpt, kk_v, pp_v,
                    ref_drv, ref_up, exag, cfg, temp, spd, p_title, p_author, p_cover
                ):
                    voice = _build_voice_spec(eng, ckpt, kk_v, pp_v, ref_up, ref_drv, exag, cfg, temp, spd)
                    meta = BookMetadata(
                        title=p_title or "Muestra promocional",
                        author=p_author or "Autor",
                        cover_path=p_cover,
                    )
                    mp3_path, dur, script = synthesize_quick_sample(
                        text=text,
                        voice=voice,
                        profile_key=profile,
                        engine_manager=engine_manager,
                        metadata=meta,
                        capsule_title=p_title or "Muestra promocional",
                        expand_numbers=expand_nums,
                        cast_mode=cast_mode,
                        apply_register_dsp=apply_dsp,
                        add_fan_ambience=fan_fx,
                    )
                    mode_txt = " · Guion Expresivo activo" if detect_dramatic_script(text) else ""
                    msg = f"Muestra lista ({format_duration(dur)}) · **{voice.resolved_label()}**{mode_txt} · Masterizada a -16 LUFS / 192 kbps."
                    return str(mp3_path), str(mp3_path), script, msg

                lab_a_btn.click(
                    _run_lab_sample,
                    inputs=[
                        lab_text, lab_profile, lab_cast_mode, lab_expand_nums, lab_apply_dsp, lab_fan_fx,
                        lab_a_engine, lab_a_ckpt, lab_a_kokoro, lab_a_piper,
                        lab_a_ref_drive, lab_a_ref_upload,
                        lab_a_exag, lab_a_cfg, lab_a_temp, lab_a_speed,
                        promo_title, promo_author, promo_cover,
                    ],
                    outputs=[lab_a_audio, lab_download_a, lab_script_out, lab_status],
                )

                def _run_lab_b(
                    text, profile, cast_mode, expand_nums, apply_dsp, fan_fx, eng, ckpt, kk_v, pp_v,
                    ref_drv, ref_up, exag, cfg, temp, spd, p_title, p_author, p_cover
                ):
                    mp3_str, _, script, msg = _run_lab_sample(
                        text, profile, cast_mode, expand_nums, apply_dsp, fan_fx, eng, ckpt, kk_v, pp_v,
                        ref_drv, ref_up, exag, cfg, temp, spd, p_title, p_author, p_cover
                    )
                    return mp3_str, script, msg

                lab_b_btn.click(
                    _run_lab_b,
                    inputs=[
                        lab_text, lab_profile, lab_cast_mode, lab_expand_nums, lab_apply_dsp, lab_fan_fx,
                        lab_b_engine, lab_b_ckpt, lab_b_kokoro, lab_b_piper,
                        lab_b_ref_drive, lab_b_ref_upload,
                        lab_b_exag, lab_b_cfg, lab_b_temp, lab_b_speed,
                        promo_title, promo_author, promo_cover,
                    ],
                    outputs=[lab_b_audio, lab_script_out, lab_status],
                )

            # -----------------------------------------------------------------
            # TAB 2: PRODUCCIÓN DE CAPÍTULO O LIBRO COMPLETO (GOOGLE DRIVE)
            # -----------------------------------------------------------------
            with gr.Tab("2. Producción de libro completo (Drive)"):
                gr.Markdown(
                    "Conecta directamente con **`Nunos Editorial Workspace / Marcas / {Marca} / {Proyecto} / {Obra}`** "
                    "o sube un `.epub`/`.txt`. Cada capítulo terminado se guarda de inmediato en `.../Audiolibro` "
                    "con **reanudación segura** si Colab se pausa."
                )

                with gr.Accordion("Paso A · Cargar manuscrito (Google Drive, archivo o texto)", open=True):
                    with gr.Tabs():
                        with gr.Tab("Desde Google Drive (Nunos Workspace)"):
                            with gr.Row():
                                drv_brand = gr.Dropdown(label="Marca", choices=initial_brands, value=initial_brands[0] if initial_brands else None)
                                drv_project = gr.Dropdown(label="Proyecto", choices=[])
                                drv_work = gr.Dropdown(label="Obra", choices=[])
                            with gr.Row():
                                drv_file = gr.Dropdown(
                                    label="Archivo específico (opcional; vacío = detección automática)",
                                    choices=["Automático"],
                                    value="Automático",
                                )
                                drv_refresh_btn = gr.Button("Refrescar Drive", variant="secondary")
                                drv_load_btn = gr.Button("Cargar obra desde Drive", variant="primary")

                        with gr.Tab("Subir .docx / .epub / .txt / capítulos"):
                            up_files = gr.File(
                                label="Sube un .docx (ej. CRINGE — Guiones T1.docx), un .epub, un .txt/.md o varios capítulos",
                                file_count="multiple",
                                file_types=[".docx", ".epub", ".txt", ".md"],
                            )
                            up_title = gr.Textbox(label="Nombre de la obra (para carpeta de salida)", value="CRINGE_T1")
                            up_load_btn = gr.Button("Cargar archivo(s) subidos", variant="primary")

                        with gr.Tab("Pegar texto libre"):
                            paste_title = gr.Textbox(label="Título de la obra", value="Obra_Borrador")
                            paste_body = gr.Textbox(
                                label="Pega aquí el manuscrito (detecta capítulos automáticamente)",
                                lines=8,
                                placeholder="Capítulo I\n\nTexto...",
                            )
                            paste_load_btn = gr.Button("Cargar texto pegado", variant="primary")

                load_summary = gr.Markdown("Carga una obra para ver sus capítulos y estado de avance.")

                with gr.Accordion("Paso B · Metadatos editoriales y portada ID3", open=True):
                    with gr.Row():
                        meta_title = gr.Textbox(label="Título del audiolibro", value="")
                        meta_author = gr.Textbox(label="Autor", value="")
                        meta_brand = gr.Textbox(label="Sello / Marca", value="Nunos Editorial")
                        meta_year = gr.Textbox(label="Año", value="2026")
                    with gr.Row():
                        meta_output_dir = gr.Textbox(
                            label="Carpeta de salida en Drive (guardado automático capítulo a capítulo)",
                            value="",
                        )
                        meta_cover = gr.Image(label="Portada del libro (incrustada en cada MP3 y en el reproductor)", type="filepath")

                with gr.Accordion("Paso C · Voces (principal y alternancia por capítulo) y ritmo", open=True):
                    with gr.Row():
                        prod_profile = gr.Dropdown(label="Perfil de ritmo editorial", choices=PROFILE_CHOICES, value="intimo")
                        prod_read_titles = gr.Checkbox(label="Leer en voz alta el título de cada capítulo", value=True)
                        prod_expand_nums = gr.Checkbox(label="Expandir números y romanos en español", value=True)
                        prod_resume = gr.Checkbox(label="Reanudar sin repetir capítulos ya guardados", value=True)

                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("#### Voz Principal (A)")
                            p_a_engine = gr.Dropdown(label="Motor Voz A", choices=ENGINE_CHOICES, value="chatterbox")
                            p_a_ckpt = gr.Radio(label="Checkpoint Chatterbox", choices=[("v3", "v3"), ("v2", "v2")], value="v3")
                            p_a_kokoro = gr.Dropdown(label="Voz Kokoro A", choices=KOKORO_CHOICES, value="ef_dora", visible=False)
                            p_a_piper = gr.Dropdown(label="Voz Piper A", choices=PIPER_CHOICES, value="es_MX-claude-high", visible=False)
                            p_a_ref_drv = gr.Dropdown(label="Voz de referencia en Drive (A)", choices=initial_voice_refs, value="Ninguna (voz base)")
                            p_a_ref_up = gr.Audio(label="O sube referencia de Voz A (15-30 s)", type="filepath")
                            with gr.Row():
                                p_a_exag = gr.Slider(0.15, 1.0, value=0.55, step=0.05, label="Expresividad")
                                p_a_cfg = gr.Slider(0.15, 1.0, value=0.48, step=0.05, label="CFG")
                                p_a_temp = gr.Slider(0.40, 1.10, value=0.78, step=0.02, label="Temp.")
                                p_a_spd = gr.Slider(0.80, 1.25, value=1.0, step=0.02, label="Vel.")

                        with gr.Column():
                            gr.Markdown("#### Voz Secundaria (B — opcional para alternar capítulos)")
                            voice_mode = gr.Radio(
                                label="Asignación de voces por capítulo",
                                choices=[
                                    ("Todo el libro con Voz A", "single"),
                                    ("Alternar Voz A (impares) / Voz B (pares)", "alternate"),
                                    ("Asignar Voz B a capítulos específicos", "custom"),
                                ],
                                value="single",
                            )
                            voice_b_chapters = gr.Textbox(
                                label="Capítulos para Voz B (ej. 2, 4, 6-8)",
                                placeholder="Ej: 2, 4, 6",
                                visible=False,
                            )
                            p_b_engine = gr.Dropdown(label="Motor Voz B", choices=ENGINE_CHOICES, value="kokoro", visible=False)
                            p_b_ckpt = gr.Radio(label="Checkpoint B", choices=[("v3", "v3"), ("v2", "v2")], value="v3", visible=False)
                            p_b_kokoro = gr.Dropdown(label="Voz Kokoro B", choices=KOKORO_CHOICES, value="em_alex", visible=False)
                            p_b_piper = gr.Dropdown(label="Voz Piper B", choices=PIPER_CHOICES, value="es_MX-ald-medium", visible=False)
                            p_b_ref_drv = gr.Dropdown(label="Referencia en Drive (B)", choices=initial_voice_refs, value="Ninguna (voz base)", visible=False)
                            p_b_ref_up = gr.Audio(label="O sube referencia Voz B", type="filepath", visible=False)
                            with gr.Row():
                                p_b_exag = gr.Slider(0.15, 1.0, value=0.50, step=0.05, label="Expresividad B", visible=False)
                                p_b_cfg = gr.Slider(0.15, 1.0, value=0.50, step=0.05, label="CFG B", visible=False)
                                p_b_temp = gr.Slider(0.40, 1.10, value=0.75, step=0.02, label="Temp. B", visible=False)
                                p_b_spd = gr.Slider(0.80, 1.25, value=1.0, step=0.02, label="Vel. B", visible=False)

                with gr.Accordion("Paso D · Dirección Expresiva y Reparto (para guiones con {N}, {G}, {S}, {C}, {M}, {CH}, {AU}, {Q}, {B})", open=True):
                    gr.Markdown(
                        "Cuando cargas un **Guion Expresivo** (como `CRINGE — Guiones T1.docx`), el motor ignora automáticamente las líneas en negrita "
                        "(`SFX`, `⏱`, `Ficha`, `Índice`), respeta `[p]` (1.5 s), `[pp]` (3.5 s), `[ppp]` (5.5 s) y cambia de registro/voz en cada `{TAG}`."
                    )
                    with gr.Row():
                        prod_cast_mode = gr.Dropdown(
                            label="Modo de reparto para guiones dramatizados",
                            choices=CAST_MODE_CHOICES,
                            value="multicast",
                        )
                        prod_apply_dsp = gr.Checkbox(
                            label="Activar modelado acústico por registro ({G} -2 st, {C} -3 st nasal, {S} susurro, distancia)",
                            value=True,
                        )
                    with gr.Row():
                        prod_fan_fx = gr.Checkbox(
                            label="Añadir fondo sutil de ventilador + clac exacto cada 11 s (procedimental, sube por episodio)",
                            value=False,
                        )
                        prod_fan_db = gr.Slider(
                            -40, -26, value=-34, step=1,
                            label="Nivel inicial del ventilador (dB, más negativo = más sutil)",
                        )
                    with gr.Accordion("Voces clonadas personalizadas por personaje (opcional — por defecto usa reparto automático)", open=False):
                        with gr.Row():
                            cast_ref_c = gr.Dropdown(label="{C} Voz Cringe (opcional)", choices=initial_cast_refs, value="Automático (reparto inteligente)")
                            cast_ref_m = gr.Dropdown(label="{M} Marisol (opcional)", choices=initial_cast_refs, value="Automático (reparto inteligente)")
                            cast_ref_ch = gr.Dropdown(label="{CH} Señora Chela (opcional)", choices=initial_cast_refs, value="Automático (reparto inteligente)")
                        with gr.Row():
                            cast_ref_au = gr.Dropdown(label="{AU} Don Aurelio (opcional)", choices=initial_cast_refs, value="Automático (reparto inteligente)")
                            cast_ref_q = gr.Dropdown(label="{Q} Señor Quispe (opcional)", choices=initial_cast_refs, value="Automático (reparto inteligente)")
                            cast_ref_b = gr.Dropdown(label="{B} Doctor Benavides (opcional)", choices=initial_cast_refs, value="Automático (reparto inteligente)")

                chapters_table = gr.Dataframe(
                    headers=["#", "Capítulo / Episodio", "Palabras", "Voz / Registros", "Estado en Drive"],
                    datatype=["number", "str", "number", "str", "str"],
                    interactive=False,
                    label="Mapa de capítulos / episodios detectados",
                )

                with gr.Row():
                    chapter_range_input = gr.Textbox(
                        label="Capítulos a generar (vacío = libro completo; ej. '1' o '1-3, 5')",
                        placeholder="Vacío = producir todos los capítulos pendientes",
                    )
                    produce_btn = gr.Button("Iniciar / Reanudar producción del audiolibro", variant="primary", scale=1)

                prod_log = gr.Markdown("")
                prod_preview_audio = gr.Audio(label="Escuchar último capítulo generado", type="filepath")

                # --- Eventos de Drive y carga ---
                def _on_brand_change(brand):
                    projs = list_projects(brand, ws_root) if brand else []
                    first_p = projs[0] if projs else None
                    works = list_works(brand, first_p, ws_root) if (brand and first_p) else []
                    first_w = works[0] if works else None
                    files = ["Automático"] + (
                        list_manuscript_files_in_work(get_work_dir(brand, first_p, first_w, ws_root))
                        if (brand and first_p and first_w)
                        else []
                    )
                    return (
                        gr.update(choices=projs, value=first_p),
                        gr.update(choices=works, value=first_w),
                        gr.update(choices=files, value="Automático"),
                    )

                def _on_project_change(brand, proj):
                    works = list_works(brand, proj, ws_root) if (brand and proj) else []
                    first_w = works[0] if works else None
                    files = ["Automático"] + (
                        list_manuscript_files_in_work(get_work_dir(brand, proj, first_w, ws_root))
                        if (brand and proj and first_w)
                        else []
                    )
                    return gr.update(choices=works, value=first_w), gr.update(choices=files, value="Automático")

                def _on_work_change(brand, proj, work):
                    if not (brand and proj and work):
                        return gr.update(choices=["Automático"], value="Automático")
                    files = ["Automático"] + list_manuscript_files_in_work(get_work_dir(brand, proj, work, ws_root))
                    return gr.update(choices=files, value="Automático")

                def _refresh_drive():
                    brands = list_brands(ws_root)
                    first_b = brands[0] if brands else None
                    projs = list_projects(first_b, ws_root) if first_b else []
                    first_p = projs[0] if projs else None
                    works = list_works(first_b, first_p, ws_root) if (first_b and first_p) else []
                    first_w = works[0] if works else None
                    refs = [("Ninguna (voz base)", "Ninguna (voz base)")] + list_drive_voice_references(ws_root)
                    return (
                        gr.update(choices=brands, value=first_b),
                        gr.update(choices=projs, value=first_p),
                        gr.update(choices=works, value=first_w),
                        gr.update(choices=refs),
                        gr.update(choices=refs),
                        gr.update(choices=refs),
                        gr.update(choices=refs),
                    )

                drv_brand.change(_on_brand_change, inputs=[drv_brand], outputs=[drv_project, drv_work, drv_file])
                drv_project.change(_on_project_change, inputs=[drv_brand, drv_project], outputs=[drv_work, drv_file])
                drv_work.change(_on_work_change, inputs=[drv_brand, drv_project, drv_work], outputs=[drv_file])
                drv_refresh_btn.click(
                    _refresh_drive,
                    outputs=[drv_brand, drv_project, drv_work, lab_a_ref_drive, lab_b_ref_drive, p_a_ref_drv, p_b_ref_drv],
                )

                # Visibilidad de motores en Producción
                p_a_engine.change(
                    _toggle_engine_fields,
                    inputs=[p_a_engine],
                    outputs=[p_a_ckpt, p_a_kokoro, p_a_piper, p_a_ref_drv, p_a_ref_up],
                )

                def _toggle_voice_b(mode: str, b_eng: str, work_obj, b_ch_str: str):
                    active = mode in ("alternate", "custom")
                    is_cb = active and b_eng == "chatterbox"
                    is_kk = active and b_eng == "kokoro"
                    is_pp = active and b_eng == "piper"
                    rows = (
                        _format_chapters_table(work_obj.chapters, work_obj.output_dir, mode, b_ch_str)
                        if work_obj is not None
                        else []
                    )
                    return (
                        gr.update(visible=(mode == "custom")),
                        gr.update(visible=active),
                        gr.update(visible=is_cb),
                        gr.update(visible=is_kk),
                        gr.update(visible=is_pp),
                        gr.update(visible=is_cb),
                        gr.update(visible=is_cb),
                        gr.update(visible=is_cb),
                        gr.update(visible=is_cb),
                        gr.update(visible=is_cb),
                        gr.update(visible=(active and not is_cb)),
                        rows,
                    )

                for trigger in (voice_mode.change, p_b_engine.change, voice_b_chapters.change):
                    trigger(
                        _toggle_voice_b,
                        inputs=[voice_mode, p_b_engine, loaded_work_state, voice_b_chapters],
                        outputs=[
                            voice_b_chapters, p_b_engine, p_b_ckpt, p_b_kokoro, p_b_piper,
                            p_b_ref_drv, p_b_ref_up, p_b_exag, p_b_cfg, p_b_temp, p_b_spd,
                            chapters_table,
                        ],
                    )

                def _apply_loaded_work(work: LoadedWork, v_mode: str, b_ch_str: str):
                    total_words = sum(c.word_count for c in work.chapters)
                    is_dramatic = any(c.is_dramatic_script for c in work.chapters)
                    wpm = 108 if is_dramatic else 145
                    est_mins = max(1, round(total_words / wpm))
                    all_tags = []
                    for c in work.chapters:
                        for tg in c.detected_tags:
                            if tg not in all_tags:
                                all_tags.append(tg)
                    dramatic_badge = (
                        f"\n\n**Modo Guion Expresivo activado automáticamente** · Etiquetas detectadas: "
                        f"`{'`, `'.join('{' + t + '}' for t in all_tags)}` · Pausas `[p]/[pp]/[ppp]` activas · Líneas en negrita (SFX/⏱) omitidas al hablar."
                        if is_dramatic
                        else ""
                    )
                    warn_txt = ("\n\n> " + " ".join(work.warnings)) if work.warnings else ""
                    summary = (
                        f"**Obra cargada:** {work.metadata.title} · {work.source_summary}\n\n"
                        f"**Total:** {len(work.chapters)} episodios/capítulos · ~{total_words:,} palabras habladas · "
                        f"duración estimada ~{est_mins} min.{dramatic_badge}{warn_txt}"
                    )
                    rows = _format_chapters_table(work.chapters, work.output_dir, v_mode, b_ch_str)
                    return (
                        work,
                        summary,
                        work.metadata.title,
                        work.metadata.author,
                        work.metadata.brand,
                        str(work.output_dir),
                        work.discovered_cover,
                        rows,
                        str(work.output_dir),
                        gr.update(value=not is_dramatic),
                    )

                def _load_from_drive(brand, proj, work_name, chosen_file, v_mode, b_ch_str):
                    if not (brand and proj and work_name):
                        raise gr.Error("Selecciona Marca, Proyecto y Obra en Google Drive.")
                    wdir = get_work_dir(brand, proj, work_name, ws_root)
                    pref = None if (not chosen_file or chosen_file == "Automático") else chosen_file
                    loaded = load_work_from_directory(wdir, brand=brand, project=proj, preferred_file=pref)
                    return _apply_loaded_work(loaded, v_mode, b_ch_str)

                def _load_uploaded(files, title, v_mode, b_ch_str):
                    if not files:
                        raise gr.Error("Sube al menos un archivo .epub, .txt o .md.")
                    paths = [f if isinstance(f, str) else f.name for f in files]
                    base_out = (
                        (ws_root / DEFAULT_AUDIOBOOK_SUBDIR / sanitize_filename(title or "Obra"))
                        if ws_root.exists()
                        else (LOCAL_WORK_DIR / sanitize_filename(title or "Obra"))
                    )
                    loaded = load_from_uploaded_files(paths, work_title=title or "Mi Audiolibro", output_dir=base_out)
                    return _apply_loaded_work(loaded, v_mode, b_ch_str)

                def _load_pasted(title, body, v_mode, b_ch_str):
                    if not body or not body.strip():
                        raise gr.Error("Pega el texto de tu obra primero.")
                    chapters = split_text_into_chapters(body, default_title=title or "Capítulo 1")
                    out_dir = (
                        (ws_root / DEFAULT_AUDIOBOOK_SUBDIR / sanitize_filename(title or "Obra_Borrador"))
                        if ws_root.exists()
                        else (LOCAL_WORK_DIR / sanitize_filename(title or "Obra_Borrador"))
                    )
                    loaded = LoadedWork(
                        chapters=chapters,
                        metadata=BookMetadata(title=title or "Obra Borrador"),
                        output_dir=out_dir,
                        source_summary=f"Texto pegado ({len(chapters)} capítulos detectados)",
                    )
                    return _apply_loaded_work(loaded, v_mode, b_ch_str)

                # -------------------------------------------------------------
                # TAB 3: PAQUETE AUDIOLIBRO COMERCIAL (.ZIP + REPRODUCTOR HTML5)
                # -------------------------------------------------------------
                # Declaramos los outputs que se sincronizan desde Tab 2 antes de enlazar los botones
                # (se renderizan dentro de Tab 3 justo abajo)

            with gr.Tab("3. Paquete Comercial (.zip + Reproductor HTML5)"):
                gr.Markdown(
                    "Genera el **Paquete Audiolibro Comercial (`.zip`)** listo para entregar a compradores o vincular al QR del libro: "
                    "incluye pistas MP3 numeradas con portada ID3v2.3, `portada.jpg`, `lista_de_pistas.txt`, `guion_locucion.txt` y el "
                    "**reproductor web HTML5 offline (`reproductor_audiolibro.html`)**."
                )

                with gr.Row():
                    pkg_dir_input = gr.Textbox(
                        label="Carpeta .../Audiolibro en Google Drive",
                        placeholder="/content/drive/MyDrive/Nunos Editorial Workspace/Marcas/.../Audiolibro",
                    )
                    pkg_scan_btn = gr.Button("Inspeccionar pistas listas", variant="secondary")

                pkg_tracks_table = gr.Dataframe(
                    headers=["#", "Capítulo", "Archivo MP3", "Duración", "Voz"],
                    datatype=["number", "str", "str", "str", "str"],
                    interactive=False,
                    label="Pistas terminadas encontradas",
                )

                pkg_build_btn = gr.Button("Crear Paquete Audiolibro Comercial (.zip) en Drive", variant="primary")
                pkg_status = gr.Markdown("")
                pkg_zip_file = gr.File(label="Descargar Paquete Comercial (.zip)")

            # Enlazar botones de carga de Tab 2 (actualizan también pkg_dir_input de Tab 3 y prod_read_titles)
            load_outputs = [
                loaded_work_state, load_summary, meta_title, meta_author,
                meta_brand, meta_output_dir, meta_cover, chapters_table, pkg_dir_input, prod_read_titles,
            ]
            drv_load_btn.click(
                _load_from_drive,
                inputs=[drv_brand, drv_project, drv_work, drv_file, voice_mode, voice_b_chapters],
                outputs=load_outputs,
            )
            up_load_btn.click(
                _load_uploaded,
                inputs=[up_files, up_title, voice_mode, voice_b_chapters],
                outputs=load_outputs,
            )
            paste_load_btn.click(
                _load_pasted,
                inputs=[paste_title, paste_body, voice_mode, voice_b_chapters],
                outputs=load_outputs,
            )

            # Acción principal de producción (Tab 2)
            def _run_production(
                work_obj, title, author, brand, year, out_dir_str, cover_path,
                profile_key, read_titles, expand_nums, resume_flag,
                a_eng, a_ckpt, a_kk, a_pp, a_ref_drv, a_ref_up, a_exag, a_cfg, a_temp, a_spd,
                v_mode, b_ch_str,
                b_eng, b_ckpt, b_kk, b_pp, b_ref_drv, b_ref_up, b_exag, b_cfg, b_temp, b_spd,
                cast_mode, apply_dsp, fan_fx, fan_db,
                c_ref_c, c_ref_m, c_ref_ch, c_ref_au, c_ref_q, c_ref_b,
                range_str,
                progress=gr.Progress(track_tqdm=False),
            ):
                if work_obj is None or not work_obj.chapters:
                    raise gr.Error("Primero carga una obra en el Paso A.")

                out_dir = Path(out_dir_str.strip()) if out_dir_str and out_dir_str.strip() else work_obj.output_dir
                voice_a = _build_voice_spec(a_eng, a_ckpt, a_kk, a_pp, a_ref_up, a_ref_drv, a_exag, a_cfg, a_temp, a_spd)
                voice_b = _build_voice_spec(b_eng, b_ckpt, b_kk, b_pp, b_ref_up, b_ref_drv, b_exag, b_cfg, b_temp, b_spd)
                custom_cast = _build_custom_cast_map(voice_a, c_ref_c, c_ref_m, c_ref_ch, c_ref_au, c_ref_q, c_ref_b)

                ch_voices: Dict[int, VoiceSpec] = {}
                if v_mode == "alternate":
                    for ch in work_obj.chapters:
                        ch_voices[ch.index] = voice_a if ch.index % 2 == 1 else voice_b
                elif v_mode == "custom":
                    b_set = set(_parse_index_selection(b_ch_str, len(work_obj.chapters)))
                    for ch in work_obj.chapters:
                        ch_voices[ch.index] = voice_b if ch.index in b_set else voice_a

                selected = _parse_index_selection(range_str, len(work_obj.chapters)) if range_str and range_str.strip() else None

                meta = BookMetadata(
                    title=title or work_obj.metadata.title,
                    author=author or work_obj.metadata.author,
                    brand=brand or work_obj.metadata.brand,
                    year=year or "2026",
                    narrator=voice_a.resolved_label(),
                    cover_path=cover_path or work_obj.metadata.cover_path,
                )

                def _cb(frac: float, msg: str):
                    progress(max(0.0, min(1.0, frac)), desc=msg)

                report = produce_audiobook(
                    chapters=work_obj.chapters,
                    metadata=meta,
                    default_voice=voice_a,
                    profile_key=profile_key,
                    output_dir=out_dir,
                    engine_manager=engine_manager,
                    chapter_voices=ch_voices,
                    selected_indices=selected,
                    resume=resume_flag,
                    read_titles_aloud=read_titles,
                    expand_numbers=expand_nums,
                    cast_mode=cast_mode,
                    custom_character_voices=custom_cast,
                    apply_register_dsp=apply_dsp,
                    add_fan_ambience=fan_fx,
                    fan_base_level_db=float(fan_db),
                    progress_cb=_cb,
                )

                rows = _format_chapters_table(work_obj.chapters, out_dir, v_mode, b_ch_str)
                last_audio = str(report.tracks[-1].path) if report.tracks else None
                log_md = (
                    f"### Producción completada en `{out_dir}`\n"
                    f"- **Capítulos / episodios generados ahora:** {report.generated_count}\n"
                    f"- **Reanudados (ya existían en Drive):** {report.resumed_count}\n"
                    f"- **Duración total acumulada:** {format_duration(report.total_duration_sec)}\n"
                    f"- **Archivos auxiliares guardados:** `lista_de_pistas.txt` y `guion_locucion.txt`\n\n"
                    f"Ve a la pestaña **3. Paquete Comercial (.zip + Reproductor HTML5)** para empaquetar tu audiolibro listo para vender."
                )
                return rows, log_md, last_audio, str(out_dir)

            produce_btn.click(
                _run_production,
                inputs=[
                    loaded_work_state, meta_title, meta_author, meta_brand, meta_year, meta_output_dir, meta_cover,
                    prod_profile, prod_read_titles, prod_expand_nums, prod_resume,
                    p_a_engine, p_a_ckpt, p_a_kokoro, p_a_piper, p_a_ref_drv, p_a_ref_up, p_a_exag, p_a_cfg, p_a_temp, p_a_spd,
                    voice_mode, voice_b_chapters,
                    p_b_engine, p_b_ckpt, p_b_kokoro, p_b_piper, p_b_ref_drv, p_b_ref_up, p_b_exag, p_b_cfg, p_b_temp, p_b_spd,
                    prod_cast_mode, prod_apply_dsp, prod_fan_fx, prod_fan_db,
                    cast_ref_c, cast_ref_m, cast_ref_ch, cast_ref_au, cast_ref_q, cast_ref_b,
                    chapter_range_input,
                ],
                outputs=[chapters_table, prod_log, prod_preview_audio, pkg_dir_input],
            )

            # Acciones de Tab 3 (Inspeccionar y Empaquetar ZIP comercial)
            def _scan_pkg_dir(dir_str: str):
                if not dir_str or not Path(dir_str.strip()).exists():
                    raise gr.Error("Indica una carpeta .../Audiolibro válida que contenga MP3.")
                d = Path(dir_str.strip())
                tracks = discover_produced_tracks(d)
                rows = [
                    [t.index, t.title, t.filename, format_duration(t.duration_sec), t.voice_label]
                    for t in tracks
                ]
                total = sum(t.duration_sec for t in tracks)
                status = (
                    f"Se encontraron **{len(tracks)} pistas MP3** (duración total **{format_duration(total)}**) en `{d}`."
                    if tracks
                    else f"No hay archivos MP3 todavía en `{d}`."
                )
                return rows, status

            def _build_pkg_zip(dir_str: str, title: str, author: str, brand: str, year: str, cover_path: Optional[str]):
                if not dir_str or not Path(dir_str.strip()).exists():
                    raise gr.Error("Indica una carpeta .../Audiolibro válida.")
                d = Path(dir_str.strip())
                tracks = discover_produced_tracks(d)
                if not tracks:
                    raise gr.Error("No hay pistas MP3 terminadas en esta carpeta.")

                meta = BookMetadata(
                    title=title or d.parent.name or "Audiolibro",
                    author=author or "Autor",
                    brand=brand or "Nunos Editorial",
                    year=year or "2026",
                    cover_path=cover_path,
                )
                zip_path = build_commercial_zip(d, meta, tracks=tracks)
                size_mb = zip_path.stat().st_size / (1024 * 1024)
                rows = [
                    [t.index, t.title, t.filename, format_duration(t.duration_sec), t.voice_label]
                    for t in tracks
                ]
                status = (
                    f"### Paquete comercial creado y guardado en Drive\n"
                    f"- **Archivo:** `{zip_path}` ({size_mb:.1f} MB)\n"
                    f"- **Incluye:** {len(tracks)} pistas MP3 con portada ID3v2.3, `portada.jpg`, "
                    f"`lista_de_pistas.txt`, `guion_locucion.txt` y `reproductor_audiolibro.html` (offline)."
                )
                return rows, status, str(zip_path)

            pkg_scan_btn.click(_scan_pkg_dir, inputs=[pkg_dir_input], outputs=[pkg_tracks_table, pkg_status])
            pkg_build_btn.click(
                _build_pkg_zip,
                inputs=[pkg_dir_input, meta_title, meta_author, meta_brand, meta_year, meta_cover],
                outputs=[pkg_tracks_table, pkg_status, pkg_zip_file],
            )

    return demo


def launch_studio(
    share: bool = True,
    workspace_root: Optional[str] = None,
    server_port: Optional[int] = None,
    debug: bool = False,
) -> None:
    """Lanza la interfaz Gradio compatible con Gradio 6.x y 5.x."""
    demo = build_studio_app(workspace_root=workspace_root)
    theme = gr.themes.Soft(
        primary_hue="amber",
        secondary_hue="slate",
        neutral_hue="slate",
    )

    launch_kwargs = {
        "share": share,
        "debug": debug,
        "show_error": True,
    }
    if server_port is not None:
        launch_kwargs["server_port"] = server_port

    # En Gradio 6+, theme y css se pasan en launch()
    sig = inspect.signature(demo.launch)
    if "theme" in sig.parameters:
        launch_kwargs["theme"] = theme
    if "css" in sig.parameters:
        launch_kwargs["css"] = CUSTOM_CSS

    demo.queue(default_concurrency_limit=1).launch(**launch_kwargs)
