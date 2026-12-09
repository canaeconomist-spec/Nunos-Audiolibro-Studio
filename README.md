# Nunos Audiolibro Studio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/canaeconomist-spec/Nunos-Audiolibro-Studio/blob/main/Nunos_Audiolibro_Studio.ipynb)

Estudio independiente de producción de **audiolibros realistas, expresivos, cero robóticos y 100 % legales para vender**, diseñado para correr a **$0 de costo** en **Google Colab (GPU NVIDIA T4 gratuita)** con interfaz visual **Gradio** (PC, tablet y teléfono) e integración directa con **Google Drive**.

- **Cero espacio en tu PC:** los modelos, cachés y audios viven solo en la sesión temporal de Colab y en tu carpeta `.../Audiolibro` de Google Drive.
- **100 % comercial:** solo usa motores y voces permisivas para venta de audiolibros (sin XTTS-v2, F5-TTS, Fish Speech ni Edge TTS).

---

## Motores neuronales incluidos (100 % legales para vender)

| Motor | Rol | Licencia | Lo mejor para |
| :--- | :--- | :--- | :--- |
| **Chatterbox Multilingual (`v3` / `v2`)** | Motor Principal | **MIT** | Máxima expresividad humana, emoción controlada (`exaggeration`, `cfg_weight`, `temperature`) y **clonación de tu propia voz** con 15–30 s limpios. |
| **Kokoro-82M (`fp32` + `espeak-ng`)** | Motor Secundario | **Apache 2.0** | Producción rápida, cálida y ultra limpia en español (`ef_dora`, `em_alex`, `em_santa`) con expansión de números y romanos. |
| **Piper Latinoamericano (`ONNX`)** | Motor Opcional LATAM | Voces **Apache 2.0** (`es_MX-claude-high`) y **Unlicense** (`es_MX-ald-medium`) | Acento mexicano / latinoamericano natural y veloz. |

---

## Guía rápida paso a paso (5 minutos)

### 1. Abrir en Google Colab y activar la GPU T4 gratuita
1. Haz clic en el botón azul **Open in Colab** al inicio de este documento.
2. En Colab, verifica la GPU: menú **Entorno de ejecución → Cambiar tipo de entorno de ejecución → `GPU T4` → Guardar**.
3. Pulsa **Entorno de ejecución → Ejecutar todo** (`Ctrl+F9`).
4. Cuando Colab solicite permiso para montar **Google Drive**, acepta con la cuenta donde vive tu carpeta `Nunos Editorial Workspace`.
5. En ~2–3 minutos aparecerá el enlace público (`https://....gradio.live`). Ábrelo desde tu PC, tablet o teléfono.

### 2. Clonar tu voz (opcional, recomendado para obras íntimas)
1. Graba **15 a 30 segundos** leyendo en voz natural (silencio de fondo, sin eco ni música). Consulta la guía detallada en [`docs/guia_clonacion_voz.md`](docs/guia_clonacion_voz.md).
2. Guarda el audio (`.wav`, `.mp3` o `.m4a`) en Google Drive dentro de:
   ```text
   Nunos Editorial Workspace / Voces_Referencia / mi_voz.wav
   ```
   *(También puedes subirlo directamente desde la interfaz Gradio).*
3. En la pestaña **1. Laboratorio rápido**, elige **Chatterbox Multilingual**, selecciona tu archivo de referencia y prueba un fragmento de 5–10 segundos.

### 3. Producir tu primer audiolibro o guion dramatizado (`.docx`, `.epub`, `.txt`) con guardado seguro en Drive
1. Sube tu manuscrito (`.docx`, `.epub`, `.txt`, `.md` o carpeta de capítulos) directamente en la pestaña **2** o colócalo en Google Drive dentro de:
   ```text
   Nunos Editorial Workspace / Marcas / {Marca} / {Proyecto} / {Obra} /
   ```
2. **Soporte nativo de Guiones Expresivos (`.docx`):** si tu guion incluye etiquetas de registro vocal (`{N}`, `{G}`, `{R}`, `{F}`, `{S}`, `{A}`, `{L}`, `{C}`) y personajes (`{M}`, `{CH}`, `{AU}`, `{Q}`, `{B}`), pausas (`[p]`, `[pp]`, `[ppp]`) y acotaciones en negrita (`SFX`, `⏱`, `Ficha`), el estudio:
   - Omite automáticamente el índice, la ficha técnica y las líneas de efectos en negrita (respetando sus pausas `[p]/[pp]/[ppp]`).
   - Limpia las acotaciones actorales entre paréntesis `(lejos, dulcísima)` sin leerlas en voz alta y aplica acústica espacial cuando corresponde.
   - Cambia automáticamente de expresividad, ritmo, reparto multi-voz y modelado acústico (`-3 st` nasal para `{C}`, `-2 st` grave para `{G}`, susurro íntimo para `{S}`, etc.).
   - Permite activar una cama ambiental procedimental opcional de ventilador + `clac` cada 11 s (100 % libre de derechos).
3. Pulsa **Iniciar / Reanudar producción del audiolibro**. Cada episodio/capítulo masterizado (`-16 LUFS / -1 dBTP · MP3 192 kbps · ID3v2.3 con portada`) se guarda de inmediato en `.../Audiolibro/`.
   - Si Colab se pausa o cierra a mitad de una temporada larga, vuelve a abrir y ejecuta de nuevo: **reanudará exactamente en el primer episodio faltante sin perder ningún avance**.

### 4. Generar el Paquete Comercial (`.zip`) listo para vender o vincular a QR
En la pestaña **3. Paquete Comercial**, haz clic en **Crear Paquete Audiolibro Comercial (.zip) en Drive**. El archivo incluirá:
- Pistas MP3 numeradas con metadatos ID3v2.3 y portada incrustada (`01_Prologo.mp3`, `02_...mp3`, …).
- `portada.jpg`
- `lista_de_pistas.txt`
- `guion_locucion.txt`
- `reproductor_audiolibro.html` — reproductor web HTML5 100 % offline, claro/oscuro, compatible con móvil/tablet/PC, con memoria automática del minuto donde se quedó el oyente.

---

## Estructura del repositorio

```text
Nunos-Audiolibro-Studio/
├── README.md
├── LICENSE
├── requirements.txt
├── Nunos_Audiolibro_Studio.ipynb      # Cuaderno 1-clic para Google Colab GPU T4
├── nunos_studio/
│   ├── config.py                      # Rutas de Drive, perfiles prosódicos, voces y estándar -16 LUFS
│   ├── text_processing.py             # Limpieza Markdown, números/romanos en español y pausas reales
│   ├── manuscript_loader.py           # Navegador Drive (Marcas/Proyecto/Obra) y lector .epub/.txt/carpetas
│   ├── engines/
│   │   ├── __init__.py                # EngineManager con carga diferida y control de VRAM en T4
│   │   ├── chatterbox_engine.py       # Chatterbox Multilingual (MIT) + caché de embeddings de voz
│   │   ├── kokoro_engine.py           # Kokoro-82M fp32 (Apache 2.0) + espeak-ng
│   │   └── piper_engine.py            # Piper ONNX (es_MX-claude-high / es_MX-ald-medium)
│   ├── audio_mastering.py             # Fades anti-clic, silencio muerto, 2-pass -16 LUFS, MP3 192k + ID3v2.3
│   ├── production.py                  # Producción por capítulo/libro, guardado atómico y reanudación segura
│   ├── packager.py                    # Generador de .zip comercial + reproductor HTML5 offline
│   └── ui.py                          # Interfaz Gradio (Laboratorio, Producción y Empaquetado)
├── templates/
│   └── reproductor_audiolibro.html    # Plantilla del reproductor HTML5 offline
└── docs/
    └── guia_clonacion_voz.md          # Guía para grabar 15–30 s limpios de voz de referencia
```

---

## Licencia

Este proyecto se distribuye bajo licencia **MIT** (ver [`LICENSE`](LICENSE)). Todos los motores de voz y modelos configurados permiten la producción y comercialización legal de audiolibros.
