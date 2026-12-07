# Guía rápida: cómo grabar 20 segundos limpios para clonar tu voz

Con **Chatterbox Multilingual (`MIT`)** basta una sola muestra limpia de **15 a 30 segundos** para clonar tu timbre, cadencia e intención en español — sin entrenar modelos ni pagar suscripciones.

## 1. Preparación en 1 minuto (sin equipo caro)
- **Usa el micrófono de tu teléfono o unos auriculares con cable** a unos 15–20 cm de tu boca (ligeramente en diagonal para evitar golpes de aire en las "p" y "t").
- **Busca una habitación sin eco:** un dormitorio con cortinas, cama o un clóset entreabierto absorbe reverberación mucho mejor que una sala vacía.
- **Apaga fuentes de ruido:** ventiladores, aire acondicionado y notificaciones del teléfono.
- **No añadas música ni efectos** (ni eco, ni compresión agresiva). Nunos Audiolibro Studio limpia automáticamente los silencios extremos y el retumbe grave al cargar tu muestra.

## 2. Duración y formato ideales
- **Duración óptima:** **18 a 25 segundos** de habla continua y natural.
- **Formato:** `.wav` (ideal), `.m4a` (grabadora de voz del móvil) o `.mp3` a buena calidad.
- **Dónde guardarla:** súbela a tu Google Drive en:
  ```text
  Nunos Editorial Workspace / Voces_Referencia / nombre_de_tu_voz.wav
  ```
  También puedes crear varias referencias según el tono de cada libro (por ejemplo, `voz_intima.wav` para *Luz Baja* y `voz_narrativa.wav` para no ficción).

## 3. Guion sugerido para grabar tu muestra (léelo despacio, ~20 s)

> «Hay tardes en las que la luz entra despacio por la ventana y cambia el color de las paredes. No hace falta correr para llegar a ninguna parte; basta con respirar hondo, escuchar el silencio de la casa y dejar que cada palabra encuentre su ritmo natural. A veces, una sola frase dicha con calma vale más que mil páginas apresuradas.»

## 4. Ajustes recomendados en Nunos Audiolibro Studio
- **Obras emotivas o poéticas (*Luz Baja*):**
  - Perfil: **Íntimo / Poético**
  - `exaggeration`: `0.55 – 0.65`
  - `cfg_weight`: `0.42 – 0.48` *(más bajo = cadencia más pausada y emotiva)*
  - `temperature`: `0.75 – 0.80`
- **Novela o ensayo clásico:**
  - Perfil: **Narrativo clásico**
  - `exaggeration`: `0.45 – 0.52`
  - `cfg_weight`: `0.50`
  - `temperature`: `0.72 – 0.78`
- **Consejo rápido:** si notas que en alguna frase la voz corre demasiado, baja `cfg_weight` a `0.40`; si notas variación excesiva en la pronunciación, baja `temperature` a `0.68`.
