# Changelog

Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/).

## [2.0.0] — 2026-09-19

Reescritura completa. El detalle de qué estaba mal y por qué está en
[`docs/AUDITORIA.md`](docs/AUDITORIA.md).

### Seguridad

- **CRÍTICO — Cerrada una vía de ejecución remota de código.** El validador
  usaba lista negra y dejaba pasar `pd.read_pickle(url)`, que deserializa con
  `pickle` y ejecuta código arbitrario. Sustituido por una **lista de permitidos**
  derivada de la API pública de pandas/numpy.
- **CRÍTICO — Cerrada la escritura y lectura arbitraria de ficheros.** `to_csv`,
  `to_excel`, `to_clipboard`, `read_html` (SSRF), `read_sql` y compañía no
  estaban bloqueados.
- **ALTO — Bloqueada la evaluación dinámica** por método: `df.eval()`,
  `pd.eval()` y `.query()`.
- **ALTO — El código generado ya no puede tumbar el servidor.** Se ejecuta en un
  subproceso aislado (`python -I`) con *timeout* duro, límite de memoria en
  POSIX, entorno sin secretos y directorio de trabajo temporal.
- **ALTO — El resultado del subproceso vuelve como JSON, no como pickle**, para
  no deserializar objetos influidos por el modelo en el proceso principal.
- **ALTO — Añadida redacción de datos personales** antes de enviar nada a un
  modelo externo, con control por `LLM_SAMPLE_ROWS` y `LLM_REDACT_PII`, y una
  pestaña que muestra el JSON exacto que se enviará.
- **MEDIO — Descargas saneadas contra inyección de fórmulas** (CSV injection):
  las celdas que empiezan por `=`, `+`, `-` o `@` se escapan.
- **MEDIO — Límite de subida aplicado en el servidor** vía
  `.streamlit/config.toml`; antes el límite real eran los 200 MB por defecto.
- **MEDIO — Trazas de error ya no llegan al navegador**
  (`showErrorDetails = "none"`).

### Corregido

- `describe(datetime_is_numeric=True)`: argumento eliminado en pandas 2.0, la
  rama de "resumen estadístico" **siempre fallaba**.
- `is_categorical_dtype`: obsoleto en pandas 2.2, eliminado en pandas 3.
- Rama `"más vendido"` inalcanzable: comparaba con acentos contra texto ya
  normalizado sin ellos.
- `.dt` sobre una columna de fecha aún en texto (`AttributeError`).
- `IndexError` al no haber columnas numéricas.
- `json.loads` sin protección ante respuestas no-JSON del modelo.
- Slider de vista previa roto con datasets de menos de 5 filas.
- `except Exception` sobre toda la interfaz, que borraba la página entera.
- Historial de chat que perdía los tipos al repintar (fechas como texto).
- Caché de respuestas sin límite, ahora LRU acotada.
- `@st.cache_data` sobre el objeto de subida: la caché de Streamlit es global
  entre sesiones y podía servir el dataset de un usuario a otro.
- `"id" in "unidades"` clasificaba la columna de unidades como identificador y
  la dejaba fuera de las métricas.
- Un CSV de solo cabecera (0 filas) tumbaba la app al promediar `NaN`.
- `st.rerun()` tras pulsar un botón lo re-disparaba: la pregunta se respondía y
  pintaba dos veces.

### Eliminado

- `_enforce_most_sold_answer`, que sobrescribía en silencio la respuesta del LLM
  con un cálculo fijo sobre `producto`/`unidades`.
- `src/ai_engine.py` y `src/ollama_engine.py`, duplicados entre sí; ahora hay un
  único cliente parametrizado en `src/agent/llm.py`.

### Añadido

- **~150 tests**, incluidos los vectores de evasión del sandbox como pruebas de
  regresión.
- **CI en GitHub Actions**: lint, formato, tipos, tests en Python 3.10 y 3.12,
  arranque de la app, auditoría de dependencias y comprobación de que no hay
  secretos versionados.
- **Dockerfile endurecido**: usuario sin privilegios, solo lectura, sin
  capacidades.
- `pyproject.toml`, `Makefile`, `LICENSE` (MIT), `CHANGELOG.md`,
  `docs/AUDITORIA.md`.
- **Motor por reglas reescrito para cualquier dataset**: infiere el rol de cada
  columna (fecha / métrica / dimensión / identificador) en vez de asumir
  `producto` y `unidades`. Nuevas reglas: atípicos, ingresos derivados,
  distribución, totales y promedios por dimensión.
- **Preguntas sugeridas generadas a partir de las columnas reales** del fichero
  subido.
- **Degradación elegante**: si el modelo falla, responde el motor local con un
  aviso visible en lugar de un error.
- **Pestaña de calidad**: perfil por columna, incidencias y puntuación.
- **Pestaña de seguridad y privacidad** con el payload real que se enviará.
- Carga más robusta: detección de formato por firma, de separador, de
  codificación, tipado de fechas y números guardados como texto, columnas
  duplicadas renombradas.
- Exportación a Excel además de CSV, y filtro de texto en la exploración.
- Gráficos con tema propio: paleta validada para daltonismo, barras
  horizontales cuando las etiquetas son largas, cola agrupada en «Otros», modo
  oscuro y cifra destacada en lugar de un gráfico de una sola barra.
- Logging estructurado y configuración centralizada en `src/agent/config.py`.

### Cambiado

- Dependencias acotadas con tope de versión mayor; `numpy` declarado
  explícitamente.
- `use_container_width` migrado a `width="stretch"` (obsoleto desde Streamlit
  1.49).
- Los motores pasan a llamarse *Local (reglas)*, *IA local (Ollama)* e *IA en la
  nube (OpenAI)*.

## [1.0.0]

Versión inicial.
