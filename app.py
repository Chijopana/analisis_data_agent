"""Agente de Análisis de Datos — interfaz Streamlit.

Este fichero es solo presentación y estado de sesión. Toda la lógica vive en
``src/agent/`` para poder probarla sin levantar Streamlit.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd
import streamlit as st

from agent import __version__
from agent.config import get_settings
from agent.engines import ENGINES, ResultCache, run_analysis
from agent.export import safe_filename, to_csv_bytes
from agent.llm import build_schema_context
from agent.loader import Dataset
from agent.models import AgentError
from agent.profiling import profile
from agent.redaction import redacted_columns
from agent.rules_engine import suggested_questions
from agent.ui import components as ui
from agent.ui import theme

SETTINGS = get_settings()

logging.basicConfig(
    level=getattr(logging, SETTINGS.log_level, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

st.set_page_config(
    page_title="Agente de Análisis de Datos",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
theme.inject()


# --------------------------------------------------------------------------- #
# Estado de sesión
# --------------------------------------------------------------------------- #
def _init_state() -> None:
    defaults = {
        "chat_history": [],
        "pending_question": None,
        "cache": ResultCache(SETTINGS.cache_max_entries),
        "dataset_key": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


@st.cache_data(show_spinner=False, max_entries=4)
def _load_dataset(payload: bytes, filename: str) -> Dataset:
    """Cachea por *contenido* del fichero, no por el objeto de Streamlit."""
    from agent.loader import load_dataframe

    return load_dataframe(payload, filename, SETTINGS)


def _reset_conversation() -> None:
    st.session_state.chat_history = []
    st.session_state.pending_question = None


# --------------------------------------------------------------------------- #
# Barra lateral
# --------------------------------------------------------------------------- #
def render_sidebar() -> dict[str, object]:
    with st.sidebar:
        st.markdown("### Configuración")

        engine_labels = [engine.label for engine in ENGINES]
        engine_label = st.radio("Motor de análisis", engine_labels, index=0)
        engine = next(e for e in ENGINES if e.label == engine_label)
        st.caption(engine.description)

        if engine.key == "openai":
            if SETTINGS.has_openai_key:
                st.success(f"Modelo: `{SETTINGS.openai_model}`", icon=":material/check_circle:")
            else:
                st.error(
                    "Falta `OPENAI_API_KEY` en el `.env`. Este modo no funcionará.",
                    icon=":material/key_off:",
                )
        elif engine.key == "ollama":
            st.info(f"Modelo local: `{SETTINGS.ollama_model}`", icon=":material/computer:")

        if engine.key != "rules":
            with st.expander("Privacidad de los datos", expanded=False):
                destination = "OpenAI" if engine.key == "openai" else "tu instancia local de Ollama"
                st.markdown(
                    f"Se envían a **{destination}**: nombres de columna, tipos, número de filas "
                    f"y rangos mínimo/máximo."
                )
                if SETTINGS.llm_sample_rows > 0:
                    st.markdown(
                        f"Además, **{SETTINGS.llm_sample_rows} filas de muestra**"
                        + (
                            " con los datos personales enmascarados."
                            if SETTINGS.llm_redact_pii
                            else " **sin enmascarar** (`LLM_REDACT_PII=false`)."
                        )
                    )
                else:
                    st.markdown("**No se envía ninguna fila de datos** (`LLM_SAMPLE_ROWS=0`).")
                st.caption(
                    "Ajusta `LLM_SAMPLE_ROWS` y `LLM_REDACT_PII` en el `.env`. "
                    "El modo local por reglas no envía nada."
                )

        st.divider()
        st.markdown("### Presentación")
        show_chart = st.toggle("Mostrar gráficos", value=True)
        show_code = st.toggle(
            "Mostrar el código generado",
            value=False,
            help="Útil para auditar qué calculó realmente el modelo.",
        )
        max_rows = st.select_slider(
            "Filas por tabla",
            options=[25, 50, 100, 250, 500, 1000],
            value=100,
        )

        st.divider()
        cache: ResultCache = st.session_state.cache
        st.caption(f"Respuestas en caché: {len(cache)} / {SETTINGS.cache_max_entries}")
        left, right = st.columns(2)
        if left.button("Limpiar chat", width=ui.STRETCH):
            _reset_conversation()
            st.rerun()
        if right.button("Limpiar caché", width=ui.STRETCH):
            cache.clear()
            st.rerun()

        st.caption(f"v{__version__}")

    return {
        "engine_key": engine.key,
        "show_chart": show_chart,
        "show_code": show_code,
        "max_rows": max_rows,
    }


# --------------------------------------------------------------------------- #
# Pestañas
# --------------------------------------------------------------------------- #
def render_chat_tab(dataset: Dataset, options: dict[str, object], dark_mode: bool) -> None:
    df = dataset.frame

    if not st.session_state.chat_history:
        st.caption("Sugerencias basadas en las columnas de tu dataset:")
        suggestions = suggested_questions(df, limit=4)
        columns = st.columns(2)
        for index, suggestion in enumerate(suggestions):
            if columns[index % 2].button(suggestion, key=f"sug_{index}", width=ui.STRETCH):
                st.session_state.pending_question = suggestion

    for index, message in enumerate(st.session_state.chat_history):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                ui.render_result(
                    message["result"],
                    key=f"hist_{index}",
                    max_rows=int(options["max_rows"]),
                    show_chart=bool(options["show_chart"]),
                    show_code=bool(options["show_code"]),
                    dark_mode=dark_mode,
                )

    typed = st.chat_input("Pregunta algo sobre tus datos…")
    question = st.session_state.pending_question or typed

    if not question:
        return

    st.session_state.pending_question = None
    st.session_state.chat_history.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Analizando…"):
                result = run_analysis(
                    question,
                    df,
                    str(options["engine_key"]),
                    cache=st.session_state.cache,
                    settings=SETTINGS,
                )
        except AgentError as exc:
            st.error(str(exc), icon=":material/error:")
            st.session_state.chat_history.pop()
            return
        except Exception:
            logging.getLogger(__name__).exception("Fallo inesperado analizando la pregunta")
            st.error(
                "Ha ocurrido un error inesperado al analizar la pregunta. "
                "Revisa los logs del servidor para el detalle.",
                icon=":material/error:",
            )
            st.session_state.chat_history.pop()
            return

        st.session_state.chat_history.append({"role": "assistant", "result": result})
        # Se pinta aquí mismo y NO se llama a `st.rerun()`: un rerun vuelve a
        # ejecutar el script con el botón de sugerencia aún en estado pulsado,
        # y la pregunta se respondía y renderizaba dos veces. En la siguiente
        # interacción este mensaje ya sale del bucle del historial.
        ui.render_result(
            result,
            key=f"hist_{len(st.session_state.chat_history) - 1}",
            max_rows=int(options["max_rows"]),
            show_chart=bool(options["show_chart"]),
            show_code=bool(options["show_code"]),
            dark_mode=dark_mode,
        )


def render_explore_tab(dataset: Dataset, max_rows: int) -> None:
    df = dataset.frame

    st.markdown("#### Cómo se ha interpretado el dataset")
    ui.schema_overview(df)

    if dataset.notes:
        with st.expander("Ajustes aplicados al cargar", expanded=False):
            for note in dataset.notes:
                st.markdown(f"- {note}")

    st.markdown("#### Vista de los datos")
    search = st.text_input(
        "Filtrar filas",
        placeholder="Escribe para buscar en todas las columnas de texto…",
        help="Filtro sencillo por coincidencia de texto; no modifica el dataset original.",
    )

    view = df
    if search.strip():
        text_columns = [c for c in df.columns if pd.api.types.is_object_dtype(df[c])]
        if text_columns:
            mask = pd.Series(False, index=df.index)
            for column in text_columns:
                mask |= df[column].astype(str).str.contains(search.strip(), case=False, na=False)
            view = df[mask]
            st.caption(f"{len(view):,} de {len(df):,} filas coinciden.")
        else:
            st.caption("No hay columnas de texto sobre las que filtrar.")

    st.dataframe(view.head(max_rows), width=ui.STRETCH, hide_index=True)
    st.download_button(
        "Descargar dataset completo (CSV)",
        data=to_csv_bytes(df),
        file_name=safe_filename(Path(dataset.name).stem, "_export.csv"),
        mime="text/csv",
    )
    st.caption(
        "Las descargas se sanean contra inyección de fórmulas: una celda que "
        "empieza por `=`, `+`, `-` o `@` se escapa para que Excel no la ejecute."
    )


def render_quality_tab(dataset: Dataset) -> None:
    report = profile(dataset.frame)

    left, right = st.columns([1, 2])
    with left:
        ui.kpi("Calidad estimada", f"{report.score}/100")
    with right:
        st.markdown("**Incidencias detectadas**")
        if report.issues:
            for issue in report.issues:
                st.markdown(f"- {issue}")
        else:
            st.markdown("- Sin incidencias reseñables.")

    st.markdown("#### Perfil por columna")
    st.dataframe(report.per_column, width=ui.STRETCH, hide_index=True)

    nulls = report.per_column[report.per_column["nulos"] > 0]
    if not nulls.empty:
        from agent.models import ChartSpec

        ui.render_chart(
            nulls,
            ChartSpec(type="hbar", x="columna", y="nulos", title="Valores nulos por columna"),
            key="quality_nulls",
            dark_mode=theme.is_dark_mode(),
        )

    st.caption(
        f"Memoria en uso: {report.memory_mb} MB · "
        f"{report.duplicate_rows:,} filas duplicadas · {report.total_nulls:,} nulos en total."
    )


def render_security_tab(dataset: Dataset, engine_key: str) -> None:
    st.markdown("#### Cómo se ejecuta el código generado por IA")
    st.markdown(
        "- **Validación estática previa:** lista de *permitidos* derivada de la API pública de "
        "pandas/numpy. Se rechaza todo lo demás: `import`, `eval`, `exec`, `open`, `while`, "
        "`lambda`, atributos privados, cualquier `read_*` y cualquier `to_*` que escriba a disco.\n"
        f"- **Aislamiento de proceso:** el código corre en un subproceso con un límite duro de "
        f"{SETTINGS.sandbox_timeout_s} s, el entorno sin claves de API y un directorio de trabajo "
        "temporal. Un bucle infinito mata al hijo, no al servidor.\n"
        "- **Frontera de datos:** el resultado vuelve como JSON, nunca como *pickle*, para que el "
        "proceso principal no deserialice objetos influidos por el modelo.\n"
        f"- **Límites de ingesta:** {SETTINGS.max_upload_mb} MB, "
        f"{SETTINGS.max_rows:,} filas y {SETTINGS.max_columns} columnas como máximo."
    )
    st.info(
        "Esto es defensa en profundidad, no un sandbox del sistema operativo. Para exponer la app "
        "a terceros, despliégala en contenedor sin red y con el sistema de ficheros de solo "
        "lectura (ver `Dockerfile`).",
        icon=":material/shield:",
    )

    st.markdown("#### Qué sale de tu equipo")
    if engine_key == "rules":
        st.success("Motor local por reglas: **ningún dato sale del equipo**.", icon=":material/lock:")
        return

    destination = "la API de OpenAI" if engine_key == "openai" else "tu Ollama local"
    st.markdown(f"Con el motor seleccionado, esto es **exactamente** lo que se envía a {destination}:")

    payload = build_schema_context(
        dataset.frame,
        sample_rows=SETTINGS.llm_sample_rows,
        redact=SETTINGS.llm_redact_pii,
    )
    st.json(payload, expanded=False)

    treatment = redacted_columns([str(c) for c in dataset.frame.columns])
    if treatment and SETTINGS.llm_redact_pii:
        st.caption(
            "Columnas tratadas antes de enviarse: "
            + ", ".join(f"`{column}` ({how})" for column, how in treatment.items())
        )


# --------------------------------------------------------------------------- #
# Página
# --------------------------------------------------------------------------- #
ui.hero(
    "Agente de Análisis de Datos",
    "Sube un CSV o un Excel y pregunta en lenguaje natural. Obtienes la respuesta, la tabla, "
    "el gráfico y el código que se ejecutó para llegar hasta ahí.",
)

options = render_sidebar()
dark_mode = theme.is_dark_mode()

uploaded = st.file_uploader(
    "Archivo de datos",
    type=["csv", "xlsx", "xls"],
    help=f"CSV o Excel, hasta {SETTINGS.max_upload_mb} MB.",
    label_visibility="collapsed",
)

if uploaded is None:
    ui.empty_state(
        "Empieza subiendo un archivo",
        "CSV o Excel. En la carpeta data/ del repositorio hay datasets de ejemplo para probar la aplicación.",
    )
    st.stop()

try:
    dataset = _load_dataset(uploaded.getvalue(), uploaded.name)
except AgentError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()
except Exception:
    logging.getLogger(__name__).exception("Fallo leyendo el fichero subido")
    st.error("No se pudo leer el archivo. ¿Es un CSV o Excel válido?", icon=":material/error:")
    st.stop()

# Cambiar de dataset invalida la conversación: las respuestas ya no aplican.
dataset_key = f"{uploaded.name}:{len(uploaded.getvalue())}"
if st.session_state.dataset_key != dataset_key:
    st.session_state.dataset_key = dataset_key
    _reset_conversation()

df = dataset.frame
metrics = st.columns(4)
metrics[0].metric("Filas", f"{len(df):,}")
metrics[1].metric("Columnas", f"{len(df.columns):,}")
metrics[2].metric("Nulos", f"{int(df.isna().sum().sum()):,}")
metrics[3].metric("Duplicados", f"{int(df.duplicated().sum()):,}")

if dataset.truncated:
    st.warning(
        f"El archivo tenía {dataset.source_rows:,} filas; se analizan las primeras "
        f"{len(df):,} para proteger la memoria del servidor.",
        icon=":material/warning:",
    )

tab_chat, tab_explore, tab_quality, tab_security = st.tabs(
    ["Chat", "Exploración", "Calidad", "Seguridad y privacidad"]
)

with tab_chat:
    render_chat_tab(dataset, options, dark_mode)
with tab_explore:
    render_explore_tab(dataset, int(options["max_rows"]))
with tab_quality:
    render_quality_tab(dataset)
with tab_security:
    render_security_tab(dataset, str(options["engine_key"]))
