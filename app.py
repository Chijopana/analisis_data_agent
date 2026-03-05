import hashlib
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.ai_engine import ask_llm, run_generated_code
from src.local_engine import ask_local
from src.ollama_engine import ask_ollama, run_generated_code as run_generated_code_ollama
from src.visualizer import build_chart, infer_chart_spec


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

st.set_page_config(page_title="Agente de Análisis de Datos", layout="wide")

st.markdown(
    """
    <style>
    .hero-box {
        border: 1px solid rgba(120,120,120,0.25);
        border-radius: 14px;
        padding: 18px;
        margin-bottom: 12px;
        background: linear-gradient(135deg, rgba(34,139,230,0.08), rgba(16,185,129,0.08));
    }
    .muted { opacity: 0.8; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _normalize_text(value: str) -> str:
    text = str(value or "").lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text)


def _extract_month_num(question: str) -> int | None:
    months = {
        "enero": 1,
        "febrero": 2,
        "marzo": 3,
        "abril": 4,
        "mayo": 5,
        "junio": 6,
        "julio": 7,
        "agosto": 8,
        "septiembre": 9,
        "setiembre": 9,
        "octubre": 10,
        "noviembre": 11,
        "diciembre": 12,
    }
    q = _normalize_text(question)
    for name, month_num in months.items():
        if name in q:
            return month_num
    return None


def _find_date_col(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        if _normalize_text(col) in {"fecha", "date", "datetime", "timestamp"}:
            return col
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    return None


@st.cache_data
def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > 50:
        raise ValueError("Archivo demasiado grande. Máximo permitido: 50 MB.")

    filename = uploaded_file.name.lower()
    if filename.endswith(".csv"):
        try:
            return pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="latin1")
    return pd.read_excel(uploaded_file)


def _dataset_fingerprint(df: pd.DataFrame) -> str:
    sample = df.head(30).to_json(orient="split", date_format="iso")
    raw = f"{tuple(df.columns)}|{df.shape}|{sample}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _data_quality(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "columna": df.columns,
            "tipo": [str(df[c].dtype) for c in df.columns],
            "nulos": [int(df[c].isna().sum()) for c in df.columns],
            "pct_nulos": [round(float(df[c].isna().mean() * 100), 2) for c in df.columns],
            "valores_unicos": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    ).sort_values("nulos", ascending=False)


def _enforce_most_sold_answer(
    question: str,
    source_df: pd.DataFrame,
    analysis: str,
    result_df: pd.DataFrame,
    chart_spec: dict[str, Any],
) -> tuple[str, pd.DataFrame, dict[str, Any]]:
    q = _normalize_text(question)
    asks_most_sold = "mas vendido" in q or "mas vendidos" in q
    if not asks_most_sold:
        return analysis, result_df, chart_spec

    if not {"producto", "unidades"}.issubset(source_df.columns):
        return analysis, result_df, chart_spec

    if "producto" in result_df.columns and "unidades" in result_df.columns and not result_df.empty:
        return analysis, result_df, chart_spec

    fixed = source_df.copy()
    month_num = _extract_month_num(question)
    date_col = _find_date_col(fixed)
    month_label = ""
    if month_num and date_col is not None:
        fixed[date_col] = pd.to_datetime(fixed[date_col], errors="coerce")
        fixed = fixed[fixed[date_col].dt.month == month_num]
        month_label = " en el mes solicitado"

    rebuilt = (
        fixed.groupby("producto", as_index=False)["unidades"]
        .sum()
        .sort_values("unidades", ascending=False)
        .head(10)
    )
    if rebuilt.empty:
        return analysis, result_df, chart_spec

    top_product = str(rebuilt.iloc[0]["producto"])
    top_units = float(rebuilt.iloc[0]["unidades"])
    fixed_analysis = (
        f"Producto(s) más vendido(s){month_label}: {top_product} lidera con {top_units:.0f} unidades. "
        f"Te muestro el top para contexto."
    )
    fixed_chart = {"type": "bar", "x": "producto", "y": "unidades", "title": "Top productos por unidades"}
    return fixed_analysis, rebuilt, fixed_chart


def run_analysis(question: str, df: pd.DataFrame, mode: str) -> dict[str, Any]:
    normalized_q = _normalize_text(question)
    cache_key = f"{mode}|{normalized_q}|{_dataset_fingerprint(df)}"

    if cache_key in st.session_state.analysis_cache:
        cached = dict(st.session_state.analysis_cache[cache_key])
        cached["cached"] = True
        return cached

    started = time.perf_counter()
    generated_code = ""

    if mode == "OpenAI API":
        llm_output = ask_llm(question, df)
        analysis = llm_output.analysis
        generated_code = llm_output.code
        result_df = run_generated_code(df, llm_output.code)
        chart_spec = llm_output.chart or infer_chart_spec(result_df)
    elif mode == "IA gratis (Ollama local)":
        llm_output = ask_ollama(question, df)
        analysis = llm_output.analysis
        generated_code = llm_output.code
        result_df = run_generated_code_ollama(df, llm_output.code)
        chart_spec = llm_output.chart or infer_chart_spec(result_df)
    else:
        local_output = ask_local(question, df)
        analysis = local_output.analysis
        result_df = local_output.result_df
        chart_spec = local_output.chart or infer_chart_spec(result_df)

    analysis, result_df, chart_spec = _enforce_most_sold_answer(
        question=question,
        source_df=df,
        analysis=analysis,
        result_df=result_df,
        chart_spec=chart_spec,
    )

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    response = {
        "analysis": analysis,
        "result_df": result_df,
        "chart_spec": chart_spec,
        "elapsed_ms": elapsed_ms,
        "mode": mode,
        "cached": False,
        "generated_code": generated_code,
    }
    st.session_state.analysis_cache[cache_key] = response
    return response


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "analysis_cache" not in st.session_state:
    st.session_state.analysis_cache = {}


st.markdown(
    """
    <div class="hero-box">
      <h2 style="margin:0;">📊 Agente de Análisis de Datos con IA</h2>
      <p class="muted" style="margin:8px 0 0 0;">Carga CSV/Excel, conversa en lenguaje natural y obtén respuestas con tabla, gráfico y trazabilidad del análisis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.header("⚙️ Configuración")
    mode = st.radio(
        "Modo de análisis",
        options=["IA gratis (Ollama local)", "Gratis (local)", "OpenAI API"],
        help="IA gratis usa Ollama local sin costo por API.",
    )

    auto_plot = st.toggle("Mostrar gráfico automáticamente", value=True)
    max_result_rows = st.slider("Filas máximas por respuesta", min_value=20, max_value=1000, value=300, step=20)
    show_debug = st.toggle("Mostrar detalles técnicos", value=False)

    if mode == "IA gratis (Ollama local)":
        ollama_model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        st.info(f"Modelo local: {ollama_model}")
    elif mode == "OpenAI API":
        st.info(f"Modelo API: {os.getenv('OPENAI_MODEL', 'gpt-4.1-mini')}")
        if os.getenv("OPENAI_API_KEY"):
            st.success("OPENAI_API_KEY detectada")
        else:
            st.warning("No se detectó OPENAI_API_KEY en .env")
    else:
        st.success("Motor local por reglas activo")

    st.caption(f"Cache activa: {len(st.session_state.analysis_cache)} respuestas")
    c_clean_1, c_clean_2 = st.columns(2)
    if c_clean_1.button("Limpiar chat"):
        st.session_state.chat_history = []
        st.session_state.pending_question = None
        st.rerun()
    if c_clean_2.button("Limpiar cache"):
        st.session_state.analysis_cache = {}
        st.rerun()


uploaded_file = st.file_uploader("Sube un archivo CSV o Excel", type=["csv", "xlsx", "xls"])

if uploaded_file is None:
    st.info("Carga un archivo para comenzar.")
else:
    try:
        df = read_uploaded_file(uploaded_file)

        duplicates = int(df.duplicated().sum())
        total_nulls = int(df.isna().sum().sum())
        num_cols = len(df.select_dtypes(include="number").columns)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Archivo", uploaded_file.name)
        m2.metric("Filas", f"{len(df):,}")
        m3.metric("Columnas", f"{len(df.columns)}")
        m4.metric("Nulos totales", f"{total_nulls:,}")

        tab_chat, tab_data, tab_quality = st.tabs(["💬 Chat", "🔎 Exploración", "🛡️ Calidad y seguridad"])

        with tab_data:
            st.subheader("Exploración de dataset")
            st.caption(f"Columnas numéricas: {num_cols} | Filas duplicadas: {duplicates}")

            preview_rows = st.slider(
                "Filas a mostrar en vista previa",
                min_value=5,
                max_value=max(5, len(df)),
                value=min(25, len(df)),
                step=1,
            )
            st.dataframe(df.head(preview_rows), use_container_width=True)

            csv_data = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Descargar dataset cargado (CSV)",
                data=csv_data,
                file_name=f"{Path(uploaded_file.name).stem}_export.csv",
                mime="text/csv",
            )

            with st.expander("Ver dataset completo"):
                st.dataframe(df, use_container_width=True)

        with tab_quality:
            st.subheader("Calidad y perfil de datos")
            quality_df = _data_quality(df)
            st.dataframe(quality_df, use_container_width=True)

            if not quality_df.empty and quality_df["nulos"].sum() > 0:
                st.bar_chart(quality_df.set_index("columna")["nulos"])

            st.markdown("**Medidas de seguridad activas**")
            st.write(
                "- Validación de código generado por IA con AST (bloquea imports y operaciones peligrosas).\n"
                "- Entorno de ejecución restringido con builtins permitidos.\n"
                "- Límite de tamaño de archivo (50MB).\n"
                "- Cache local de respuestas para reducir llamadas repetidas a modelos."
            )

        with tab_chat:
            st.subheader("Conversa con tus datos")

            s1, s2 = st.columns(2)
            if s1.button("¿Cuál fue el producto más vendido en marzo?"):
                st.session_state.pending_question = "¿Cuál fue el producto más vendido en marzo?"
            if s2.button("¿Cuántas veces compró Diego Ramos?"):
                st.session_state.pending_question = "¿Cuántas veces compró Diego Ramos?"
            s3, s4 = st.columns(2)
            if s3.button("Según la tendencia, ¿qué se venderá más en 3 meses?"):
                st.session_state.pending_question = "Según la tendencia, ¿qué se venderá más en 3 meses?"
            if s4.button("Muéstrame correlaciones entre variables"):
                st.session_state.pending_question = "Muéstrame correlaciones entre variables"

            for idx, item in enumerate(st.session_state.chat_history):
                with st.chat_message(item["role"]):
                    st.write(item["content"])
                    if item["role"] == "assistant" and "table_data" in item:
                        table_df = pd.DataFrame(item["table_data"], columns=item.get("table_columns"))
                        st.dataframe(table_df, use_container_width=True)

                        if auto_plot:
                            fig = build_chart(table_df, item.get("chart_spec", {}))
                            if fig is None:
                                fig = build_chart(table_df, infer_chart_spec(table_df))
                            if fig is not None:
                                st.plotly_chart(fig, use_container_width=True)

                        csv_out = table_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "Descargar resultado CSV",
                            data=csv_out,
                            file_name=f"resultado_{idx + 1}.csv",
                            mime="text/csv",
                            key=f"download_result_{idx}",
                        )

                        meta = item.get("meta", {})
                        if meta:
                            st.caption(
                                f"Modo: {meta.get('mode', 'N/A')} | Tiempo: {meta.get('elapsed_ms', 0)} ms | Cache: {'sí' if meta.get('cached') else 'no'}"
                            )

                        if show_debug and item.get("generated_code"):
                            with st.expander("Código generado"):
                                st.code(item["generated_code"], language="python")

            typed_question = st.chat_input("Escribe tu pregunta sobre los datos...")
            question_to_run = st.session_state.pending_question or typed_question

            if question_to_run:
                st.session_state.chat_history.append({"role": "user", "content": question_to_run})
                with st.chat_message("user"):
                    st.write(question_to_run)

                with st.chat_message("assistant"):
                    with st.spinner("Analizando datos..."):
                        response = run_analysis(question_to_run, df, mode)

                    analysis = response["analysis"]
                    result_df = response["result_df"].head(max_result_rows)
                    chart_spec = response["chart_spec"]

                    st.write(analysis)
                    st.dataframe(result_df, use_container_width=True)

                    if auto_plot:
                        fig = build_chart(result_df, chart_spec)
                        if fig is None:
                            fig = build_chart(result_df, infer_chart_spec(result_df))
                        if fig is not None:
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info("No se pudo generar un gráfico para este resultado.")

                    if show_debug and response.get("generated_code"):
                        with st.expander("Código generado"):
                            st.code(response["generated_code"], language="python")

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": analysis,
                        "table_data": result_df.to_dict(orient="records"),
                        "table_columns": list(result_df.columns),
                        "chart_spec": chart_spec,
                        "generated_code": response.get("generated_code", ""),
                        "meta": {
                            "mode": response.get("mode"),
                            "elapsed_ms": response.get("elapsed_ms"),
                            "cached": response.get("cached"),
                        },
                    }
                )
                st.session_state.pending_question = None
                st.rerun()

    except Exception as exc:
        st.error(f"Error al procesar el archivo o la consulta: {exc}")
