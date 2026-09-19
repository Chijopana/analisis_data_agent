"""Componentes reutilizables de la interfaz.

Nota sobre HTML: solo se inyecta marcado con contenido **escapado**. El texto que
viene de un LLM o de un dataset nunca se pasa a ``unsafe_allow_html``.
"""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from agent.charts import build_chart
from agent.export import safe_filename, to_csv_bytes, to_excel_bytes
from agent.models import AnalysisResult, ChartSpec
from agent.schema import profile_schema

#: ``use_container_width`` está obsoleto desde Streamlit 1.49.
STRETCH = "stretch"


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="ag-hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, body: str) -> None:
    st.markdown(
        f'<div class="ag-empty"><strong>{html.escape(title)}</strong>{html.escape(body)}</div>',
        unsafe_allow_html=True,
    )


def kpi(label: str, value: str) -> None:
    """Un número suelto se muestra como cifra destacada, no como gráfico de una barra."""
    st.markdown(
        f'<div class="ag-kpi"><div class="ag-kpi-label">{html.escape(label)}</div>'
        f'<div class="ag-kpi-value">{html.escape(value)}</div></div>',
        unsafe_allow_html=True,
    )


def pills(items: list[tuple[str, bool]]) -> None:
    """Metadatos compactos: ``(texto, destacado)``."""
    if not items:
        return
    rendered = "".join(
        f'<span class="ag-pill{" ag-pill--accent" if accent else ""}">{html.escape(text)}</span>'
        for text, accent in items
    )
    st.markdown(f'<div class="ag-pills">{rendered}</div>', unsafe_allow_html=True)


def _format_number(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value).is_integer() and abs(value) < 1e15:
            return f"{int(value):,}".replace(",", ".")
        return f"{value:,.2f}".replace(",", "@").replace(".", ",").replace("@", ".")
    return str(value)


def render_table(df: pd.DataFrame, *, key: str, max_rows: int) -> None:
    """Tabla con formato numérico y descarga en CSV y Excel."""
    if df.empty:
        st.info("El análisis no devolvió filas.")
        return

    visible = df.head(max_rows)
    st.dataframe(visible, width=STRETCH, hide_index=True)

    if len(df) > max_rows:
        st.caption(f"Mostrando {max_rows:,} de {len(df):,} filas. La descarga incluye todas.")

    left, right = st.columns(2)
    left.download_button(
        "Descargar CSV",
        data=to_csv_bytes(df),
        file_name=safe_filename(key, ".csv"),
        mime="text/csv",
        key=f"csv_{key}",
        width=STRETCH,
    )
    right.download_button(
        "Descargar Excel",
        data=to_excel_bytes(df),
        file_name=safe_filename(key, ".xlsx"),
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"xlsx_{key}",
        width=STRETCH,
    )


def render_chart(df: pd.DataFrame, spec: ChartSpec, *, key: str, dark_mode: bool) -> bool:
    """Dibuja el gráfico. Devuelve ``False`` si no procedía ninguno."""
    figure = build_chart(df, spec, dark_mode=dark_mode)
    if figure is None:
        return False
    st.plotly_chart(
        figure,
        width=STRETCH,
        key=f"chart_{key}",
        config={"displayModeBar": False, "responsive": True},
    )
    return True


def render_result(
    result: AnalysisResult,
    *,
    key: str,
    max_rows: int,
    show_chart: bool,
    show_code: bool,
    dark_mode: bool,
) -> None:
    """Render completo de una respuesta: texto, KPI o gráfico, tabla y metadatos."""
    st.markdown(result.analysis)

    for warning in result.warnings:
        st.warning(warning, icon=":material/warning:")

    if result.is_single_value:
        column = str(result.table.columns[0])
        kpi(column.replace("_", " "), _format_number(result.table.iloc[0, 0]))
    elif show_chart:
        render_chart(result.table, result.chart, key=key, dark_mode=dark_mode)

    with st.expander(f"Ver datos ({len(result.table):,} filas)", expanded=not result.is_single_value):
        render_table(result.table, key=key, max_rows=max_rows)

    meta: list[tuple[str, bool]] = [(result.engine, True)]
    if result.cached:
        meta.append(("desde caché", False))
    else:
        meta.append((f"{result.elapsed_ms:,} ms", False))
    pills(meta)

    if show_code and result.code:
        with st.expander("Código generado y ejecutado"):
            st.code(result.code, language="python")
            st.caption("Validado contra la política de seguridad y ejecutado en un subproceso aislado.")


def schema_overview(df: pd.DataFrame) -> None:
    """Muestra cómo el sistema ha interpretado cada columna."""
    schema = profile_schema(df)
    roles = {
        "Fecha": schema.date_columns,
        "Métrica": schema.metric_columns,
        "Dimensión": schema.dimension_columns,
        "Identificador": schema.id_columns,
    }
    rows = [
        {"columna": column, "rol detectado": role, "tipo": str(df[column].dtype)}
        for role, columns in roles.items()
        for column in columns
    ]
    if not rows:
        return
    st.dataframe(pd.DataFrame(rows), width=STRETCH, hide_index=True)
    st.caption("El motor local usa estos roles para decidir qué agregar y por qué columna agrupar.")
