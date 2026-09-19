"""Construcción de gráficos Plotly con un tema propio.

Decisiones de diseño (y por qué):

* **Paleta categórica de orden fijo**, validada para daltonismo. Los colores se
  asignan por posición, nunca se ciclan ni se generan.
* **Una serie -> un color.** Nada de degradados por magnitud en categorías
  nominales: la longitud de la barra ya codifica el valor.
* **Barras horizontales** cuando las etiquetas son largas o hay muchas
  categorías: evita el texto rotado a 45°, ilegible.
* **Cola agrupada en «Otros»** a partir de 8 categorías, en vez de inventar
  colores nuevos.
* **Un solo eje y.** Nunca eje dual.
* **Rejilla de un tono sobre el fondo**, marcas finas, sin bordes en las barras.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import pandas as pd
import plotly.graph_objects as go

from agent.models import ChartSpec

MAX_CATEGORIES: Final = 8
LONG_LABEL_CHARS: Final = 14


@dataclass(frozen=True)
class Palette:
    """Los tokens de color de un modo (claro u oscuro)."""

    surface: str
    text_primary: str
    text_secondary: str
    muted: str
    grid: str
    axis: str
    series: tuple[str, ...]
    area_fill: str


LIGHT = Palette(
    surface="#fcfcfb",
    text_primary="#0b0b0b",
    text_secondary="#52514e",
    muted="#898781",
    grid="#e1e0d9",
    axis="#c3c2b7",
    series=("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"),
    area_fill="rgba(42,120,214,0.12)",
)

DARK = Palette(
    surface="#1a1a19",
    text_primary="#ffffff",
    text_secondary="#c3c2b7",
    muted="#898781",
    grid="#2c2c2a",
    axis="#383835",
    series=("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"),
    area_fill="rgba(57,135,229,0.18)",
)

_FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def palette_for(dark_mode: bool) -> Palette:
    return DARK if dark_mode else LIGHT


def _layout(palette: Palette, title: str, *, show_legend: bool) -> dict[str, Any]:
    return {
        "title": {
            "text": title,
            "font": {"size": 15, "color": palette.text_primary, "family": _FONT},
            "x": 0,
            "xanchor": "left",
            "pad": {"b": 12},
        },
        "paper_bgcolor": palette.surface,
        "plot_bgcolor": palette.surface,
        "font": {"family": _FONT, "size": 12, "color": palette.text_secondary},
        "margin": {"l": 8, "r": 16, "t": 52, "b": 8},
        "showlegend": show_legend,
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "font": {"size": 11, "color": palette.text_secondary},
        },
        "hoverlabel": {
            "bgcolor": palette.surface,
            "bordercolor": palette.axis,
            "font": {"family": _FONT, "size": 12, "color": palette.text_primary},
        },
        "hovermode": "closest",
        "separators": ",.",
    }


def _axis(palette: Palette, *, grid: bool, title: str = "") -> dict[str, Any]:
    return {
        "title": {"text": title, "font": {"size": 11, "color": palette.muted}},
        "showgrid": grid,
        "gridcolor": palette.grid,
        "gridwidth": 1,
        "zeroline": False,
        "linecolor": palette.axis,
        "linewidth": 1,
        "tickfont": {"size": 11, "color": palette.muted},
        "automargin": True,
    }


def _fold_tail(df: pd.DataFrame, label: str, value: str, limit: int = MAX_CATEGORIES) -> pd.DataFrame:
    """Deja las ``limit`` categorías mayores y agrupa el resto en «Otros»."""
    if len(df) <= limit:
        return df
    head = df.head(limit - 1).copy()
    tail_total = df[value].iloc[limit - 1 :].sum()
    others = pd.DataFrame({label: [f"Otros ({len(df) - limit + 1})"], value: [tail_total]})
    return pd.concat([head, others], ignore_index=True)


def _prefer_horizontal(labels: pd.Series) -> bool:
    """Barras horizontales si las etiquetas son largas o son muchas."""
    if len(labels) > 6:
        return True
    return bool(labels.astype(str).str.len().max() > LONG_LABEL_CHARS)


def _is_usable(df: pd.DataFrame, *columns: str) -> bool:
    return all(column and column in df.columns for column in columns)


def _bar(df: pd.DataFrame, spec: ChartSpec, palette: Palette, *, horizontal: bool) -> go.Figure:
    data = _fold_tail(df[[spec.x, spec.y]].dropna(), spec.x, spec.y)
    labels = data[spec.x].astype(str)
    values = data[spec.y]

    if horizontal:
        # Plotly dibuja el primer elemento abajo: se invierte para leer de arriba a abajo.
        trace = go.Bar(
            x=values[::-1],
            y=labels[::-1],
            orientation="h",
            marker={"color": palette.series[0], "cornerradius": 4},
            hovertemplate=f"<b>%{{y}}</b><br>{spec.y}: %{{x:,.2f}}<extra></extra>",
        )
        figure = go.Figure(trace)
        figure.update_layout(
            xaxis=_axis(palette, grid=True, title=spec.y),
            yaxis=_axis(palette, grid=False),
            bargap=0.35,
        )
    else:
        trace = go.Bar(
            x=labels,
            y=values,
            marker={"color": palette.series[0], "cornerradius": 4},
            hovertemplate=f"<b>%{{x}}</b><br>{spec.y}: %{{y:,.2f}}<extra></extra>",
        )
        figure = go.Figure(trace)
        figure.update_layout(
            xaxis=_axis(palette, grid=False),
            yaxis=_axis(palette, grid=True, title=spec.y),
            bargap=0.35,
        )

    figure.update_layout(**_layout(palette, spec.title or f"{spec.y} por {spec.x}", show_legend=False))
    return figure


def _line(df: pd.DataFrame, spec: ChartSpec, palette: Palette, *, area: bool) -> go.Figure:
    data = df[[spec.x, spec.y]].dropna().sort_values(spec.x)
    trace = go.Scatter(
        x=data[spec.x],
        y=data[spec.y],
        mode="lines+markers",
        line={"color": palette.series[0], "width": 2, "shape": "linear"},
        marker={"size": 8, "color": palette.series[0], "line": {"width": 2, "color": palette.surface}},
        fill="tozeroy" if area else None,
        fillcolor=palette.area_fill if area else None,
        hovertemplate=f"<b>%{{x}}</b><br>{spec.y}: %{{y:,.2f}}<extra></extra>",
    )
    figure = go.Figure(trace)
    layout = _layout(palette, spec.title or f"Evolución de {spec.y}", show_legend=False)
    # Crosshair compartido: en una serie temporal se lee mejor que el hover puntual.
    layout["hovermode"] = "x unified"
    figure.update_layout(
        xaxis=_axis(palette, grid=False),
        yaxis=_axis(palette, grid=True, title=spec.y),
        **layout,
    )
    return figure


def _scatter(df: pd.DataFrame, spec: ChartSpec, palette: Palette) -> go.Figure:
    data = df[[spec.x, spec.y]].dropna()
    trace = go.Scatter(
        x=data[spec.x],
        y=data[spec.y],
        mode="markers",
        marker={
            "size": 9,
            "color": palette.series[0],
            "opacity": 0.75,
            "line": {"width": 2, "color": palette.surface},
        },
        hovertemplate=f"{spec.x}: %{{x:,.2f}}<br>{spec.y}: %{{y:,.2f}}<extra></extra>",
    )
    figure = go.Figure(trace)
    figure.update_layout(
        xaxis=_axis(palette, grid=True, title=spec.x),
        yaxis=_axis(palette, grid=True, title=spec.y),
        **_layout(palette, spec.title or f"{spec.y} frente a {spec.x}", show_legend=False),
    )
    return figure


def _histogram(df: pd.DataFrame, spec: ChartSpec, palette: Palette) -> go.Figure:
    trace = go.Histogram(
        x=df[spec.x].dropna(),
        marker={"color": palette.series[0], "line": {"width": 2, "color": palette.surface}},
        hovertemplate=f"{spec.x}: %{{x}}<br>registros: %{{y:,}}<extra></extra>",
    )
    figure = go.Figure(trace)
    figure.update_layout(
        xaxis=_axis(palette, grid=False, title=spec.x),
        yaxis=_axis(palette, grid=True, title="registros"),
        bargap=0.05,
        **_layout(palette, spec.title or f"Distribución de {spec.x}", show_legend=False),
    )
    return figure


def _box(df: pd.DataFrame, spec: ChartSpec, palette: Palette) -> go.Figure:
    trace = go.Box(
        x=df[spec.x].dropna(),
        name=spec.x,
        marker={"color": palette.series[0], "size": 8},
        line={"width": 2},
        boxpoints="outliers",
        hovertemplate=f"{spec.x}: %{{x:,.2f}}<extra></extra>",
    )
    figure = go.Figure(trace)
    figure.update_layout(
        xaxis=_axis(palette, grid=True, title=spec.x),
        yaxis=_axis(palette, grid=False),
        **_layout(palette, spec.title or f"Distribución de {spec.x}", show_legend=False),
    )
    return figure


def _pie(df: pd.DataFrame, spec: ChartSpec, palette: Palette) -> go.Figure:
    data = _fold_tail(df[[spec.x, spec.y]].dropna(), spec.x, spec.y, limit=6)
    trace = go.Pie(
        labels=data[spec.x].astype(str),
        values=data[spec.y],
        hole=0.55,
        marker={"colors": list(palette.series[: len(data)]), "line": {"color": palette.surface, "width": 2}},
        textinfo="label+percent",
        textfont={"size": 11, "color": palette.text_secondary},
        hovertemplate=f"<b>%{{label}}</b><br>{spec.y}: %{{value:,.2f}} (%{{percent}})<extra></extra>",
        sort=True,
    )
    figure = go.Figure(trace)
    figure.update_layout(**_layout(palette, spec.title or f"{spec.y} por {spec.x}", show_legend=False))
    return figure


def infer_chart_spec(df: pd.DataFrame) -> ChartSpec:
    """Elige un gráfico razonable cuando el motor no propuso ninguno."""
    if df.empty or df.shape == (1, 1):
        return ChartSpec()  # Un único valor es un KPI, no un gráfico de una barra.

    numeric = df.select_dtypes(include="number").columns.tolist()
    if not numeric:
        return ChartSpec()

    datetimes = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    categorical = [c for c in df.columns if c not in numeric and c not in datetimes]

    if datetimes and numeric:
        return ChartSpec(type="line", x=datetimes[0], y=numeric[0], title=f"Evolución de {numeric[0]}")

    if categorical and numeric:
        label, value = categorical[0], numeric[0]
        if len(df) < 2:
            return ChartSpec()
        chart_type = "hbar" if _prefer_horizontal(df[label]) else "bar"
        return ChartSpec(type=chart_type, x=label, y=value, title=f"{value} por {label}")

    if len(numeric) >= 2:
        return ChartSpec(
            type="scatter", x=numeric[0], y=numeric[1], title=f"{numeric[1]} frente a {numeric[0]}"
        )

    return ChartSpec(type="hist", x=numeric[0], y="", title=f"Distribución de {numeric[0]}")


def build_chart(df: pd.DataFrame, spec: ChartSpec, *, dark_mode: bool = False) -> go.Figure | None:
    """Construye la figura, o ``None`` si la especificación no encaja con los datos."""
    if spec.type == "none" or df.empty:
        return None

    palette = palette_for(dark_mode)

    try:
        if spec.type in {"bar", "hbar", "line", "area", "scatter", "pie"}:
            if not _is_usable(df, spec.x, spec.y):
                return None
            if not pd.api.types.is_numeric_dtype(df[spec.y]):
                return None
            if spec.type in {"bar", "hbar"}:
                horizontal = spec.type == "hbar" or _prefer_horizontal(df[spec.x])
                return _bar(df, spec, palette, horizontal=horizontal)
            if spec.type in {"line", "area"}:
                return _line(df, spec, palette, area=spec.type == "area")
            if spec.type == "scatter":
                return _scatter(df, spec, palette)
            return _pie(df, spec, palette)

        if spec.type in {"hist", "box"}:
            if not _is_usable(df, spec.x) or not pd.api.types.is_numeric_dtype(df[spec.x]):
                return None
            return _histogram(df, spec, palette) if spec.type == "hist" else _box(df, spec, palette)
    except (ValueError, TypeError, KeyError):
        return None

    return None
