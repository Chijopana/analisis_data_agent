"""Motor de análisis por reglas, sin LLM.

Reescrito para funcionar con **cualquier** dataset: los nombres de columna se
descubren con :mod:`agent.schema` en vez de asumir ``producto``/``unidades``.

Correcciones frente a la versión anterior:
* ``describe(datetime_is_numeric=True)`` -> el argumento se eliminó en pandas 2.0
  y la rama siempre fallaba.
* ``is_categorical_dtype`` -> obsoleto desde pandas 2.2.
* ``.dt`` sobre una columna de fecha aún en texto -> ``AttributeError``.
* ``select_dtypes(...).columns[0]`` sin columnas numéricas -> ``IndexError``.
* Rama ``"más vendido"`` inalcanzable: se comparaba con acentos contra un texto
  ya normalizado sin ellos.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

from agent.loader import normalize_text
from agent.models import AnalysisResult, ChartSpec
from agent.schema import SchemaProfile, ensure_datetime, profile_schema

MONTHS: Final[dict[str, int]] = {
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

MONTH_NAMES: Final[dict[int, str]] = {number: name for name, number in MONTHS.items() if name != "setiembre"}

TOP_N: Final = 10


@dataclass
class _Context:
    """Todo lo que una regla necesita, calculado una sola vez."""

    question: str
    normalized: str
    df: pd.DataFrame
    schema: SchemaProfile

    @property
    def metric(self) -> str | None:
        return self.schema.metric_for(self.question)

    @property
    def dimension(self) -> str | None:
        return self.schema.dimension_for(self.question)

    @property
    def date_column(self) -> str | None:
        return self.schema.primary_date

    def has_any(self, *tokens: str) -> bool:
        return any(token in self.normalized for token in tokens)


Rule = Callable[[_Context], AnalysisResult | None]


def _result(
    analysis: str,
    table: pd.DataFrame,
    chart: ChartSpec | None = None,
    warnings: list[str] | None = None,
) -> AnalysisResult:
    return AnalysisResult(
        analysis=analysis,
        table=table.reset_index(drop=True),
        chart=chart or ChartSpec(),
        engine="Local (reglas)",
        warnings=warnings or [],
    )


def _extract_month(normalized_question: str) -> int | None:
    for name, number in MONTHS.items():
        if name in normalized_question:
            return number
    return None


def _extract_top_n(normalized_question: str, default: int = TOP_N) -> int:
    import re

    match = re.search(r"\btop\s*(\d{1,3})\b", normalized_question)
    if match:
        return max(1, min(100, int(match.group(1))))
    return default


def _filter_by_month(ctx: _Context) -> tuple[pd.DataFrame, str, list[str]]:
    """Aplica el filtro de mes si la pregunta lo menciona y hay columna de fecha."""
    month = _extract_month(ctx.normalized)
    if month is None or ctx.date_column is None:
        return ctx.df, "", []

    dates = ensure_datetime(ctx.df, ctx.date_column)
    filtered = ctx.df[dates.dt.month == month]
    label = f" en {MONTH_NAMES[month]}"
    if filtered.empty:
        return ctx.df, "", [f"No hay registros de {MONTH_NAMES[month]}; se usó el dataset completo."]
    return filtered, label, []


# --------------------------------------------------------------------------- #
# Reglas. Se evalúan en orden; la primera que devuelve algo gana.
# --------------------------------------------------------------------------- #


def _rule_nulls(ctx: _Context) -> AnalysisResult | None:
    if not ctx.has_any("nulo", "faltante", "missing", "vacio", "null"):
        return None

    frame = ctx.df
    table = pd.DataFrame(
        {
            "columna": [str(c) for c in frame.columns],
            "nulos": [int(frame[c].isna().sum()) for c in frame.columns],
            "pct_nulos": [round(float(frame[c].isna().mean() * 100), 2) for c in frame.columns],
        }
    ).sort_values("nulos", ascending=False)

    total = int(table["nulos"].sum())
    worst = table.iloc[0]
    analysis = f"Hay {total:,} valores nulos en total." if total else "No hay valores nulos en el dataset."
    if total:
        analysis += (
            f" La columna más afectada es `{worst['columna']}` "
            f"con {int(worst['nulos']):,} ({worst['pct_nulos']}%)."
        )

    return _result(
        analysis,
        table,
        ChartSpec(type="hbar", x="columna", y="nulos", title="Valores nulos por columna"),
    )


def _rule_describe(ctx: _Context) -> AnalysisResult | None:
    if not ctx.has_any("resumen", "estadistic", "describe", "perfil", "distribucion general"):
        return None

    # pandas >= 2.0: `datetime_is_numeric` ya no existe; el comportamiento es el
    # que antes había que pedir con ese argumento.
    table = ctx.df.describe(include="all").transpose().reset_index()
    table = table.rename(columns={"index": "columna"})
    return _result(
        f"Resumen estadístico de las {len(ctx.df.columns)} columnas y {len(ctx.df):,} filas.",
        table,
    )


def _rule_correlation(ctx: _Context) -> AnalysisResult | None:
    if not ctx.has_any("correlacion", "correlation", "relacion entre", "correlacionad"):
        return None

    numeric = ctx.df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return _result(
            "Hacen falta al menos dos columnas numéricas para calcular correlaciones; "
            f"este dataset tiene {numeric.shape[1]}.",
            ctx.df.head(TOP_N),
        )

    matrix = numeric.corr(numeric_only=True)
    pairs = [
        {
            "variable_1": first,
            "variable_2": second,
            "correlacion": round(float(matrix.loc[first, second]), 4),
        }
        for index, first in enumerate(matrix.columns)
        for second in matrix.columns[index + 1 :]
        if pd.notna(matrix.loc[first, second])
    ]
    if not pairs:
        return _result(
            "No se pudo calcular ninguna correlación (columnas constantes o vacías).", numeric.head()
        )

    table = pd.DataFrame(pairs).assign(par=lambda d: d["variable_1"] + " vs " + d["variable_2"])
    table = table.sort_values("correlacion", key=lambda s: s.abs(), ascending=False)
    top = table.iloc[0]
    strength = (
        "fuerte"
        if abs(top["correlacion"]) >= 0.7
        else "moderada"
        if abs(top["correlacion"]) >= 0.4
        else "débil"
    )
    direction = "positiva" if top["correlacion"] > 0 else "negativa"

    return _result(
        f"La relación más marcada es {top['variable_1']} vs {top['variable_2']} "
        f"(r = {top['correlacion']:.2f}): correlación {strength} {direction}. "
        "Correlación no implica causalidad.",
        table[["variable_1", "variable_2", "correlacion", "par"]],
        ChartSpec(type="hbar", x="par", y="correlacion", title="Correlación entre variables"),
    )


def _rule_outliers(ctx: _Context) -> AnalysisResult | None:
    if not ctx.has_any("outlier", "atipic", "anomal", "raro", "extremo"):
        return None

    metric = ctx.metric
    if metric is None:
        return _result("No hay columnas numéricas para buscar valores atípicos.", ctx.df.head(TOP_N))

    series = ctx.df[metric].dropna()
    if series.empty:
        return _result(f"La columna `{metric}` no tiene valores.", ctx.df.head(TOP_N))

    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (ctx.df[metric] < low) | (ctx.df[metric] > high)
    outliers = ctx.df[mask].copy()

    if outliers.empty:
        return _result(
            f"No hay valores atípicos en `{metric}` según el criterio de rango intercuartílico "
            f"(rango normal: {low:,.2f} a {high:,.2f}).",
            ctx.df[[metric]].describe().transpose().reset_index(names="columna"),
        )

    negatives = int((ctx.df[metric] < 0).sum())
    warnings = [f"`{metric}` tiene {negatives} valor(es) negativo(s)."] if negatives else []

    return _result(
        f"{len(outliers):,} {'fila es atípica' if len(outliers) == 1 else 'filas son atípicas'} "
        f"en `{metric}` (fuera de {low:,.2f} – {high:,.2f}), "
        f"un {len(outliers) / len(ctx.df) * 100:.1f}% del total.",
        outliers.head(TOP_N * 5),
        ChartSpec(type="box", x=metric, y="", title=f"Distribución de {metric}"),
        warnings,
    )


#: Pares (cantidad, precio) que permiten derivar un importe inexistente en el dataset.
_QUANTITY_HINTS: Final[tuple[str, ...]] = ("unidades", "cantidad", "quantity", "qty", "uds")
_PRICE_HINTS: Final[tuple[str, ...]] = ("precio", "price", "tarifa", "coste", "cost", "unitario")


def _revenue_columns(ctx: _Context) -> tuple[str, str] | None:
    """Localiza columnas de cantidad y de precio para calcular un importe."""
    quantity = price = None
    for column in ctx.schema.metric_columns:
        name = normalize_text(column)
        if quantity is None and any(hint in name for hint in _QUANTITY_HINTS):
            quantity = column
        elif price is None and any(hint in name for hint in _PRICE_HINTS):
            price = column
    return (quantity, price) if quantity and price else None


def _rule_revenue(ctx: _Context) -> AnalysisResult | None:
    """Ingresos = cantidad x precio, cuando el dataset no trae la columna ya calculada."""
    if not ctx.has_any(
        "ingres", "factur", "revenue", "importe", "recaud", "vendido en euros", "ventas totales"
    ):
        return None
    # Si existe una columna de importe real, que la traten las reglas genéricas.
    if any(
        "ingres" in normalize_text(c) or "importe" in normalize_text(c) for c in ctx.schema.metric_columns
    ):
        return None

    pair = _revenue_columns(ctx)
    if pair is None:
        return None
    quantity, price = pair

    frame, month_label, warnings = _filter_by_month(ctx)
    computed = frame.assign(ingresos=frame[quantity] * frame[price])
    warnings = [*warnings, f"`ingresos` es un cálculo derivado: {quantity} x {price}."]

    dimension = ctx.dimension
    if dimension and ctx.has_any("por ", "segun", "desglos", "cada"):
        table = (
            computed.groupby(dimension, as_index=False, observed=True)["ingresos"]
            .sum()
            .sort_values("ingresos", ascending=False)
            .head(TOP_N)
        )
        top = table.iloc[0]
        return _result(
            f"Ingresos por `{dimension}`{month_label}. Encabeza {top[dimension]} "
            f"con {float(top['ingresos']):,.2f} de un total de {float(computed['ingresos'].sum()):,.2f}.",
            table,
            ChartSpec(type="hbar", x=dimension, y="ingresos", title=f"Ingresos por {dimension}"),
            warnings,
        )

    total = float(computed["ingresos"].sum())
    return _result(
        f"Los ingresos totales{month_label} son {total:,.2f} sobre {len(computed):,} registros.",
        pd.DataFrame([{"ingresos_totales": round(total, 2)}]),
        warnings=warnings,
    )


def _rule_entity_count(ctx: _Context) -> AnalysisResult | None:
    if not ctx.has_any(
        "cuantas veces", "cuantos registros", "cuantas compras", "frecuencia", "cuantas filas"
    ):
        return None

    match = _find_entity(ctx)
    if match is None:
        return _result(
            f"El dataset tiene {len(ctx.df):,} registros. "
            "Si buscabas una entidad concreta, menciónala tal como aparece en los datos.",
            pd.DataFrame([{"registros_totales": len(ctx.df)}]),
        )

    column, value = match
    mask = ctx.df[column].astype(str).map(normalize_text) == normalize_text(value)
    subset = ctx.df[mask]

    row: dict[str, object] = {"columna": column, "valor": value, "registros": len(subset)}
    metric = ctx.schema.primary_metric
    if metric and pd.api.types.is_numeric_dtype(subset[metric]):
        row[f"{metric}_total"] = round(float(subset[metric].sum()), 2)

    return _result(
        f"`{value}` aparece en {len(subset):,} registros "
        f"({len(subset) / max(len(ctx.df), 1) * 100:.1f}% del dataset).",
        pd.DataFrame([row]),
    )


def _find_entity(ctx: _Context) -> tuple[str, str] | None:
    """Busca en las dimensiones un valor mencionado en la pregunta (el más largo gana)."""
    best: tuple[str, str] | None = None
    best_length = 0
    for column in ctx.schema.dimension_columns:
        uniques = ctx.df[column].dropna().astype(str).unique()
        if len(uniques) > 5_000:  # evita recorrer columnas de alta cardinalidad
            continue
        for value in uniques:
            normalized = normalize_text(value)
            if len(normalized) > 2 and normalized in ctx.normalized and len(normalized) > best_length:
                best, best_length = (column, str(value)), len(normalized)
    return best


def _rule_forecast(ctx: _Context) -> AnalysisResult | None:
    if not ctx.has_any("pronostic", "prediccion", "predic", "proyec", "se vendera", "futuro", "proxim"):
        return None
    if ctx.date_column is None or ctx.metric is None:
        return None

    import re

    horizon_match = re.search(r"(\d{1,2})\s*mes", ctx.normalized)
    horizon = int(horizon_match.group(1)) if horizon_match else 3
    horizon = max(1, min(24, horizon))

    metric, dimension = ctx.metric, ctx.dimension
    dates = ensure_datetime(ctx.df, ctx.date_column)
    frame = ctx.df.assign(_periodo=dates.dt.to_period("M")).dropna(subset=["_periodo"])
    if frame.empty:
        return _result("La columna de fecha no tiene valores interpretables.", ctx.df.head(TOP_N))

    group_keys = [dimension, "_periodo"] if dimension else ["_periodo"]
    monthly = frame.groupby(group_keys, as_index=False, observed=True)[metric].sum()

    months_available = frame["_periodo"].nunique()
    warnings: list[str] = []
    if months_available < 3:
        warnings.append(
            f"Solo hay {months_available} mes(es) de historia: la proyección es meramente indicativa."
        )

    rows: list[dict[str, object]] = []
    groups = monthly.groupby(dimension, observed=True) if dimension else [("total", monthly)]
    for group_value, group in groups:
        series = group.sort_values("_periodo")[metric].astype(float).to_numpy()
        if len(series) >= 2:
            x = np.arange(len(series), dtype=float)
            slope, intercept = np.polyfit(x, series, 1)
            future = np.arange(len(series), len(series) + horizon, dtype=float)
            prediction = np.clip(slope * future + intercept, 0, None)
        else:
            slope = 0.0
            prediction = np.repeat(series[-1] if len(series) else 0.0, horizon)

        last = float(series[-1]) if len(series) else 0.0
        average = float(prediction.mean())
        rows.append(
            {
                (dimension or "serie"): group_value,
                f"pronostico_{horizon}_meses": round(float(prediction.sum()), 2),
                "promedio_mensual_esperado": round(average, 2),
                "ultimo_mes_observado": round(last, 2),
                "variacion_pct": round((average - last) / last * 100, 2) if last else None,
                "tendencia": "al alza" if slope > 0 else "a la baja" if slope < 0 else "estable",
            }
        )

    table = pd.DataFrame(rows).sort_values(f"pronostico_{horizon}_meses", ascending=False).head(TOP_N)
    if table.empty:
        return _result("No hubo datos suficientes para proyectar.", ctx.df.head(TOP_N), warnings=warnings)

    top = table.iloc[0]
    label = dimension or "serie"
    return _result(
        f"Proyección lineal a {horizon} meses sobre `{metric}`. "
        f"Lidera {top[label]} con {top[f'pronostico_{horizon}_meses']:,.0f} acumulado "
        f"(tendencia {top['tendencia']}). Es una extrapolación de la tendencia histórica, "
        "no tiene en cuenta estacionalidad ni factores externos.",
        table,
        ChartSpec(
            type="hbar",
            x=label,
            y=f"pronostico_{horizon}_meses",
            title=f"Proyección a {horizon} meses",
        ),
        warnings,
    )


def _rule_trend(ctx: _Context) -> AnalysisResult | None:
    if not ctx.has_any(
        "tendencia", "evolucion", "mensual", "mes a mes", "por mes", "en el tiempo", "historico"
    ):
        return None
    if ctx.date_column is None or ctx.metric is None:
        return None

    metric = ctx.metric
    dates = ensure_datetime(ctx.df, ctx.date_column)
    frame = ctx.df.assign(periodo=dates.dt.to_period("M").astype(str)).dropna(subset=["periodo"])
    table = frame.groupby("periodo", as_index=False, observed=True)[metric].sum().sort_values("periodo")

    if len(table) < 2:
        return _result(
            f"Solo hay un periodo con datos, no se puede describir una tendencia de `{metric}`.",
            table,
        )

    first, last = float(table[metric].iloc[0]), float(table[metric].iloc[-1])
    change = (last - first) / first * 100 if first else 0.0
    direction = "crece" if change > 0 else "cae" if change < 0 else "se mantiene"

    return _result(
        f"`{metric}` {direction} un {abs(change):.1f}% entre {table['periodo'].iloc[0]} "
        f"y {table['periodo'].iloc[-1]} ({first:,.0f} → {last:,.0f}).",
        table,
        ChartSpec(type="line", x="periodo", y=metric, title=f"Evolución mensual de {metric}"),
    )


def _rule_ranking(ctx: _Context) -> AnalysisResult | None:
    if not ctx.has_any(
        "mas vendido",
        "mas vendidos",
        "top",
        "ranking",
        "mejor",
        "peor",
        "menos vendido",
        "principales",
        "por ",
    ):
        return None

    metric, dimension = ctx.metric, ctx.dimension
    if metric is None or dimension is None:
        return None

    ascending = ctx.has_any("menos vendido", "peor", "menor", "mas bajo")
    limit = _extract_top_n(ctx.normalized)
    frame, month_label, warnings = _filter_by_month(ctx)

    table = (
        frame.groupby(dimension, as_index=False, observed=True, dropna=False)[metric]
        .sum()
        .sort_values(metric, ascending=ascending)
        .head(limit)
    )
    if table.empty:
        return _result("No hay datos para ese criterio.", frame.head(TOP_N), warnings=warnings)

    top = table.iloc[0]
    total = float(frame[metric].sum())
    share = float(top[metric]) / total * 100 if total else 0.0
    superlative = "menor" if ascending else "mayor"

    return _result(
        f"`{top[dimension]}` tiene el {superlative} valor de `{metric}`{month_label}: "
        f"{float(top[metric]):,.0f} ({share:.1f}% del total).",
        table,
        ChartSpec(
            type="hbar",
            x=dimension,
            y=metric,
            title=f"{metric} por {dimension}{month_label}",
        ),
        warnings,
    )


def _rule_total(ctx: _Context) -> AnalysisResult | None:
    if not ctx.has_any("total", "suma", "cuanto", "ingres", "factur", "revenue", "promedio", "media"):
        return None

    metric = ctx.metric
    if metric is None:
        return None

    frame, month_label, warnings = _filter_by_month(ctx)
    wants_average = ctx.has_any("promedio", "media", "average")

    if ctx.has_any("por ", "segun", "desglos") and ctx.dimension:
        dimension = ctx.dimension
        aggregation = "mean" if wants_average else "sum"
        table = (
            frame.groupby(dimension, as_index=False, observed=True)[metric]
            .agg(aggregation)
            .sort_values(metric, ascending=False)
            .head(TOP_N * 2)
        )
        verb = "Promedio" if wants_average else "Total"
        return _result(
            f"{verb} de `{metric}` por `{dimension}`{month_label}. "
            f"Encabeza {table.iloc[0][dimension]} con {float(table.iloc[0][metric]):,.2f}.",
            table,
            ChartSpec(type="hbar", x=dimension, y=metric, title=f"{verb} de {metric} por {dimension}"),
            warnings,
        )

    value = float(frame[metric].mean() if wants_average else frame[metric].sum())
    label = f"{metric}_promedio" if wants_average else f"{metric}_total"
    verb = "El promedio" if wants_average else "La suma"
    return _result(
        f"{verb} de `{metric}`{month_label} es {value:,.2f} sobre {len(frame):,} registros.",
        pd.DataFrame([{label: round(value, 2)}]),
        warnings=warnings,
    )


def _rule_distribution(ctx: _Context) -> AnalysisResult | None:
    if not ctx.has_any("distribucion", "histograma", "reparto", "cuantos por"):
        return None

    dimension = ctx.dimension
    if dimension is not None and ctx.has_any("cuantos por", "reparto"):
        table = (
            ctx.df[dimension]
            .value_counts(dropna=False)
            .reset_index()
            .set_axis([dimension, "registros"], axis=1)
            .head(TOP_N * 2)
        )
        return _result(
            f"Reparto de registros por `{dimension}`: {len(table)} valores distintos, "
            f"encabezados por {table.iloc[0][dimension]} ({int(table.iloc[0]['registros']):,}).",
            table,
            ChartSpec(type="hbar", x=dimension, y="registros", title=f"Registros por {dimension}"),
        )

    metric = ctx.metric
    if metric is None:
        return None
    series = ctx.df[metric].dropna()
    return _result(
        f"`{metric}`: mediana {series.median():,.2f}, media {series.mean():,.2f}, "
        f"rango {series.min():,.2f} – {series.max():,.2f}.",
        ctx.df[[metric]].dropna(),
        ChartSpec(type="hist", x=metric, y="", title=f"Distribución de {metric}"),
    )


#: Orden de evaluación. Las reglas específicas van antes que las genéricas.
RULES: Final[tuple[Rule, ...]] = (
    _rule_nulls,
    _rule_describe,
    _rule_correlation,
    _rule_outliers,
    _rule_entity_count,
    _rule_revenue,
    _rule_forecast,
    _rule_trend,
    _rule_distribution,
    _rule_ranking,
    _rule_total,
)


def suggested_questions(df: pd.DataFrame, limit: int = 4) -> list[str]:
    """Preguntas de ejemplo derivadas del dataset real, no fijas en el código."""
    schema = profile_schema(df)
    metric, dimension, date_column = (
        schema.primary_metric,
        schema.primary_dimension,
        schema.primary_date,
    )

    candidates: list[str] = []
    if metric and dimension:
        candidates.append(f"¿Cuál es el top 5 de {dimension} por {metric}?")
    if metric and date_column:
        candidates.append(f"Muéstrame la tendencia mensual de {metric}")
    if len(df.select_dtypes(include="number").columns) >= 2:
        candidates.append("Muéstrame correlaciones entre variables")
    if metric and date_column and dimension:
        candidates.append(f"Según la tendencia, ¿qué {dimension} liderará en 3 meses?")
    if metric:
        candidates.append(f"¿Hay valores atípicos en {metric}?")
    candidates.append("¿Cuántos valores nulos hay por columna?")

    return candidates[:limit]


def ask_rules(question: str, df: pd.DataFrame) -> AnalysisResult:
    """Responde con el motor por reglas. Nunca lanza: siempre devuelve algo útil."""
    ctx = _Context(
        question=question,
        normalized=normalize_text(question),
        df=df,
        schema=profile_schema(df),
    )

    for rule in RULES:
        try:
            result = rule(ctx)
        except Exception:  # pragma: no cover - una regla rota no debe tumbar la app
            import logging

            logging.getLogger(__name__).exception("Regla %s falló", rule.__name__)
            continue
        if result is not None:
            return result

    hints = suggested_questions(df, limit=3)
    return _result(
        "El modo local por reglas no reconoció esa pregunta. Prueba con: "
        + "; ".join(f"«{hint}»" for hint in hints)
        + ". Para preguntas libres, cambia al modo con IA en la barra lateral.",
        df.head(TOP_N * 2),
    )
