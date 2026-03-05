from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import re
import unicodedata

import numpy as np
import pandas as pd


@dataclass
class LocalOutput:
    analysis: str
    result_df: pd.DataFrame
    chart: dict[str, Any]


MESES = {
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


def _normalize_text(value: Any) -> str:
    text = str(value or "").lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text)


def _normalize_date_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "fecha" in out.columns:
        out["fecha"] = pd.to_datetime(out["fecha"], errors="coerce")
    for col in out.columns:
        if out[col].dtype == object and _normalize_text(col) in {"fecha", "date", "datetime"}:
            out[col] = pd.to_datetime(out[col], errors="coerce")
    return out


def _extract_month(question_lower: str) -> int | None:
    for nombre, numero in MESES.items():
        if nombre in question_lower:
            return numero
    return None


def _find_date_column(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    for col in df.columns:
        if _normalize_text(col) in {"fecha", "date", "datetime", "timestamp"}:
            return col
    return None


def _find_numeric_column(df: pd.DataFrame, q: str) -> str | None:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        return None
    qn = _normalize_text(q)
    for col in numeric_cols:
        if _normalize_text(col) in qn:
            return col
    for preferred in ["unidades", "ventas", "monto", "importe", "ingresos", "cantidad", "score", "valor"]:
        if preferred in [_normalize_text(c) for c in numeric_cols]:
            for col in numeric_cols:
                if _normalize_text(col) == preferred:
                    return col
    return numeric_cols[0]


def _find_group_column(df: pd.DataFrame, q: str) -> str | None:
    candidate_cols = [
        c
        for c in df.columns
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_categorical_dtype(df[c])
    ]
    if not candidate_cols:
        return None
    qn = _normalize_text(q)
    for col in candidate_cols:
        if _normalize_text(col) in qn:
            return col
    for preferred in ["producto", "categoria", "ciudad", "vendedor", "cliente", "pais", "region", "segmento"]:
        for col in candidate_cols:
            if _normalize_text(col) == preferred:
                return col
    return candidate_cols[0]


def _find_entity_match(df: pd.DataFrame, q: str) -> tuple[str, str] | None:
    qn = _normalize_text(q)
    best: tuple[str, str] | None = None
    best_len = 0
    for col in df.columns:
        if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_categorical_dtype(df[col])):
            continue
        uniques = df[col].dropna().astype(str).unique().tolist()
        if len(uniques) > 500:
            continue
        for value in uniques:
            vn = _normalize_text(value)
            if vn and vn in qn and len(vn) > best_len:
                best = (col, value)
                best_len = len(vn)
    return best


def ask_local(question: str, df: pd.DataFrame) -> LocalOutput:
    q = _normalize_text(question)
    data = _normalize_date_column(df)
    date_col = _find_date_column(data)
    numeric_col = _find_numeric_column(data, q)
    group_col = _find_group_column(data, q)

    if any(token in q for token in ["nulos", "faltantes", "missing", "null"]):
        result = pd.DataFrame(
            {
                "columna": data.columns,
                "nulos": [int(data[c].isna().sum()) for c in data.columns],
                "porcentaje_nulos": [round(float(data[c].isna().mean() * 100), 2) for c in data.columns],
            }
        ).sort_values("nulos", ascending=False)
        return LocalOutput(
            analysis="Resumen de valores nulos por columna.",
            result_df=result,
            chart={"type": "bar", "x": "columna", "y": "nulos", "title": "Nulos por columna"},
        )

    if any(token in q for token in ["resumen", "estadistico", "describe", "distribucion general"]):
        result = data.describe(include="all", datetime_is_numeric=True).transpose().reset_index().rename(columns={"index": "columna"})
        return LocalOutput(
            analysis="Resumen estadístico general del dataset.",
            result_df=result,
            chart={"type": "none", "x": "", "y": "", "title": "Resumen"},
        )

    if "correlacion" in q or "correlation" in q:
        num = data.select_dtypes(include="number")
        if num.shape[1] >= 2:
            corr = num.corr(numeric_only=True)
            rows = []
            cols = corr.columns.tolist()
            for i, c1 in enumerate(cols):
                for c2 in cols[i + 1 :]:
                    rows.append({"variable_1": c1, "variable_2": c2, "correlacion": float(corr.loc[c1, c2])})
            result = pd.DataFrame(rows).sort_values("correlacion", key=lambda s: s.abs(), ascending=False)
            return LocalOutput(
                analysis="Correlaciones entre variables numéricas (ordenadas por magnitud).",
                result_df=result,
                chart={"type": "bar", "x": "variable_1", "y": "correlacion", "title": "Correlaciones"},
            )

    if not {"producto", "unidades"}.issubset(data.columns):
        top = data.head(20)
        return LocalOutput(
            analysis="Modo gratis activo. No detecté columnas mínimas (producto/unidades), muestro vista previa.",
            result_df=top,
            chart={"type": "none", "x": "", "y": "", "title": "Vista previa"},
        )

    if (
        ("tendencia" in q or "proxim" in q or "próxim" in q)
        and "3" in q
        and "mes" in q
        and date_col is not None
        and group_col is not None
        and numeric_col is not None
    ):
        aux = data.dropna(subset=[date_col]).copy()
        aux["periodo"] = aux[date_col].dt.to_period("M").astype(str)
        monthly = (
            aux.groupby([group_col, "periodo"], as_index=False)[numeric_col]
            .sum()
            .sort_values([group_col, "periodo"])
        )

        forecasts: list[dict[str, float | str]] = []
        for group_value, group in monthly.groupby(group_col):
            y = group[numeric_col].astype(float).to_numpy()
            x = np.arange(len(y), dtype=float)
            if len(y) >= 2:
                slope, intercept = np.polyfit(x, y, 1)
                future_x = np.arange(len(y), len(y) + 3, dtype=float)
                pred = slope * future_x + intercept
                pred = np.clip(pred, 0, None)
            else:
                slope = 0.0
                pred = np.repeat(y[-1] if len(y) else 0.0, 3)

            forecast_total = float(np.round(pred.sum(), 2))
            forecast_avg = float(np.round(pred.mean(), 2))
            last_observed = float(np.round(y[-1], 2)) if len(y) else 0.0
            change_pct = float(np.round(((forecast_avg - last_observed) / last_observed) * 100, 2)) if last_observed > 0 else np.nan
            trend_label = "al alza" if slope > 0 else ("a la baja" if slope < 0 else "estable")

            forecasts.append(
                {
                    group_col: group_value,
                    "pronostico_3_meses": forecast_total,
                    "promedio_mensual_esperado": forecast_avg,
                    "ultimo_mes_observado": last_observed,
                    "variacion_pct_vs_ultimo_mes": change_pct,
                    "tendencia": trend_label,
                }
            )

        result = pd.DataFrame(forecasts).sort_values("pronostico_3_meses", ascending=False).head(10)

        if not result.empty:
            top_item = str(result.iloc[0][group_col])
            top_total = float(result.iloc[0]["pronostico_3_meses"])
            top_avg = float(result.iloc[0]["promedio_mensual_esperado"])
            top_trend = str(result.iloc[0]["tendencia"])
            summary_txt = (
                f"Top proyectado: {top_item} con {top_total:.2f} en 3 meses "
                f"(promedio mensual {top_avg:.2f}, tendencia {top_trend})."
            )
        else:
            summary_txt = "No hubo datos suficientes para proyectar."

        return LocalOutput(
            analysis=(
                f"Pronóstico para próximos 3 meses con tendencia lineal por {group_col} "
                f"usando la métrica {numeric_col}. {summary_txt}"
            ),
            result_df=result,
            chart={
                "type": "bar",
                "x": group_col,
                "y": "pronostico_3_meses",
                "title": "Top pronosticados (3 meses)",
            },
        )

    if any(token in q for token in ["cuantas veces", "cuantas compras", "cuantos registros", "frecuencia"]):
        match = _find_entity_match(data, q)
        if match:
            col, value = match
            normalized_series = data[col].astype(str).map(_normalize_text)
            filtered = data[normalized_series == _normalize_text(value)]
            row: dict[str, Any] = {"columna": col, "valor": value, "registros": int(len(filtered))}
            if "unidades" in filtered.columns and pd.api.types.is_numeric_dtype(filtered["unidades"]):
                row["unidades_totales"] = float(filtered["unidades"].sum())
            if "precio_unitario" in filtered.columns and "unidades" in filtered.columns:
                try:
                    row["ingresos_totales"] = float((filtered["unidades"] * filtered["precio_unitario"]).sum())
                except Exception:
                    pass
            result = pd.DataFrame([row])
            return LocalOutput(
                analysis=f"Conteo de registros para '{value}' en la columna '{col}'.",
                result_df=result,
                chart={"type": "none", "x": "", "y": "", "title": "Conteo"},
            )

        result = pd.DataFrame([{"registros_totales": int(len(data))}])
        return LocalOutput(
            analysis="Conteo total de registros del dataset.",
            result_df=result,
            chart={"type": "none", "x": "", "y": "", "title": "Conteo"},
        )

    if "más vendido" in q or "mas vendido" in q:
        month = _extract_month(q)
        filtered = data.copy()
        month_txt = ""
        if month and date_col is not None:
            filtered = filtered[filtered[date_col].dt.month == month]
            month_txt = f" en {list(MESES.keys())[list(MESES.values()).index(month)]}"
        metric = numeric_col or "unidades"
        group = group_col or "producto"
        if group not in filtered.columns or metric not in filtered.columns:
            fallback = filtered.head(20)
            return LocalOutput(
                analysis="No encontré columnas adecuadas para calcular 'más vendido'. Muestro vista previa.",
                result_df=fallback,
                chart={"type": "none", "x": "", "y": "", "title": "Vista previa"},
            )

        result = (
            filtered.groupby(group, dropna=False, as_index=False)[metric]
            .sum()
            .sort_values(metric, ascending=False)
            .head(10)
        )
        return LocalOutput(
            analysis=f"Top por {group}{month_txt}, ordenado por {metric}.",
            result_df=result,
            chart={"type": "bar", "x": group, "y": metric, "title": "Top resultados"},
        )

    if "ingres" in q or "factur" in q or "revenue" in q:
        if {"unidades", "precio_unitario"}.issubset(data.columns):
            calc = data.copy()
            calc["ingresos"] = calc["unidades"] * calc["precio_unitario"]
            if "por producto" in q and "producto" in calc.columns:
                result = (
                    calc.groupby("producto", as_index=False)["ingresos"]
                    .sum()
                    .sort_values("ingresos", ascending=False)
                )
                return LocalOutput(
                    analysis="Ingresos agregados por producto.",
                    result_df=result,
                    chart={"type": "bar", "x": "producto", "y": "ingresos", "title": "Ingresos por producto"},
                )

            total = calc["ingresos"].sum()
            result = pd.DataFrame([{"ingresos_totales": float(total)}])
            return LocalOutput(
                analysis="Ingresos totales calculados como unidades * precio_unitario.",
                result_df=result,
                chart={"type": "none", "x": "", "y": "", "title": "Ingresos totales"},
            )

    if ("por ciudad" in q or "ciudad" in q) and {"ciudad", "unidades"}.issubset(data.columns):
        result = (
            data.groupby("ciudad", as_index=False)["unidades"]
            .sum()
            .sort_values("unidades", ascending=False)
        )
        return LocalOutput(
            analysis="Unidades vendidas agregadas por ciudad.",
            result_df=result,
            chart={"type": "bar", "x": "ciudad", "y": "unidades", "title": "Unidades por ciudad"},
        )

    if ("tendencia" in q or "mensual" in q or "mes a mes" in q) and date_col is not None:
        aux = data.dropna(subset=[date_col]).copy()
        aux["periodo"] = aux[date_col].dt.to_period("M").astype(str)
        metric_col = numeric_col or aux.select_dtypes(include="number").columns[0]
        result = (
            aux.groupby("periodo", as_index=False)[metric_col]
            .sum()
            .sort_values("periodo")
        )
        return LocalOutput(
            analysis=f"Tendencia mensual de {metric_col}.",
            result_df=result,
            chart={"type": "line", "x": "periodo", "y": metric_col, "title": "Tendencia mensual"},
        )

    fallback = data.head(20)
    return LocalOutput(
        analysis=(
            "Modo gratis activo. No reconocí esa consulta todavía. "
            "Prueba: 'cuántas veces compró Diego Ramos', 'top por categoría', 'nulos por columna', 'correlación' o 'tendencia próximos 3 meses'."
        ),
        result_df=fallback,
        chart={"type": "none", "x": "", "y": "", "title": "Vista previa"},
    )
