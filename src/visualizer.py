from typing import Any

import pandas as pd
import plotly.express as px


def infer_chart_spec(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"type": "none", "x": "", "y": "", "title": "Sin datos"}

    cols = df.columns.tolist()
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    if len(cols) >= 2 and numeric_cols:
        x = cols[0]
        y = numeric_cols[0] if numeric_cols[0] in cols else cols[1]
        return {"type": "bar", "x": x, "y": y, "title": f"{y} por {x}"}

    if numeric_cols:
        return {
            "type": "hist",
            "x": numeric_cols[0],
            "y": "",
            "title": f"Distribución de {numeric_cols[0]}",
        }

    return {"type": "none", "x": "", "y": "", "title": "Sin gráfico sugerido"}


def build_chart(df: pd.DataFrame, chart: dict[str, Any]):
    chart_type = str(chart.get("type", "none")).lower()
    x = chart.get("x", "")
    y = chart.get("y", "")
    title = chart.get("title", "Resultado")

    if chart_type == "none":
        return None

    if chart_type in {"bar", "line", "scatter", "pie"} and (x not in df.columns or y not in df.columns):
        return None
    if chart_type == "hist" and x not in df.columns:
        return None

    if chart_type == "bar":
        return px.bar(df, x=x, y=y, title=title)
    if chart_type == "line":
        return px.line(df, x=x, y=y, title=title)
    if chart_type == "scatter":
        return px.scatter(df, x=x, y=y, title=title)
    if chart_type == "pie":
        return px.pie(df, names=x, values=y, title=title)
    if chart_type == "hist":
        return px.histogram(df, x=x, title=title)

    return None
