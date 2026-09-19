"""Perfilado de calidad de datos.

Estaba embebido en ``app.py``; aquí es testeable y más completo: añade
cardinalidad, memoria, constantes y una nota de calidad por columna.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from agent.schema import profile_schema


@dataclass(frozen=True)
class QualityReport:
    per_column: pd.DataFrame
    row_count: int
    duplicate_rows: int
    total_nulls: int
    memory_mb: float
    issues: list[str]

    @property
    def score(self) -> int:
        """Puntuación 0-100 orientativa: completitud menos penalizaciones."""
        # Sin columnas o sin filas no hay nada que puntuar: un fichero con solo
        # cabecera no es "90% de calidad", es inservible.
        if self.per_column.empty or self.row_count == 0:
            return 0
        mean_nulls = self.per_column["pct_nulos"].mean()
        if pd.isna(mean_nulls):
            return 0
        completeness = 100.0 - float(mean_nulls)
        penalty = min(20.0, self.duplicate_rows * 0.5) + 5.0 * len(self.issues)
        return max(0, min(100, round(completeness - penalty)))


def _null_ratio(series: pd.Series) -> float:
    """Proporción de nulos, con 0.0 para series vacías en lugar de NaN."""
    if len(series) == 0:
        return 0.0
    return float(series.isna().mean())


def _column_note(series: pd.Series, row_count: int) -> str:
    distinct = int(series.nunique(dropna=True))
    null_ratio = _null_ratio(series)
    if row_count == 0:
        return "sin filas"
    if null_ratio == 1.0:
        return "vacía por completo"
    if distinct <= 1 and row_count > 1:
        return "valor constante"
    if null_ratio > 0.5:
        return "más de la mitad sin valor"
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        negatives = int((series < 0).sum())
        if negatives:
            return f"{negatives} valor(es) negativo(s)"
    if distinct == row_count and row_count > 1:
        return "todos los valores distintos"
    return ""


def profile(df: pd.DataFrame) -> QualityReport:
    """Genera el informe de calidad del dataset."""
    row_count = len(df)
    schema = profile_schema(df)
    role_by_column: dict[str, str] = {}
    for role, columns in (
        ("fecha", schema.date_columns),
        ("métrica", schema.metric_columns),
        ("dimensión", schema.dimension_columns),
        ("identificador", schema.id_columns),
    ):
        for column in columns:
            role_by_column[column] = role

    records = []
    for column in df.columns:
        series = df[column]
        records.append(
            {
                "columna": str(column),
                "rol": role_by_column.get(str(column), "-"),
                "tipo": str(series.dtype),
                "nulos": int(series.isna().sum()),
                "pct_nulos": round(_null_ratio(series) * 100, 2),
                "unicos": int(series.nunique(dropna=True)),
                "nota": _column_note(series, row_count),
            }
        )

    columns = ["columna", "rol", "tipo", "nulos", "pct_nulos", "unicos", "nota"]
    # Un DataFrame sin columnas produce una tabla vacía: se fija el esquema para
    # que el resto del informe pueda consultar sus columnas sin KeyError.
    per_column = pd.DataFrame(records, columns=columns)
    if not per_column.empty:
        per_column = per_column.sort_values(["pct_nulos", "columna"], ascending=[False, True])

    duplicate_rows = int(df.duplicated().sum())

    issues: list[str] = []
    if duplicate_rows:
        pct = duplicate_rows / max(row_count, 1) * 100
        issues.append(f"{duplicate_rows:,} filas duplicadas ({pct:.1f}%).")
    empty_columns = per_column.loc[per_column["nota"] == "vacía por completo", "columna"].tolist()
    if empty_columns:
        issues.append(f"Columnas sin ningún valor: {', '.join(empty_columns)}.")
    constant_columns = per_column.loc[per_column["nota"] == "valor constante", "columna"].tolist()
    if constant_columns:
        issues.append(f"Columnas con un único valor (no aportan información): {', '.join(constant_columns)}.")
    negative_notes = per_column.loc[per_column["nota"].str.contains("negativo", na=False), "columna"].tolist()
    if negative_notes:
        issues.append(
            f"Valores negativos en: {', '.join(negative_notes)}. Revisa si son devoluciones o errores."
        )
    if not schema.metric_columns:
        issues.append("No se detectó ninguna columna numérica que sirva como métrica.")
    if not schema.date_columns:
        issues.append("No se detectó columna de fecha: no habrá análisis temporales.")
    if row_count == 0:
        issues.append("El archivo tiene cabecera pero ninguna fila de datos.")

    return QualityReport(
        per_column=per_column,
        row_count=row_count,
        duplicate_rows=duplicate_rows,
        total_nulls=int(df.isna().sum().sum()),
        memory_mb=round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 2),
        issues=issues,
    )
