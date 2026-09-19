"""Inferencia del *rol* de cada columna: fecha, métrica o dimensión.

Es la pieza que permite que el motor por reglas funcione con cualquier dataset y
no solo con el CSV de ventas de ejemplo.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final

import pandas as pd

from agent.loader import normalize_text

#: Nombres que sugieren una métrica de negocio, por orden de preferencia.
METRIC_HINTS: Final[tuple[str, ...]] = (
    "unidades",
    "cantidad",
    "ventas",
    "ingresos",
    "importe",
    "monto",
    "total",
    "revenue",
    "amount",
    "quantity",
    "valor",
    "score",
)

#: Nombres que sugieren una dimensión de agrupación, por orden de preferencia.
DIMENSION_HINTS: Final[tuple[str, ...]] = (
    "producto",
    "articulo",
    "item",
    "categoria",
    "category",
    "ciudad",
    "city",
    "region",
    "pais",
    "country",
    "cliente",
    "customer",
    "vendedor",
    "canal",
    "channel",
    "segmento",
)

_DATE_NAMES: Final[frozenset[str]] = frozenset(
    {"fecha", "date", "datetime", "timestamp", "dia", "day", "periodo"}
)

#: Identificadores cortos y ambiguos: se comparan como *palabra completa*.
#: Con coincidencia por subcadena, ``"id" in "unidades"`` es cierto y la columna
#: de unidades se clasificaba como identificador, quedando fuera de las métricas.
_ID_TOKENS: Final[frozenset[str]] = frozenset({"id", "ids", "code", "cod", "key", "pk", "ref"})

#: Identificadores inequívocos: basta con que aparezcan en el nombre.
_ID_SUBSTRINGS: Final[tuple[str, ...]] = (
    "uuid",
    "guid",
    "codigo",
    "ticket",
    "factura",
    "hash",
    "identificador",
)

_TOKEN_SPLIT: Final = re.compile(r"[^a-z0-9]+")


def _looks_like_identifier(column: str) -> bool:
    normalized = normalize_text(column)
    if any(hint in normalized for hint in _ID_SUBSTRINGS):
        return True
    tokens = {token for token in _TOKEN_SPLIT.split(normalized) if token}
    return bool(tokens & _ID_TOKENS)


def is_categorical(series: pd.Series) -> bool:
    """Sustituye a ``pd.api.types.is_categorical_dtype``, obsoleto desde pandas 2.2."""
    return isinstance(series.dtype, pd.CategoricalDtype)


@dataclass(frozen=True)
class SchemaProfile:
    """Roles inferidos de las columnas de un DataFrame."""

    date_columns: list[str] = field(default_factory=list)
    metric_columns: list[str] = field(default_factory=list)
    dimension_columns: list[str] = field(default_factory=list)
    id_columns: list[str] = field(default_factory=list)

    @property
    def primary_date(self) -> str | None:
        return self.date_columns[0] if self.date_columns else None

    @property
    def primary_metric(self) -> str | None:
        return self.metric_columns[0] if self.metric_columns else None

    @property
    def primary_dimension(self) -> str | None:
        return self.dimension_columns[0] if self.dimension_columns else None

    def metric_for(self, question: str) -> str | None:
        """Métrica mencionada en la pregunta; si no, la principal."""
        return _match_by_name(question, self.metric_columns) or self.primary_metric

    def dimension_for(self, question: str) -> str | None:
        """Dimensión mencionada en la pregunta; si no, la principal."""
        return _match_by_name(question, self.dimension_columns) or self.primary_dimension


def _match_by_name(question: str, columns: list[str]) -> str | None:
    """Columna cuyo nombre aparece en la pregunta; gana la coincidencia más larga."""
    normalized_question = normalize_text(question)
    best: str | None = None
    best_length = 0
    for column in columns:
        token = normalize_text(column)
        if token and token in normalized_question and len(token) > best_length:
            best, best_length = column, len(token)
    return best


def _hint_rank(column: str, hints: tuple[str, ...]) -> int:
    """Posición del primer *hint* que aparece en el nombre; ``len(hints)`` si ninguno."""
    normalized = normalize_text(column)
    for index, hint in enumerate(hints):
        if hint in normalized:
            return index
    return len(hints)


def profile_schema(df: pd.DataFrame) -> SchemaProfile:
    """Clasifica cada columna por su rol analítico."""
    date_columns: list[str] = []
    metric_columns: list[str] = []
    dimension_columns: list[str] = []
    id_columns: list[str] = []

    row_count = max(len(df), 1)

    for column in df.columns:
        series = df[column]
        name = str(column)
        normalized = normalize_text(name)

        if pd.api.types.is_datetime64_any_dtype(series) or isinstance(series.dtype, pd.PeriodDtype):
            date_columns.append(name)
            continue
        if normalized in _DATE_NAMES:
            date_columns.append(name)
            continue

        looks_like_id = _looks_like_identifier(name)

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            # Un entero casi único con nombre de identificador no es una métrica.
            if looks_like_id and series.nunique(dropna=True) / row_count > 0.9:
                id_columns.append(name)
            else:
                metric_columns.append(name)
            continue

        if (
            pd.api.types.is_object_dtype(series)
            or is_categorical(series)
            or pd.api.types.is_bool_dtype(series)
        ):
            distinct = series.nunique(dropna=True)
            almost_unique = distinct / row_count > 0.9 and distinct > 50
            if looks_like_id or almost_unique:
                id_columns.append(name)
            else:
                dimension_columns.append(name)

    metric_columns.sort(key=lambda c: (_hint_rank(c, METRIC_HINTS), list(df.columns).index(c)))
    dimension_columns.sort(key=lambda c: (_hint_rank(c, DIMENSION_HINTS), list(df.columns).index(c)))

    return SchemaProfile(
        date_columns=date_columns,
        metric_columns=metric_columns,
        dimension_columns=dimension_columns,
        id_columns=id_columns,
    )


def ensure_datetime(df: pd.DataFrame, column: str) -> pd.Series:
    """Devuelve ``column`` como datetime, convirtiéndola si hace falta.

    Evita el ``AttributeError`` de llamar a ``.dt`` sobre una columna que se
    identificó como fecha por el nombre pero sigue siendo texto.
    """
    series = df[column]
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if isinstance(series.dtype, pd.PeriodDtype):
        return series.dt.to_timestamp()
    return pd.to_datetime(series, errors="coerce", format="mixed")
