"""Tipos compartidos entre motores, sandbox y UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

ChartType = Literal["bar", "hbar", "line", "area", "pie", "scatter", "hist", "box", "none"]

VALID_CHART_TYPES: frozenset[str] = frozenset(
    {"bar", "hbar", "line", "area", "pie", "scatter", "hist", "box", "none"}
)


class AgentError(Exception):
    """Error esperado y explicable al usuario (no un bug)."""

    def __init__(self, message: str, *, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.message} {self.hint}".strip()


class ConfigurationError(AgentError):
    """Falta configuración (API key, servicio caído, modelo inexistente)."""


class DataError(AgentError):
    """El archivo o el dataset no se pueden usar."""


class CodeSafetyError(AgentError):
    """El código generado viola la política de seguridad."""


class SandboxTimeout(AgentError):
    """El código generado excedió el tiempo máximo de ejecución."""


@dataclass(frozen=True)
class ChartSpec:
    """Especificación normalizada de gráfico, independiente de Plotly."""

    type: ChartType = "none"
    x: str = ""
    y: str = ""
    color: str = ""
    title: str = ""

    @classmethod
    def from_raw(cls, raw: Any) -> ChartSpec:
        """Normaliza la salida (no confiable) de un LLM a un ``ChartSpec``."""
        if isinstance(raw, ChartSpec):
            return raw
        if not isinstance(raw, dict):
            return cls()

        chart_type = str(raw.get("type", "none")).strip().lower()
        if chart_type not in VALID_CHART_TYPES:
            chart_type = "none"

        def _as_name(value: Any) -> str:
            return str(value).strip() if isinstance(value, (str, int, float)) else ""

        return cls(
            type=chart_type,  # type: ignore[arg-type]
            x=_as_name(raw.get("x", "")),
            y=_as_name(raw.get("y", "")),
            color=_as_name(raw.get("color", "")),
            title=str(raw.get("title", "") or "")[:120],
        )

    def as_dict(self) -> dict[str, str]:
        return {"type": self.type, "x": self.x, "y": self.y, "color": self.color, "title": self.title}


@dataclass
class AnalysisResult:
    """Respuesta completa de un motor de análisis."""

    analysis: str
    table: pd.DataFrame
    chart: ChartSpec = field(default_factory=ChartSpec)
    code: str = ""
    engine: str = ""
    elapsed_ms: int = 0
    cached: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def is_single_value(self) -> bool:
        """True si el resultado es un único número: se muestra como KPI, no como gráfico."""
        return self.table.shape == (1, 1) and pd.api.types.is_numeric_dtype(self.table.iloc[:, 0])
