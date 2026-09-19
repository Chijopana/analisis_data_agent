"""Orquestación: elige el motor, ejecuta el análisis y cachea el resultado.

Aquí vive la lógica que antes estaba mezclada con la UI en ``app.py``, para que
se pueda probar sin levantar Streamlit.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Final

import pandas as pd

from agent.charts import infer_chart_spec
from agent.config import Settings, get_settings
from agent.llm import ask_model
from agent.loader import normalize_text
from agent.models import AgentError, AnalysisResult, ChartSpec
from agent.rules_engine import ask_rules
from agent.sandbox import execute_generated_code

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EngineInfo:
    key: str
    label: str
    description: str
    needs_network: bool


ENGINES: Final[tuple[EngineInfo, ...]] = (
    EngineInfo(
        key="rules",
        label="Local (reglas)",
        description="Sin IA y sin red. Instantáneo y determinista; entiende un repertorio fijo de preguntas.",
        needs_network=False,
    ),
    EngineInfo(
        key="ollama",
        label="IA local (Ollama)",
        description="Un modelo en tu máquina. Preguntas libres sin coste ni datos fuera del equipo.",
        needs_network=False,
    ),
    EngineInfo(
        key="openai",
        label="IA en la nube (OpenAI)",
        description="La mejor calidad de respuesta. Envía el esquema (y opcionalmente una muestra) a OpenAI.",
        needs_network=True,
    ),
)

ENGINES_BY_KEY: Final[dict[str, EngineInfo]] = {engine.key: engine for engine in ENGINES}
ENGINES_BY_LABEL: Final[dict[str, EngineInfo]] = {engine.label: engine for engine in ENGINES}


class ResultCache:
    """LRU acotada. La versión anterior era un ``dict`` que crecía sin límite."""

    def __init__(self, max_entries: int) -> None:
        self._max_entries = max(1, max_entries)
        self._store: OrderedDict[str, AnalysisResult] = OrderedDict()

    def get(self, key: str) -> AnalysisResult | None:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: str, value: AnalysisResult) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self._max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """Huella estable del dataset, para invalidar la caché al cambiar de fichero."""
    parts = [
        ",".join(str(c) for c in df.columns),
        f"{df.shape[0]}x{df.shape[1]}",
        ",".join(str(t) for t in df.dtypes),
    ]
    if not df.empty:
        parts.append(df.head(20).to_json(orient="split", date_format="iso"))
        parts.append(df.tail(5).to_json(orient="split", date_format="iso"))
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]


_PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)


def _normalize_question(question: str) -> str:
    """Normaliza para la caché: además de acentos y mayúsculas, quita puntuación.

    Así «¿Cuántos NULOS hay?» y «cuantos nulos hay» comparten entrada.
    """
    return re.sub(r"\s+", " ", _PUNCTUATION.sub(" ", normalize_text(question))).strip()


def cache_key(engine_key: str, question: str, df: pd.DataFrame) -> str:
    return f"{engine_key}|{_normalize_question(question)}|{dataset_fingerprint(df)}"


def _run_llm_engine(
    question: str, df: pd.DataFrame, engine: EngineInfo, settings: Settings
) -> AnalysisResult:
    provider = "openai" if engine.key == "openai" else "ollama"
    response = ask_model(question, df, provider=provider, settings=settings)  # type: ignore[arg-type]
    execution = execute_generated_code(df, response.code, settings)

    warnings: list[str] = []
    if execution.truncated:
        warnings.append(f"El resultado se recortó a {settings.sandbox_max_result_rows:,} filas.")
    if not execution.isolated:
        warnings.append("El código se ejecutó sin aislamiento de proceso (respaldo).")
    if execution.table.empty:
        warnings.append("El código generado devolvió una tabla vacía.")

    chart = response.chart if response.chart.type != "none" else infer_chart_spec(execution.table)
    if chart.type != "none" and (chart.x not in execution.table.columns):
        chart = infer_chart_spec(execution.table)

    return AnalysisResult(
        analysis=response.analysis,
        table=execution.table,
        chart=chart,
        code=response.code,
        engine=f"{engine.label} · {response.model}",
        warnings=warnings,
    )


def run_analysis(
    question: str,
    df: pd.DataFrame,
    engine_key: str,
    *,
    cache: ResultCache | None = None,
    settings: Settings | None = None,
) -> AnalysisResult:
    """Ejecuta el análisis con el motor pedido, usando la caché si está disponible.

    Nunca lanza :class:`AgentError` hacia arriba desde los motores con IA: si el
    modelo falla, cae al motor por reglas con un aviso explícito.
    """
    settings = settings or get_settings()
    engine = ENGINES_BY_KEY.get(engine_key, ENGINES_BY_KEY["rules"])

    if not question.strip():
        raise AgentError("La pregunta está vacía.")

    key = cache_key(engine.key, question, df)
    if cache is not None:
        hit = cache.get(key)
        if hit is not None:
            logger.debug("Cache hit para %s", key[:16])
            return AnalysisResult(
                analysis=hit.analysis,
                table=hit.table,
                chart=hit.chart,
                code=hit.code,
                engine=hit.engine,
                elapsed_ms=hit.elapsed_ms,
                cached=True,
                warnings=hit.warnings,
            )

    started = time.perf_counter()
    if engine.key == "rules":
        result = ask_rules(question, df)
    else:
        try:
            result = _run_llm_engine(question, df, engine, settings)
        except AgentError as exc:
            logger.info("Motor %s falló (%s); se usa el motor por reglas", engine.key, exc)
            result = ask_rules(question, df)
            result.warnings.insert(0, f"{engine.label} no pudo responder: {exc}. Respuesta del motor local.")

    if result.chart.type == "none" and not result.table.empty:
        result.chart = infer_chart_spec(result.table)

    result.elapsed_ms = int((time.perf_counter() - started) * 1000)

    if cache is not None:
        cache.put(key, result)
    return result


def ensure_chart(result: AnalysisResult) -> ChartSpec:
    """Especificación de gráfico utilizable para ``result``."""
    if result.chart.type != "none":
        return result.chart
    return infer_chart_spec(result.table)
