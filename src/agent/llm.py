"""Cliente único para los proveedores compatibles con la API de OpenAI.

``ai_engine.py`` y ``ollama_engine.py`` eran el mismo fichero duplicado (prompt,
contexto de esquema y parseo incluidos). Aquí hay una sola implementación
parametrizada por proveedor.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)

from agent.config import Settings, get_settings
from agent.models import ChartSpec, ConfigurationError, DataError
from agent.redaction import redact_sample

logger = logging.getLogger(__name__)

Provider = Literal["openai", "ollama"]

SYSTEM_PROMPT = """
Eres un analista de datos experto. Respondes preguntas de negocio sobre un
DataFrame de pandas llamado `df`.

Devuelve SIEMPRE un JSON válido con esta estructura exacta:
{
  "analysis": "explicación breve en español, con las cifras clave",
  "code": "código Python con pandas que asigne el resultado final a result_df",
  "chart": {
    "type": "bar|hbar|line|area|pie|scatter|hist|box|none",
    "x": "nombre_columna_o_vacio",
    "y": "nombre_columna_o_vacio",
    "title": "título del gráfico"
  }
}

Reglas del código (se valida antes de ejecutarse; si las incumples, se rechaza):
- Solo puedes usar los nombres `df`, `pd`, `np` y variables que tú definas.
- El resultado final SIEMPRE en `result_df`.
- Prohibido: import, def, class, lambda, while, try, with, open, eval, exec.
- Prohibido: `.query(...)` y `.eval(...)`. Filtra con máscaras booleanas.
- Prohibido: cualquier `read_*` o `to_csv`/`to_excel`/`to_pickle`. No hay E/S.
- Para filtrar por fecha usa `pd.to_datetime(df['col'])` y el accesor `.dt`.
- Agrega con `groupby(..., as_index=False)` para que el resultado sea tabular.
- Devuelve como mucho las 50 filas más relevantes (usa `.head(...)`).

Reglas del análisis:
- Escribe en español, en 1-3 frases, citando los números del resultado.
- Si la pregunta no se puede responder con las columnas disponibles, dilo en
  `analysis` y devuelve en `result_df` lo más cercano que sí exista.
- Si un gráfico no aporta, usa `"type": "none"`.
""".strip()


@dataclass(frozen=True)
class LLMResponse:
    analysis: str
    code: str
    chart: ChartSpec
    model: str


def build_schema_context(df: pd.DataFrame, *, sample_rows: int = 5, redact: bool = True) -> dict[str, Any]:
    """Contexto que se manda al modelo. Todo lo que sale del equipo pasa por aquí."""
    columns = []
    for column in df.columns:
        series = df[column]
        entry: dict[str, Any] = {
            "nombre": str(column),
            "tipo": str(series.dtype),
            "no_nulos": int(series.notna().sum()),
            "unicos": int(series.nunique(dropna=True)),
        }
        # Rangos y categorías ayudan mucho al modelo y no revelan filas concretas.
        if pd.api.types.is_numeric_dtype(series) and series.notna().any():
            entry["min"] = float(series.min())
            entry["max"] = float(series.max())
        elif pd.api.types.is_datetime64_any_dtype(series) and series.notna().any():
            entry["min"] = str(series.min())
            entry["max"] = str(series.max())
        columns.append(entry)

    payload: dict[str, Any] = {"filas": len(df), "columnas": columns, "muestra": []}

    if sample_rows > 0:
        sample = redact_sample(df.head(sample_rows), enabled=redact)
        payload["muestra"] = json.loads(sample.to_json(orient="records", date_format="iso"))

    return payload


def _build_client(provider: Provider, settings: Settings) -> OpenAI:
    if provider == "openai":
        if not settings.has_openai_key:
            raise ConfigurationError(
                "Falta `OPENAI_API_KEY`.",
                hint="Copia `.env.example` a `.env` y añade tu clave, o usa otro modo.",
            )
        kwargs: dict[str, Any] = {
            "api_key": settings.openai_api_key,
            "timeout": settings.llm_timeout_s,
            "max_retries": 2,
        }
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        return OpenAI(**kwargs)

    return OpenAI(
        base_url=settings.ollama_base_url,
        api_key="ollama",  # Ollama ignora la clave pero el cliente la exige.
        timeout=settings.llm_timeout_s,
        max_retries=1,
    )


def _model_for(provider: Provider, settings: Settings) -> str:
    return settings.openai_model if provider == "openai" else settings.ollama_model


def _parse_response(content: str, model: str) -> LLMResponse:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        # Algunos modelos locales envuelven el JSON en texto: recorta al primer objeto.
        start, end = content.find("{"), content.rfind("}")
        if start == -1 or end <= start:
            raise DataError(
                "El modelo no devolvió un JSON válido.",
                hint="Prueba con otro modelo o repite la pregunta.",
            ) from exc
        try:
            parsed = json.loads(content[start : end + 1])
        except json.JSONDecodeError:
            raise DataError(
                "El modelo no devolvió un JSON válido.",
                hint="Prueba con otro modelo o repite la pregunta.",
            ) from exc

    if not isinstance(parsed, dict):
        raise DataError("El modelo devolvió un JSON con una forma inesperada.")

    analysis = str(parsed.get("analysis") or "").strip() or "El modelo no explicó el resultado."
    code = str(parsed.get("code") or "").strip()
    if not code:
        raise DataError(
            "El modelo no devolvió código para calcular el resultado.",
            hint="Reformula la pregunta de forma más concreta.",
        )

    return LLMResponse(
        analysis=analysis,
        code=code,
        chart=ChartSpec.from_raw(parsed.get("chart")),
        model=model,
    )


def ask_model(
    question: str,
    df: pd.DataFrame,
    *,
    provider: Provider,
    settings: Settings | None = None,
) -> LLMResponse:
    """Pregunta al proveedor indicado y devuelve su plan de análisis."""
    settings = settings or get_settings()
    client = _build_client(provider, settings)
    model = _model_for(provider, settings)

    context = build_schema_context(df, sample_rows=settings.llm_sample_rows, redact=settings.llm_redact_pii)
    user_prompt = (
        f"Pregunta del usuario: {question.strip()}\n\n"
        f"Contexto del DataFrame (JSON):\n{json.dumps(context, ensure_ascii=False)}"
    )

    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
    except AuthenticationError as exc:
        raise ConfigurationError(
            "El proveedor rechazó la API key (401).",
            hint="Revisa `OPENAI_API_KEY` en tu `.env`.",
        ) from exc
    except RateLimitError as exc:
        raise ConfigurationError(
            "Límite de cuota alcanzado (429).",
            hint="Revisa facturación y límites en platform.openai.com/account/billing.",
        ) from exc
    except NotFoundError as exc:
        hint = (
            f"Descarga el modelo con `ollama pull {model}`."
            if provider == "ollama"
            else f"Comprueba que tu cuenta tiene acceso a `{model}`."
        )
        raise ConfigurationError(f"El modelo `{model}` no existe o no es accesible.", hint=hint) from exc
    except APITimeoutError as exc:
        raise ConfigurationError(
            f"El modelo no respondió en {settings.llm_timeout_s}s.",
            hint="Sube `LLM_TIMEOUT_S` o usa un modelo más rápido.",
        ) from exc
    except APIConnectionError as exc:
        hint = (
            "Arranca Ollama y verifica `OLLAMA_BASE_URL`."
            if provider == "ollama"
            else "Revisa tu conexión, firewall o proxy."
        )
        raise ConfigurationError("No se pudo conectar con el proveedor.", hint=hint) from exc
    except BadRequestError as exc:
        # El caso típico: un modelo local sin soporte de `response_format`.
        logger.info("Reintentando sin response_format: %s", exc)
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
    except APIStatusError as exc:
        raise ConfigurationError(
            f"El proveedor devolvió un error HTTP {exc.status_code}.",
            hint="Reinténtalo en unos segundos.",
        ) from exc

    if not response.choices:
        raise DataError("El modelo devolvió una respuesta vacía.")

    return _parse_response(response.choices[0].message.content or "", model)
