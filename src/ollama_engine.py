import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from openai import APIConnectionError, OpenAI

from src.safe_exec import CodeSafetyError, execute_generated_code


@dataclass
class OllamaOutput:
    analysis: str
    code: str
    chart: dict[str, Any]


SYSTEM_PROMPT = """
Eres un analista de datos experto.
Tu tarea es responder preguntas de negocio sobre un DataFrame de pandas llamado `df`.

Responde SIEMPRE en formato JSON válido con esta estructura exacta:
{
  "analysis": "explicación breve en español",
  "code": "código Python usando pandas que asigne el resultado final a result_df",
  "chart": {
    "type": "bar|line|pie|scatter|hist|none",
    "x": "nombre_columna_o_vacio",
    "y": "nombre_columna_o_vacio",
    "title": "título del gráfico"
  }
}

Reglas:
- El código debe usar únicamente `df`, `pd`, `np`.
- El resultado SIEMPRE debe quedar en `result_df`.
- Si no hay necesidad de gráfico, usa type='none'.
- No incluyas markdown ni texto fuera del JSON.
""".strip()


def build_schema_context(df: pd.DataFrame) -> str:
    cols = []
    for col in df.columns:
        non_null = int(df[col].notna().sum())
        cols.append(
            {
                "name": col,
                "dtype": str(df[col].dtype),
                "non_null": non_null,
            }
        )
    payload = {
        "rows": int(df.shape[0]),
        "columns": cols,
        "sample": df.head(8).to_dict(orient="records"),
    }
    return json.dumps(payload, ensure_ascii=False)


def ask_ollama(question: str, df: pd.DataFrame) -> OllamaOutput:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

    client = OpenAI(base_url=base_url, api_key="ollama")

    schema_context = build_schema_context(df)
    user_prompt = (
        f"Pregunta del usuario: {question}\n\n"
        f"Contexto del DataFrame (JSON):\n{schema_context}"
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
    except APIConnectionError as exc:
        raise ValueError(
            "No se pudo conectar con Ollama. Inicia Ollama y verifica OLLAMA_BASE_URL (por defecto http://localhost:11434/v1)."
        ) from exc
    except Exception as exc:
        raise ValueError(
            "Ollama respondió con error. Verifica que el modelo exista (ej: ollama pull llama3.1:8b)."
        ) from exc

    content = response.choices[0].message.content or "{}"
    parsed = json.loads(content)

    return OllamaOutput(
        analysis=parsed.get("analysis", "Sin análisis generado."),
        code=parsed.get("code", "result_df = df.head(10)"),
        chart=parsed.get(
            "chart",
            {"type": "none", "x": "", "y": "", "title": "Resultado"},
        ),
    )


def run_generated_code(df: pd.DataFrame, code: str) -> pd.DataFrame:
    try:
        return execute_generated_code(df, code)
    except CodeSafetyError as exc:
        raise ValueError(
            f"Bloqueado por seguridad: {exc}"
        ) from exc
