"""Pruebas del cliente de modelos: parseo defensivo y contexto enviado.

La salida de un LLM no es de fiar. Todo lo que llega de él se valida aquí antes
de tocar el resto del sistema.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from agent.config import Settings
from agent.llm import _parse_response, build_schema_context
from agent.models import ConfigurationError, DataError


def _payload(**overrides) -> str:
    base = {
        "analysis": "El producto líder es Teclado.",
        "code": "result_df = df.head()",
        "chart": {"type": "bar", "x": "producto", "y": "unidades", "title": "t"},
    }
    base.update(overrides)
    return json.dumps(base)


def test_parsea_respuesta_valida() -> None:
    response = _parse_response(_payload(), "modelo-x")
    assert response.analysis.startswith("El producto")
    assert response.code == "result_df = df.head()"
    assert response.chart.type == "bar"
    assert response.model == "modelo-x"


def test_extrae_json_envuelto_en_texto() -> None:
    """Los modelos locales suelen añadir prosa alrededor del JSON."""
    ruidoso = f"Claro, aquí tienes:\n{_payload()}\n¡Espero que ayude!"
    assert _parse_response(ruidoso, "m").code == "result_df = df.head()"


def test_json_invalido_da_error_explicable() -> None:
    with pytest.raises(DataError, match="JSON"):
        _parse_response("esto no es json", "m")


def test_json_que_no_es_objeto() -> None:
    with pytest.raises(DataError):
        _parse_response("[1, 2, 3]", "m")


def test_sin_codigo_es_error() -> None:
    with pytest.raises(DataError, match="código"):
        _parse_response(_payload(code=""), "m")


def test_sin_analisis_usa_texto_por_defecto() -> None:
    assert _parse_response(_payload(analysis=""), "m").analysis


def test_chart_corrupto_se_degrada_a_none() -> None:
    assert _parse_response(_payload(chart="no es un dict"), "m").chart.type == "none"
    assert _parse_response(_payload(chart={"type": "3d-pastel"}), "m").chart.type == "none"


def test_titulo_de_chart_se_recorta() -> None:
    largo = {"type": "bar", "x": "a", "y": "b", "title": "x" * 500}
    assert len(_parse_response(_payload(chart=largo), "m").chart.title) <= 120


# --------------------------------------------------------------------------- #
# Contexto enviado al modelo: contrato de privacidad
# --------------------------------------------------------------------------- #


def test_contexto_incluye_esquema_y_rangos(ventas: pd.DataFrame) -> None:
    context = build_schema_context(ventas, sample_rows=0)
    assert context["filas"] == len(ventas)
    unidades = next(c for c in context["columnas"] if c["nombre"] == "unidades")
    assert unidades["min"] == 2 and unidades["max"] == 30


def test_sin_muestra_no_sale_ninguna_fila(ventas: pd.DataFrame) -> None:
    context = build_schema_context(ventas, sample_rows=0)
    assert context["muestra"] == []
    # Ningún valor concreto de una fila aparece en el payload serializado.
    assert "Ana López" not in json.dumps(context, ensure_ascii=False)


def test_la_muestra_va_redactada(ventas: pd.DataFrame) -> None:
    context = build_schema_context(ventas, sample_rows=3, redact=True)
    serializado = json.dumps(context, ensure_ascii=False)
    assert len(context["muestra"]) == 3
    assert "Ana López" not in serializado  # el vendedor se seudonimiza


def test_redaccion_desactivada_envia_los_datos(ventas: pd.DataFrame) -> None:
    context = build_schema_context(ventas, sample_rows=3, redact=False)
    assert "Ana López" in json.dumps(context, ensure_ascii=False)


def test_sin_api_key_error_accionable(ventas: pd.DataFrame) -> None:
    from agent.llm import ask_model

    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        ask_model("hola", ventas, provider="openai", settings=Settings(openai_api_key=""))
