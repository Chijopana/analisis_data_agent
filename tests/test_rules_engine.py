"""Pruebas del motor por reglas, incluidas las regresiones de la versión anterior."""

from __future__ import annotations

import pandas as pd
import pytest

from agent.rules_engine import ask_rules, suggested_questions


def test_ranking_por_mes(ventas: pd.DataFrame) -> None:
    result = ask_rules("¿Cuál fue el producto más vendido en marzo?", ventas)
    assert "marzo" in result.analysis
    assert result.table.iloc[0]["producto"] == "Ratón"  # 30 unidades en marzo
    assert result.chart.type in {"bar", "hbar"}


def test_conteo_de_entidad(ventas: pd.DataFrame) -> None:
    result = ask_rules("¿Cuántas veces compró Ana López?", ventas)
    assert result.table.iloc[0]["registros"] == 4


def test_correlacion(ventas: pd.DataFrame) -> None:
    result = ask_rules("Muéstrame correlaciones entre variables", ventas)
    assert "correlacion" in result.table.columns
    assert "causalidad" in result.analysis  # la advertencia estadística es obligatoria


def test_nulos(con_nulos: pd.DataFrame) -> None:
    result = ask_rules("¿Cuántos valores nulos hay?", con_nulos)
    fila_vacia = result.table[result.table["columna"] == "vacia"].iloc[0]
    assert fila_vacia["pct_nulos"] == 100.0


def test_tendencia_mensual(ventas: pd.DataFrame) -> None:
    result = ask_rules("Muéstrame la tendencia mensual de unidades", ventas)
    assert result.chart.type == "line"
    assert len(result.table) == 3  # enero, febrero, marzo


def test_pronostico(ventas: pd.DataFrame) -> None:
    result = ask_rules("Según la tendencia, ¿qué se venderá más en 3 meses?", ventas)
    assert "pronostico_3_meses" in result.table.columns
    assert "extrapolación" in result.analysis  # debe declarar sus límites


def test_ingresos_derivados(ventas: pd.DataFrame) -> None:
    """Sin columna de ingresos, se deriva de unidades x precio y se avisa."""
    result = ask_rules("¿Cuáles son los ingresos totales?", ventas)
    esperado = (ventas["unidades"] * ventas["precio_unitario"]).sum()
    assert result.table.iloc[0, 0] == pytest.approx(esperado)
    assert any("derivado" in w for w in result.warnings)


def test_outliers_detecta_negativos() -> None:
    df = pd.DataFrame({"producto": list("abcdefghij"), "unidades": [5, 6, 5, 7, 6, 5, 6, 7, -5, 900]})
    result = ask_rules("¿Hay valores atípicos en unidades?", df)
    assert any("negativo" in w for w in result.warnings)


def test_pregunta_desconocida_sugiere_alternativas(ventas: pd.DataFrame) -> None:
    result = ask_rules("qwerty asdf zxcv", ventas)
    assert "no reconoció" in result.analysis
    assert not result.table.empty


# --------------------------------------------------------------------------- #
# Regresiones: cada una de estas rompía la versión anterior
# --------------------------------------------------------------------------- #


def test_resumen_no_usa_argumento_eliminado(ventas: pd.DataFrame) -> None:
    """`describe(datetime_is_numeric=True)` lanzaba TypeError en pandas >= 2.0."""
    result = ask_rules("Dame un resumen estadístico", ventas)
    assert not result.table.empty


def test_fecha_en_texto_no_rompe() -> None:
    """Una columna llamada 'fecha' pero de tipo texto usaba `.dt` y fallaba."""
    df = pd.DataFrame(
        {
            "fecha": ["2026-03-01", "2026-03-15", "2026-04-02"],
            "producto": ["a", "b", "a"],
            "unidades": [1, 2, 3],
        }
    )
    result = ask_rules("producto más vendido en marzo", df)
    assert not result.table.empty


def test_sin_columnas_numericas_no_lanza(solo_texto: pd.DataFrame) -> None:
    """`select_dtypes(...).columns[0]` daba IndexError sin columnas numéricas."""
    for pregunta in ["tendencia mensual", "correlaciones", "total", "valores atípicos"]:
        result = ask_rules(pregunta, solo_texto)
        assert isinstance(result.table, pd.DataFrame)


def test_columna_unidades_no_es_identificador() -> None:
    """'id' es subcadena de 'unidades': la columna quedaba fuera de las métricas."""
    df = pd.DataFrame({"producto": ["a", "b"], "unidades": [3, 9]})
    result = ask_rules("top por producto", df)
    assert "unidades" in result.table.columns


def test_dataset_de_una_fila(ventas: pd.DataFrame) -> None:
    for pregunta in ["resumen", "tendencia mensual", "top por producto"]:
        assert ask_rules(pregunta, ventas.head(1)) is not None


def test_dataset_vacio() -> None:
    vacio = pd.DataFrame({"a": [], "b": []})
    assert ask_rules("resumen", vacio) is not None


def test_sugerencias_se_derivan_del_dataset(ventas: pd.DataFrame, solo_texto: pd.DataFrame) -> None:
    de_ventas = suggested_questions(ventas)
    assert any("unidades" in s or "producto" in s for s in de_ventas)
    # Un dataset distinto produce sugerencias distintas: no están escritas a mano.
    assert suggested_questions(solo_texto) != de_ventas
