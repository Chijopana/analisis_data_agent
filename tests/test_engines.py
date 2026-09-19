"""Pruebas de la orquestación: caché, dispatch y degradación ante fallos."""

from __future__ import annotations

import pandas as pd
import pytest

from agent.engines import ResultCache, cache_key, dataset_fingerprint, run_analysis
from agent.models import AgentError, AnalysisResult, ChartSpec, ConfigurationError
from agent.profiling import profile


def test_cache_lru_respeta_el_limite() -> None:
    cache = ResultCache(max_entries=2)
    for i in range(3):
        cache.put(f"k{i}", AnalysisResult(analysis=str(i), table=pd.DataFrame()))
    assert len(cache) == 2
    assert cache.get("k0") is None  # el más antiguo se expulsa
    assert cache.get("k2") is not None


def test_cache_marca_los_aciertos(ventas: pd.DataFrame) -> None:
    cache = ResultCache(max_entries=8)
    primera = run_analysis("¿Cuántos nulos hay?", ventas, "rules", cache=cache)
    segunda = run_analysis("¿Cuántos nulos hay?", ventas, "rules", cache=cache)
    assert not primera.cached
    assert segunda.cached


def test_la_huella_cambia_con_los_datos(ventas: pd.DataFrame) -> None:
    otro = ventas.copy()
    otro.loc[0, "unidades"] = 999
    assert dataset_fingerprint(ventas) != dataset_fingerprint(otro)


def test_la_huella_es_estable(ventas: pd.DataFrame) -> None:
    assert dataset_fingerprint(ventas) == dataset_fingerprint(ventas.copy())


def test_la_clave_de_cache_ignora_mayusculas_y_acentos(ventas: pd.DataFrame) -> None:
    a = cache_key("rules", "¿Cuántos NULOS hay?", ventas)
    b = cache_key("rules", "cuantos nulos hay?", ventas)
    assert a == b


def test_pregunta_vacia_es_error(ventas: pd.DataFrame) -> None:
    with pytest.raises(AgentError):
        run_analysis("   ", ventas, "rules")


def test_motor_desconocido_cae_a_reglas(ventas: pd.DataFrame) -> None:
    result = run_analysis("¿Cuántos nulos hay?", ventas, "inexistente")
    assert "reglas" in result.engine.lower()


def test_fallo_del_llm_degrada_al_motor_local(ventas: pd.DataFrame, monkeypatch) -> None:
    """Si el proveedor falla, el usuario recibe una respuesta local y un aviso claro."""

    def falla(*args, **kwargs):
        raise ConfigurationError("Falta la API key.")

    monkeypatch.setattr("agent.engines.ask_model", falla)
    result = run_analysis("¿Cuántos nulos hay?", ventas, "openai")

    assert not result.table.empty
    assert result.warnings and "no pudo responder" in result.warnings[0]


def test_el_resultado_lleva_tiempo_medido(ventas: pd.DataFrame) -> None:
    assert run_analysis("¿Cuántos nulos hay?", ventas, "rules").elapsed_ms >= 0


def test_valor_unico_se_marca_como_kpi() -> None:
    result = AnalysisResult(analysis="", table=pd.DataFrame({"total": [42]}))
    assert result.is_single_value

    multiple = AnalysisResult(analysis="", table=pd.DataFrame({"a": [1, 2]}))
    assert not multiple.is_single_value


# --------------------------------------------------------------------------- #
# Perfilado de calidad
# --------------------------------------------------------------------------- #


def test_perfil_detecta_problemas(con_nulos: pd.DataFrame) -> None:
    report = profile(con_nulos)
    texto = " ".join(report.issues)
    assert "sin ningún valor" in texto
    assert "único valor" in texto


def test_puntuacion_en_rango(ventas: pd.DataFrame, con_nulos: pd.DataFrame) -> None:
    assert 0 <= profile(con_nulos).score <= 100
    assert profile(ventas).score > profile(con_nulos).score


def test_perfil_cuenta_duplicados() -> None:
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    assert profile(df).duplicate_rows == 1


def test_perfil_de_dataset_vacio_no_rompe() -> None:
    assert profile(pd.DataFrame()).score == 0


def test_chart_spec_serializa_ida_y_vuelta() -> None:
    spec = ChartSpec(type="hbar", x="a", y="b", title="t")
    assert ChartSpec.from_raw(spec.as_dict()) == spec


# --------------------------------------------------------------------------- #
# Regresiones de datasets degenerados
# --------------------------------------------------------------------------- #


def test_perfil_de_fichero_solo_cabecera_no_lanza() -> None:
    """0 filas hacía NaN la media de nulos y `round(NaN)` tumbaba toda la app."""
    report = profile(pd.DataFrame({"a": [], "b": []}))
    assert report.score == 0
    assert report.row_count == 0
    assert any("ninguna fila" in issue for issue in report.issues)


def test_pct_nulos_nunca_es_nan() -> None:
    report = profile(pd.DataFrame({"a": [], "b": []}))
    assert not report.per_column["pct_nulos"].isna().any()


def test_puntuacion_siempre_es_entero_en_rango() -> None:
    casos = [
        pd.DataFrame(),
        pd.DataFrame({"a": []}),
        pd.DataFrame({"a": [None, None]}),
        pd.DataFrame({"a": [1, 1, 1]}),
    ]
    for df in casos:
        score = profile(df).score
        assert isinstance(score, int) and 0 <= score <= 100
