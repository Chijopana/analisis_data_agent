"""Pruebas de la ejecución aislada: contención real, no solo validación estática."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pytest

from agent.config import Settings
from agent.models import CodeSafetyError, DataError, SandboxTimeout
from agent.sandbox import execute_generated_code


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(sandbox_timeout_s=10, sandbox_max_result_rows=100, sandbox_isolated=True)


def test_runs_legitimate_code(ventas: pd.DataFrame, settings: Settings) -> None:
    code = (
        "result_df = df.groupby('producto', as_index=False)['unidades'].sum()"
        ".sort_values('unidades', ascending=False)"
    )
    result = execute_generated_code(ventas, code, settings)

    assert result.isolated
    assert list(result.table.columns) == ["producto", "unidades"]
    assert result.table.iloc[0]["producto"] == "Teclado"
    assert result.table.iloc[0]["unidades"] == 45


def test_scalar_result_becomes_single_cell(ventas: pd.DataFrame, settings: Settings) -> None:
    result = execute_generated_code(ventas, "result_df = df['unidades'].sum()", settings)
    assert result.table.shape == (1, 1)
    assert result.table.iloc[0, 0] == 82


def test_series_result_is_tabulated(ventas: pd.DataFrame, settings: Settings) -> None:
    result = execute_generated_code(ventas, "result_df = df['producto'].value_counts()", settings)
    assert len(result.table) == 3


def test_dtypes_survive_the_json_round_trip(ventas: pd.DataFrame, settings: Settings) -> None:
    result = execute_generated_code(ventas, "result_df = df.head(3)", settings)
    assert pd.api.types.is_numeric_dtype(result.table["unidades"])
    assert pd.api.types.is_datetime64_any_dtype(result.table["fecha"])


def test_blocked_code_raises_before_execution(ventas: pd.DataFrame, settings: Settings) -> None:
    with pytest.raises(CodeSafetyError):
        execute_generated_code(ventas, "result_df = pd.read_pickle('x.pkl')", settings)


def test_file_write_is_impossible(ventas: pd.DataFrame, settings: Settings, tmp_path: Path) -> None:
    target = tmp_path / "fuga.csv"
    with pytest.raises(CodeSafetyError):
        execute_generated_code(ventas, f"df.to_csv(r'{target}')\nresult_df = df", settings)
    assert not target.exists()


def test_infinite_loop_is_killed_by_timeout(ventas: pd.DataFrame) -> None:
    """Un bucle desbocado debe matar al hijo, no colgar el servidor."""
    fast = Settings(sandbox_timeout_s=3, sandbox_isolated=True)
    started = time.perf_counter()

    with pytest.raises(SandboxTimeout):
        execute_generated_code(
            ventas,
            "total = 0\nfor i in range(10**12):\n    total = total + i\nresult_df = pd.DataFrame({'t': [total]})",
            fast,
        )

    elapsed = time.perf_counter() - started
    assert elapsed < 20, "el timeout no cortó la ejecución"


def test_runtime_error_is_reported_as_data_error(ventas: pd.DataFrame, settings: Settings) -> None:
    with pytest.raises(DataError):
        execute_generated_code(ventas, "result_df = df['columna_inexistente']", settings)


def test_results_are_truncated_to_the_limit(ventas: pd.DataFrame) -> None:
    limited = Settings(sandbox_max_result_rows=3, sandbox_isolated=True, sandbox_timeout_s=10)
    result = execute_generated_code(ventas, "result_df = df", limited)
    assert len(result.table) == 3
    assert result.truncated


def test_child_process_has_no_api_key(ventas: pd.DataFrame, settings: Settings, monkeypatch) -> None:
    """El subproceso no debe poder leer la clave aunque escapara la capa estática."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secreto-no-debe-salir")
    # El código no puede leer el entorno (no hay `os`), pero comprobamos que el
    # entorno construido para el hijo tampoco la contiene.
    from agent.sandbox import _child_env

    assert "OPENAI_API_KEY" not in _child_env(settings)


def test_in_process_fallback_still_validates(ventas: pd.DataFrame) -> None:
    unsafe = Settings(sandbox_isolated=False)
    with pytest.raises(CodeSafetyError):
        execute_generated_code(ventas, "import os\nresult_df = df", unsafe)

    result = execute_generated_code(ventas, "result_df = df.head(2)", unsafe)
    assert not result.isolated
    assert len(result.table) == 2
