from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def ventas() -> pd.DataFrame:
    """Dataset de ventas mínimo pero representativo (fechas, métrica, dimensiones)."""
    return pd.DataFrame(
        {
            "fecha": pd.to_datetime(
                [
                    "2026-01-05",
                    "2026-01-20",
                    "2026-02-10",
                    "2026-02-18",
                    "2026-03-03",
                    "2026-03-25",
                ]
            ),
            "producto": ["Teclado", "Ratón", "Teclado", "Monitor", "Ratón", "Teclado"],
            "ciudad": ["Madrid", "Madrid", "Barcelona", "Barcelona", "Madrid", "Valencia"],
            "unidades": [10, 5, 20, 2, 30, 15],
            "precio_unitario": [25.0, 12.5, 25.0, 300.0, 12.5, 25.0],
            "vendedor": ["Ana López", "Luis Pérez", "Ana López", "Luis Pérez", "Ana López", "Ana López"],
        }
    )


@pytest.fixture
def con_nulos() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "a": [1.0, None, 3.0, None],
            "b": ["x", "y", None, "z"],
            "constante": [7, 7, 7, 7],
            "vacia": [None, None, None, None],
        }
    )


@pytest.fixture
def solo_texto() -> pd.DataFrame:
    return pd.DataFrame({"categoria": ["a", "b", "a"], "nota": ["p", "q", "r"]})
