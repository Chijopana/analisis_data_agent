"""Pruebas de carga, exportación, redacción y gráficos."""

from __future__ import annotations

import pandas as pd
import pytest

from agent.charts import build_chart, infer_chart_spec
from agent.config import Settings
from agent.export import safe_filename, sanitize_cell, sanitize_frame, to_csv_bytes, to_excel_bytes
from agent.loader import load_dataframe, normalize_text
from agent.models import ChartSpec, DataError
from agent.redaction import mask_text, redact_sample

# --------------------------------------------------------------------------- #
# Carga
# --------------------------------------------------------------------------- #


def test_carga_csv_basico() -> None:
    raw = "producto,unidades\nTeclado,10\nRatón,5\n".encode()
    dataset = load_dataframe(raw, "ventas.csv")
    assert dataset.frame.shape == (2, 2)
    assert dataset.frame["unidades"].sum() == 15


def test_detecta_separador_punto_y_coma() -> None:
    raw = "producto;unidades\nTeclado;10\nRatón;5\n".encode()
    dataset = load_dataframe(raw, "ventas.csv")
    assert list(dataset.frame.columns) == ["producto", "unidades"]
    assert any("Separador" in nota for nota in dataset.notes)


def test_soporta_latin1() -> None:
    raw = "producto,ciudad\nTeclado,Málaga\n".encode("latin-1")
    dataset = load_dataframe(raw, "ventas.csv")
    assert "Málaga" in dataset.frame["ciudad"].tolist()


def test_convierte_fechas_y_numeros_en_texto() -> None:
    raw = b"fecha,importe\n2026-01-05,1.234\n2026-02-09,987\n"
    dataset = load_dataframe(raw, "v.csv")
    assert pd.api.types.is_datetime64_any_dtype(dataset.frame["fecha"])
    assert pd.api.types.is_numeric_dtype(dataset.frame["importe"])


def test_renombra_columnas_duplicadas() -> None:
    raw = b"a,a,b\n1,2,3\n"
    dataset = load_dataframe(raw, "v.csv")
    assert len(set(dataset.frame.columns)) == 3


def test_rechaza_ficheros_grandes() -> None:
    settings = Settings(max_upload_mb=1)
    raw = b"a,b\n" + b"1,2\n" * 400_000
    with pytest.raises(DataError, match="supera el máximo"):
        load_dataframe(raw, "grande.csv", settings)


def test_recorta_filas_por_encima_del_limite() -> None:
    settings = Settings(max_rows=100)
    raw = ("a\n" + "1\n" * 500).encode()
    dataset = load_dataframe(raw, "v.csv", settings)
    assert len(dataset.frame) == 100
    assert dataset.truncated


def test_fichero_vacio() -> None:
    with pytest.raises(DataError):
        load_dataframe(b"", "vacio.csv")


def test_normalize_text_quita_acentos() -> None:
    assert normalize_text("  Más   VENDIDO ") == "mas vendido"


# --------------------------------------------------------------------------- #
# Exportación: inyección de fórmulas (CSV injection)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "peligroso",
    ["=cmd|'/c calc'!A1", "+1+1", "-2+3", "@SUM(A1)", "\t=1+1", "\r=1+1"],
)
def test_neutraliza_formulas(peligroso: str) -> None:
    assert str(sanitize_cell(peligroso)).startswith("'")


def test_no_toca_texto_normal() -> None:
    assert sanitize_cell("Teclado mecánico") == "Teclado mecánico"
    assert sanitize_cell(42) == 42


def test_csv_exportado_esta_saneado() -> None:
    df = pd.DataFrame({"producto": ['=HYPERLINK("http://evil")'], "n": [1]})
    contenido = to_csv_bytes(df).decode("utf-8-sig")
    # pandas entrecomilla la celda porque contiene comillas; lo que importa es que
    # el apóstrofo protector precede al '=' y la línea no empieza por '='.
    assert "'=HYPERLINK" in contenido
    assert not contenido.splitlines()[1].startswith("=")


def test_excel_exportado_esta_saneado() -> None:
    df = pd.DataFrame({"a": ["=1+1"], "b": [2]})
    assert to_excel_bytes(df)[:2] == b"PK"  # es un zip/xlsx válido
    assert sanitize_frame(df)["a"].iloc[0] == "'=1+1"


def test_nombre_de_fichero_seguro() -> None:
    nombre = safe_filename("../../etc/passwd", ".csv")
    assert "/" not in nombre and "\\" not in nombre
    assert not nombre.startswith(".")
    assert nombre.endswith(".csv")


# --------------------------------------------------------------------------- #
# Redacción de datos personales
# --------------------------------------------------------------------------- #


def test_enmascara_email_y_telefono() -> None:
    texto = "Contacta a juan@example.com o al +34 600 123 456"
    enmascarado = mask_text(texto)
    assert "juan@example.com" not in enmascarado
    assert "600 123 456" not in enmascarado


def test_columna_sensible_se_oculta_entera() -> None:
    df = pd.DataFrame({"email": ["a@b.com"], "producto": ["Teclado"], "unidades": [3]})
    redactado = redact_sample(df)
    assert redactado["email"].iloc[0] == "[redactado]"
    assert redactado["producto"].iloc[0] == "Teclado"  # no se toca lo que no es PII


def test_nombres_se_seudonimizan_conservando_cardinalidad() -> None:
    df = pd.DataFrame({"vendedor": ["Ana López", "Luis Pérez", "Ana López"]})
    redactado = redact_sample(df)
    assert "Ana López" not in redactado["vendedor"].tolist()
    assert redactado["vendedor"].nunique() == 2  # sigue habiendo dos personas


def test_redaccion_desactivable() -> None:
    df = pd.DataFrame({"email": ["a@b.com"]})
    assert redact_sample(df, enabled=False)["email"].iloc[0] == "a@b.com"


# --------------------------------------------------------------------------- #
# Gráficos
# --------------------------------------------------------------------------- #


def test_valor_unico_no_genera_grafico() -> None:
    """Un número suelto es un KPI: un gráfico de una sola barra es un anti-patrón."""
    assert infer_chart_spec(pd.DataFrame({"total": [42]})).type == "none"


def test_categoria_mas_metrica_da_barras() -> None:
    df = pd.DataFrame({"producto": ["a", "b", "c"], "unidades": [3, 2, 1]})
    assert infer_chart_spec(df).type in {"bar", "hbar"}


def test_fecha_mas_metrica_da_linea() -> None:
    df = pd.DataFrame({"fecha": pd.to_datetime(["2026-01-01", "2026-02-01"]), "unidades": [3, 5]})
    assert infer_chart_spec(df).type == "line"


def test_agrupa_la_cola_en_otros() -> None:
    df = pd.DataFrame({"producto": [f"p{i}" for i in range(30)], "unidades": range(30, 0, -1)})
    figura = build_chart(df, ChartSpec(type="hbar", x="producto", y="unidades", title="t"))
    assert figura is not None
    assert len(figura.data[0].y) <= 8  # nunca más de 8 categorías


def test_spec_invalida_devuelve_none() -> None:
    df = pd.DataFrame({"a": [1, 2]})
    assert build_chart(df, ChartSpec(type="bar", x="inexistente", y="a")) is None
    assert build_chart(df, ChartSpec(type="bar", x="a", y="inexistente")) is None


def test_eje_y_no_numerico_devuelve_none() -> None:
    df = pd.DataFrame({"a": ["x", "y"], "b": ["p", "q"]})
    assert build_chart(df, ChartSpec(type="bar", x="a", y="b")) is None


@pytest.mark.parametrize("tipo", ["bar", "hbar", "line", "area", "scatter", "pie", "hist", "box"])
def test_todos_los_tipos_se_construyen(tipo: str) -> None:
    df = pd.DataFrame({"cat": ["a", "b", "c"], "valor": [3.0, 2.0, 1.0]})
    x = "valor" if tipo in {"hist", "box"} else "cat"
    y = "" if tipo in {"hist", "box"} else "valor"
    assert build_chart(df, ChartSpec(type=tipo, x=x, y=y, title="t")) is not None


@pytest.mark.parametrize("dark", [False, True])
def test_los_dos_temas_pintan_fondo_explicito(dark: bool) -> None:
    df = pd.DataFrame({"cat": ["a", "b"], "valor": [1.0, 2.0]})
    figura = build_chart(df, ChartSpec(type="bar", x="cat", y="valor"), dark_mode=dark)
    assert figura is not None
    assert figura.layout.paper_bgcolor is not None


def test_chart_spec_normaliza_basura_del_modelo() -> None:
    assert ChartSpec.from_raw({"type": "PASTEL_3D"}).type == "none"
    assert ChartSpec.from_raw("no es un dict").type == "none"
    assert ChartSpec.from_raw(None).type == "none"
    assert ChartSpec.from_raw({"type": "bar", "x": "a", "y": "b"}).type == "bar"
