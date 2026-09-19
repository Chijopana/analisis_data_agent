"""Exportación de resultados a CSV y Excel, con saneado anti-inyección.

**Por qué importa**: un CSV descargado se abre casi siempre en Excel o Sheets.
Si una celda empieza por ``=``, ``+``, ``-``, ``@`` o un carácter de control, la
hoja la interpreta como **fórmula**. Un dataset malicioso puede así ejecutar
``=cmd|'/c calc'!A1`` en la máquina de quien abra la descarga (CSV injection,
OWASP). El código anterior hacía ``df.to_csv(...)`` directo.
"""

from __future__ import annotations

import io
import re

import pandas as pd

#: Caracteres que convierten una celda en fórmula al abrirla en una hoja de cálculo.
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def sanitize_cell(value: object) -> object:
    """Neutraliza una celda de texto que una hoja de cálculo leería como fórmula."""
    if not isinstance(value, str):
        return value
    cleaned = _CONTROL_CHARS.sub("", value)
    if cleaned.startswith(_FORMULA_PREFIXES):
        return "'" + cleaned
    return cleaned


def sanitize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Copia de ``df`` con todas las celdas y cabeceras de texto saneadas."""
    if df.empty:
        return df
    out = df.copy()
    for column in out.columns:
        if pd.api.types.is_object_dtype(out[column]) or pd.api.types.is_string_dtype(out[column]):
            out[column] = out[column].map(sanitize_cell)
    out.columns = [sanitize_cell(str(c)) for c in out.columns]
    return out


def to_csv_bytes(df: pd.DataFrame, *, sanitize: bool = True) -> bytes:
    """CSV en UTF-8 con BOM: Excel en Windows respeta así los acentos."""
    frame = sanitize_frame(df) if sanitize else df
    return frame.to_csv(index=False).encode("utf-8-sig")


def to_excel_bytes(df: pd.DataFrame, *, sheet_name: str = "resultado", sanitize: bool = True) -> bytes:
    """XLSX en memoria, con las columnas ajustadas al contenido."""
    frame = sanitize_frame(df) if sanitize else df
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name=sheet_name[:31] or "resultado")
        worksheet = writer.sheets[sheet_name[:31] or "resultado"]
        for index, column in enumerate(frame.columns, start=1):
            longest = max(
                [len(str(column))] + [len(str(v)) for v in frame[column].head(200).tolist()] or [10]
            )
            worksheet.column_dimensions[worksheet.cell(row=1, column=index).column_letter].width = min(
                50, max(10, longest + 2)
            )
    return buffer.getvalue()


def safe_filename(stem: str, suffix: str) -> str:
    """Nombre de fichero sin caracteres de ruta ni sorpresas."""
    cleaned = re.sub(r"[^\w\-. ]", "_", stem).strip().strip(".") or "resultado"
    return f"{cleaned[:60]}{suffix}"
