"""Carga y saneado de ficheros subidos por el usuario.

Responsabilidades: validar límites antes de gastar memoria, detectar el formato
sin fiarse de la extensión, normalizar nombres de columna y tipar fechas y
números que vienen como texto.
"""

from __future__ import annotations

import io
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, BinaryIO

import pandas as pd

from agent.config import Settings, get_settings
from agent.models import DataError

logger = logging.getLogger(__name__)

#: Firmas de cabecera para detectar el formato real del fichero.
_XLSX_MAGIC = b"PK\x03\x04"  # zip -> xlsx/ods
_XLS_MAGIC = b"\xd0\xcf\x11\xe0"  # OLE2 -> xls

_CSV_SEPARATORS = [",", ";", "\t", "|"]


def normalize_text(value: Any) -> str:
    """Minúsculas, sin acentos y con espacios colapsados. Usado en todo el proyecto."""
    text = str(value if value is not None else "").lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text)


@dataclass
class Dataset:
    """Un DataFrame cargado, con su procedencia y las incidencias detectadas."""

    frame: pd.DataFrame
    name: str
    source_rows: int
    notes: list[str] = field(default_factory=list)

    @property
    def truncated(self) -> bool:
        return self.source_rows > len(self.frame)


def _sniff_format(head: bytes, filename: str) -> str:
    if head.startswith(_XLSX_MAGIC):
        return "xlsx"
    if head.startswith(_XLS_MAGIC):
        return "xls"
    lowered = filename.lower()
    if lowered.endswith((".xlsx", ".xlsm")):
        return "xlsx"
    if lowered.endswith(".xls"):
        return "xls"
    return "csv"


def _detect_separator(sample: str) -> str:
    """Elige el separador cuyo recuento es más consistente entre líneas."""
    lines = [line for line in sample.splitlines() if line.strip()][:20]
    if len(lines) < 2:
        return ","
    best, best_score = ",", -1.0
    for sep in _CSV_SEPARATORS:
        counts = [line.count(sep) for line in lines]
        if counts[0] == 0:
            continue
        consistent = sum(1 for c in counts if c == counts[0])
        score = counts[0] * (consistent / len(counts))
        if score > best_score:
            best, best_score = sep, score
    return best


def _read_csv(raw: bytes) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw.decode(encoding)
            if encoding != "utf-8-sig":
                notes.append(f"El fichero se leyó como `{encoding}`.")
            break
        except UnicodeDecodeError:
            continue
    if text is None:  # pragma: no cover - latin-1 nunca falla
        raise DataError("No se pudo decodificar el CSV.", hint="Guárdalo en UTF-8 y reinténtalo.")

    separator = _detect_separator(text[:64_000])
    if separator != ",":
        notes.append(f"Separador detectado: `{separator}`.")

    try:
        frame = pd.read_csv(io.StringIO(text), sep=separator, skipinitialspace=True)
    except pd.errors.ParserError as exc:
        raise DataError(
            "El CSV tiene filas con un número de columnas inconsistente.",
            hint="Revisa comillas sin cerrar o separadores dentro de los valores.",
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise DataError("El fichero está vacío.") from exc
    return frame, notes


def _read_excel(raw: bytes, engine: str) -> tuple[pd.DataFrame, list[str]]:
    try:
        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, engine=engine)
    except ImportError as exc:
        raise DataError(
            "Falta el motor para leer este Excel.",
            hint="Instala `openpyxl` (.xlsx) o `xlrd` (.xls).",
        ) from exc
    except Exception as exc:
        raise DataError(f"No se pudo leer el Excel: {type(exc).__name__}.") from exc

    if not sheets:
        raise DataError("El Excel no contiene hojas legibles.")

    first_name, frame = next(iter(sheets.items()))
    notes: list[str] = []
    if len(sheets) > 1:
        notes.append(f"El libro tiene {len(sheets)} hojas; se usó la primera (`{first_name}`).")
    return frame, notes


def _dedupe_columns(columns: list[str]) -> tuple[list[str], bool]:
    seen: dict[str, int] = {}
    out: list[str] = []
    changed = False
    for name in columns:
        if name in seen:
            seen[name] += 1
            out.append(f"{name}_{seen[name]}")
            changed = True
        else:
            seen[name] = 0
            out.append(name)
    return out, changed


def _clean_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    original = list(frame.columns)
    cleaned = [re.sub(r"\s+", " ", str(c)).strip() or f"columna_{i}" for i, c in enumerate(original)]
    cleaned, had_dupes = _dedupe_columns(cleaned)
    if had_dupes:
        notes.append("Había columnas con el mismo nombre; se renombraron con sufijo numérico.")
    if cleaned != [str(c) for c in original]:
        frame = frame.copy()
        frame.columns = cleaned
    return frame, notes


def _looks_like_dates(column_name: str) -> bool:
    normalized = normalize_text(column_name)
    tokens = {"fecha", "date", "datetime", "timestamp", "dia", "day", "periodo", "mes", "month"}
    return normalized in tokens or any(token in normalized for token in ("fecha", "date"))


def _coerce_types(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Convierte a fecha y a número las columnas de texto que claramente lo son."""
    out = frame.copy()
    notes: list[str] = []
    converted_dates: list[str] = []
    converted_numbers: list[str] = []

    for column in out.columns:
        series = out[column]
        if not pd.api.types.is_object_dtype(series):
            continue
        non_null = series.dropna()
        if non_null.empty:
            continue

        if _looks_like_dates(column):
            parsed = pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=False)
            if parsed.notna().mean() >= 0.8:
                out[column] = parsed
                converted_dates.append(str(column))
                continue

        # Números guardados como texto ("1.234,50", "  12 ").
        as_text = non_null.astype(str).str.strip()
        candidate = as_text.str.replace(r"[^\d,.\-+eE]", "", regex=True)
        candidate = candidate.str.replace(r"\.(?=\d{3}\b)", "", regex=True).str.replace(",", ".")
        numeric = pd.to_numeric(candidate, errors="coerce")
        if numeric.notna().mean() >= 0.95 and as_text.str.contains(r"\d").mean() >= 0.95:
            out[column] = pd.to_numeric(
                series.astype(str)
                .str.replace(r"[^\d,.\-+eE]", "", regex=True)
                .str.replace(r"\.(?=\d{3}\b)", "", regex=True)
                .str.replace(",", "."),
                errors="coerce",
            )
            converted_numbers.append(str(column))

    if converted_dates:
        notes.append(f"Interpretadas como fecha: {', '.join(converted_dates)}.")
    if converted_numbers:
        notes.append(f"Interpretadas como número: {', '.join(converted_numbers)}.")
    return out, notes


def load_dataframe(raw: bytes, filename: str, settings: Settings | None = None) -> Dataset:
    """Convierte los bytes de un fichero subido en un :class:`Dataset` validado."""
    settings = settings or get_settings()

    if not raw:
        raise DataError("El fichero está vacío.")
    if len(raw) > settings.max_upload_bytes:
        size_mb = len(raw) / (1024 * 1024)
        raise DataError(
            f"Archivo de {size_mb:.1f} MB: supera el máximo de {settings.max_upload_mb} MB.",
            hint="Filtra el dataset o sube MAX_UPLOAD_MB en el `.env`.",
        )

    file_format = _sniff_format(raw[:8], filename)
    if file_format == "csv":
        frame, notes = _read_csv(raw)
    else:
        frame, notes = _read_excel(raw, engine="openpyxl" if file_format == "xlsx" else "xlrd")

    if frame.empty and not len(frame.columns):
        raise DataError("El fichero no contiene datos tabulares.")
    if len(frame.columns) > settings.max_columns:
        raise DataError(
            f"El dataset tiene {len(frame.columns)} columnas (máximo {settings.max_columns}).",
            hint="Selecciona antes las columnas relevantes.",
        )

    source_rows = len(frame)
    if source_rows > settings.max_rows:
        frame = frame.head(settings.max_rows)
        notes.append(
            f"Dataset recortado a {settings.max_rows:,} filas de {source_rows:,} para proteger la memoria."
        )

    frame, column_notes = _clean_columns(frame)
    frame, type_notes = _coerce_types(frame)

    return Dataset(
        frame=frame.reset_index(drop=True),
        name=filename,
        source_rows=source_rows,
        notes=notes + column_notes + type_notes,
    )


def read_upload(uploaded_file: BinaryIO, settings: Settings | None = None) -> Dataset:
    """Adaptador para el ``UploadedFile`` de Streamlit."""
    name = getattr(uploaded_file, "name", "dataset")
    uploaded_file.seek(0)
    return load_dataframe(uploaded_file.read(), name, settings)
