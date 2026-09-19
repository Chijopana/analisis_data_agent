"""Redacción de datos personales antes de enviarlos a un modelo externo.

La versión anterior mandaba ``df.head(8).to_dict()`` tal cual a la API de OpenAI:
nombres de clientes, correos y cualquier identificador salían del equipo sin que
el usuario lo supiera. Aquí el envío de muestras es configurable y, cuando está
activo, pasa primero por estas máscaras.
"""

from __future__ import annotations

import re
from typing import Any, Final

import pandas as pd

from agent.loader import normalize_text

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)")
_LONG_DIGITS = re.compile(r"(?<!\d)\d{8,}(?!\d)")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
_SPANISH_ID = re.compile(r"\b\d{7,8}[-\s]?[A-HJ-NP-TV-Z]\b", re.IGNORECASE)

#: Columnas cuyo contenido se enmascara entero por su nombre.
_SENSITIVE_COLUMN_HINTS: Final[tuple[str, ...]] = (
    "email",
    "correo",
    "mail",
    "telefono",
    "phone",
    "movil",
    "celular",
    "dni",
    "nif",
    "nie",
    "pasaporte",
    "passport",
    "ssn",
    "iban",
    "cuenta",
    "tarjeta",
    "card",
    "direccion",
    "address",
    "cp",
    "zip",
    "password",
    "token",
    "secret",
    "api_key",
)

#: Columnas que suelen contener nombres de persona.
_NAME_COLUMN_HINTS: Final[tuple[str, ...]] = (
    "nombre",
    "name",
    "cliente",
    "customer",
    "vendedor",
    "usuario",
    "user",
    "empleado",
    "contacto",
    "apellido",
)

_MASK = "[redactado]"


def is_sensitive_column(column: str) -> bool:
    normalized = normalize_text(column)
    return any(hint in normalized for hint in _SENSITIVE_COLUMN_HINTS)


def is_person_column(column: str) -> bool:
    normalized = normalize_text(column)
    return any(hint in normalized for hint in _NAME_COLUMN_HINTS)


def mask_text(value: str) -> str:
    """Enmascara patrones de PII dentro de una cadena libre."""
    masked = _EMAIL.sub(_MASK, value)
    masked = _IBAN.sub(_MASK, masked)
    masked = _SPANISH_ID.sub(_MASK, masked)
    masked = _PHONE.sub(_MASK, masked)
    return _LONG_DIGITS.sub(_MASK, masked)


def _pseudonymize(series: pd.Series, prefix: str) -> pd.Series:
    """Sustituye cada valor por un alias estable dentro de la muestra.

    Mantiene la *cardinalidad* (el modelo ve que hay 3 clientes distintos) sin
    revelar la identidad.
    """
    codes = {value: f"{prefix}_{index + 1}" for index, value in enumerate(series.dropna().unique())}
    return series.map(lambda v: codes.get(v, v) if pd.notna(v) else v)


def redact_sample(sample: pd.DataFrame, *, enabled: bool = True) -> pd.DataFrame:
    """Devuelve una copia de ``sample`` apta para enviar a un modelo externo."""
    if not enabled or sample.empty:
        return sample

    out = sample.copy()
    for column in out.columns:
        name = str(column)
        if is_sensitive_column(name):
            out[column] = _MASK
            continue
        if is_person_column(name) and pd.api.types.is_object_dtype(out[column]):
            out[column] = _pseudonymize(out[column], "persona")
            continue
        if pd.api.types.is_object_dtype(out[column]):
            out[column] = out[column].map(lambda v: mask_text(str(v)) if pd.notna(v) else v)
    return out


def redacted_columns(columns: list[str]) -> dict[str, str]:
    """Mapa columna -> tratamiento, para poder enseñárselo al usuario en la UI."""
    report: dict[str, str] = {}
    for column in columns:
        name = str(column)
        if is_sensitive_column(name):
            report[name] = "oculta"
        elif is_person_column(name):
            report[name] = "seudonimizada"
    return report


def describe_payload(payload: dict[str, Any]) -> str:
    """Resumen legible de lo que se enviará al modelo (para la UI de privacidad)."""
    sample = payload.get("muestra") or []
    return (
        f"{len(payload.get('columnas', []))} nombres de columna, "
        f"{payload.get('filas', 0)} como recuento total y "
        f"{len(sample)} filas de muestra."
    )
