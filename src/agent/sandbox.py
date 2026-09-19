"""Ejecución del código generado por el LLM, con defensa en profundidad.

Tres capas:

1. **Validación estática** (:mod:`agent.code_policy`): allowlist de nombres y
   atributos derivada de la API pública de pandas/numpy.
2. **Aislamiento de proceso**: el código corre en un subproceso propio, con
   *timeout* duro, entorno sin secretos y directorio de trabajo temporal. Un
   bucle infinito o un consumo desbocado matan al hijo, no al servidor.
3. **Frontera de datos**: el resultado vuelve como JSON, nunca como pickle, para
   que el proceso padre no des-serialice objetos influidos por el modelo.

.. warning::
   Esto **no** es un sandbox del sistema operativo: el hijo sigue siendo un
   proceso del mismo usuario y podría abrir red o ficheros si la capa 1 fallara.
   Para exposición pública o multiusuario, despliega en contenedor con red
   deshabilitada, sistema de ficheros de solo lectura y usuario sin privilegios
   (ver ``Dockerfile``).
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agent.code_policy import ALLOWED_BUILTINS, CodePolicyError, validate_code
from agent.config import Settings, get_settings
from agent.models import CodeSafetyError, DataError, SandboxTimeout

logger = logging.getLogger(__name__)

_SRC_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ExecutionResult:
    table: pd.DataFrame
    truncated: bool = False
    isolated: bool = True


def _child_env(settings: Settings) -> dict[str, str]:
    """Entorno mínimo para el hijo: sin secretos y sin heredar configuración rara."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(settings.secret_env_prefixes)
    }
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Evita que numpy/BLAS levanten decenas de hilos para un cálculo efímero.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = "2"
    return env


def _deserialize(payload: str, orient: str) -> pd.DataFrame:
    frame = pd.read_json(StringIO(payload), orient=orient)
    if orient == "table" and frame.index.name is None and isinstance(frame.index, pd.RangeIndex):
        return frame.reset_index(drop=True)
    return frame.reset_index(drop=True)


def _run_isolated(df: pd.DataFrame, code: str, settings: Settings) -> ExecutionResult:
    request = pickle.dumps(
        {
            "df": df,
            "code": code,
            "max_rows": settings.sandbox_max_result_rows,
            "max_memory_bytes": settings.sandbox_memory_mb * 1024 * 1024,
        },
        protocol=pickle.HIGHEST_PROTOCOL,
    )

    # ``-I`` aísla el intérprete (ignora PYTHONPATH, site del usuario y variables
    # de entorno), así que la ruta del paquete se inyecta explícitamente.
    bootstrap = (
        "import sys;"
        f"sys.path.insert(0, {str(_SRC_DIR)!r});"
        "from agent.sandbox_worker import main;"
        "raise SystemExit(main())"
    )

    with tempfile.TemporaryDirectory(prefix="agent-sandbox-") as workdir:
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-c", bootstrap],
                input=request,
                capture_output=True,
                timeout=settings.sandbox_timeout_s,
                cwd=workdir,
                env=_child_env(settings),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SandboxTimeout(
                f"El análisis tardó más de {settings.sandbox_timeout_s}s y se canceló.",
                hint="Pide una consulta más acotada o sube SANDBOX_TIMEOUT_S.",
            ) from exc
        except (OSError, ValueError) as exc:  # pragma: no cover - entorno sin subprocesos
            logger.warning("No se pudo lanzar el sandbox aislado: %s", exc)
            return _run_in_process(df, code, settings)

    stdout = completed.stdout.decode("utf-8", errors="replace").strip()
    if not stdout:
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        logger.error("Sandbox sin salida (rc=%s): %s", completed.returncode, stderr[:500])
        raise DataError(
            "El análisis generado terminó de forma inesperada.",
            hint="Reformula la pregunta o activa los detalles técnicos para ver el código.",
        )

    try:
        response = json.loads(stdout)
    except json.JSONDecodeError as exc:  # pragma: no cover - salida corrupta
        raise DataError("Respuesta ilegible del proceso de análisis.") from exc

    if not response.get("ok"):
        _raise_for_error(response)

    frame = _deserialize(response["payload"], response.get("orient", "table"))
    return ExecutionResult(table=frame, truncated=bool(response.get("truncated")), isolated=True)


def _raise_for_error(response: dict[str, Any]) -> None:
    error_type = response.get("error_type", "runtime")
    message = str(response.get("error", "error desconocido"))
    if error_type == "memory":
        raise DataError(
            "El análisis generado agotó la memoria permitida y se canceló.",
            hint="Acota la consulta o sube `SANDBOX_MEMORY_MB`.",
        )
    if error_type == "policy":
        raise CodeSafetyError(
            f"Código bloqueado por seguridad: {message}.",
            hint="El modelo intentó una operación fuera de la política permitida.",
        )
    raise DataError(
        f"No se pudo completar el análisis generado: {message}",
        hint="Prueba a reformular la pregunta.",
    )


def _run_in_process(df: pd.DataFrame, code: str, settings: Settings) -> ExecutionResult:
    """Ejecución sin aislamiento. Solo como respaldo: sin timeout efectivo."""
    from agent.sandbox_worker import _coerce_to_frame

    safe_code = validate_code(code)
    scope: dict[str, Any] = {
        "__builtins__": dict(ALLOWED_BUILTINS),
        "df": df.copy(),
        "pd": pd,
        "np": np,
    }
    try:
        exec(safe_code, scope, scope)
    except Exception as exc:
        raise DataError(f"No se pudo ejecutar el análisis generado: {type(exc).__name__}") from exc

    if scope.get("result_df") is None:
        raise DataError("El código generado no creó `result_df`.")

    frame = _coerce_to_frame(scope["result_df"])
    truncated = len(frame) > settings.sandbox_max_result_rows
    return ExecutionResult(
        table=frame.head(settings.sandbox_max_result_rows),
        truncated=truncated,
        isolated=False,
    )


def execute_generated_code(df: pd.DataFrame, code: str, settings: Settings | None = None) -> ExecutionResult:
    """Valida y ejecuta ``code`` sobre ``df``, devolviendo la tabla resultante."""
    settings = settings or get_settings()

    try:
        validated = validate_code(code)
    except CodePolicyError as exc:
        raise CodeSafetyError(
            f"Código bloqueado por seguridad: {exc}.",
            hint="El modelo intentó una operación fuera de la política permitida.",
        ) from exc

    if settings.sandbox_isolated:
        return _run_isolated(df, validated, settings)
    return _run_in_process(df, validated, settings)
