"""Proceso hijo que ejecuta el código validado, aislado del servidor Streamlit.

Se invoca como ``python -m agent.sandbox_worker``. Protocolo:

* **stdin**  : pickle con ``{"df", "code", "max_rows", "max_memory_bytes"}``.
  El pickle lo escribe siempre el proceso padre, nunca el usuario.
* **stdout** : JSON con ``{"ok": bool, "payload": str, "orient": str, ...}``.
  El resultado **no** vuelve en pickle: el código generado podría fabricar un
  objeto malicioso y des-serializarlo en el padre sería ejecutarlo. Viaja como
  JSON, que no puede ejecutar nada.

El hijo hereda un entorno sin secretos y un directorio de trabajo temporal (lo
prepara el padre), de modo que un escape no alcanza ni la API key ni el repo.
"""

from __future__ import annotations

import json
import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd

from agent.code_policy import ALLOWED_BUILTINS, validate_code


def _apply_memory_limit(max_bytes: int) -> bool:
    """Limita la memoria direccionable del hijo. Devuelve si pudo aplicarse.

    Solo existe en POSIX: ``resource`` no está en Windows, donde la contención
    la da el *timeout* del padre (y, en despliegue, ``--memory`` de Docker).
    """
    try:
        import resource
    except ImportError:  # Windows
        return False

    try:
        _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        ceiling = max_bytes if hard == resource.RLIM_INFINITY else min(max_bytes, hard)
        resource.setrlimit(resource.RLIMIT_AS, (ceiling, hard))
        return True
    except (ValueError, OSError):  # pragma: no cover - depende del sistema
        return False


def _coerce_to_frame(result: Any) -> pd.DataFrame:
    """Convierte cualquier resultado razonable en un DataFrame."""
    if isinstance(result, pd.DataFrame):
        return result.reset_index() if isinstance(result.index, pd.MultiIndex) else result
    if isinstance(result, pd.Series):
        named = result.rename(result.name or "valor")
        return named.reset_index()
    if isinstance(result, pd.Index):
        return pd.DataFrame({result.name or "valor": list(result)})
    if isinstance(result, np.ndarray):
        if result.ndim <= 1:
            return pd.DataFrame({"valor": result.tolist()})
        return pd.DataFrame(result)
    if isinstance(result, dict):
        try:
            frame = pd.DataFrame(result)
            return frame if not frame.empty else pd.DataFrame([result])
        except Exception:
            return pd.DataFrame([result])
    if isinstance(result, (list, tuple, set)):
        values = list(result)
        if not values:
            return pd.DataFrame()
        if isinstance(values[0], dict):
            return pd.DataFrame(values)
        return pd.DataFrame({"valor": values})
    if isinstance(result, (np.generic,)):
        return pd.DataFrame({"valor": [result.item()]})
    return pd.DataFrame({"valor": [result]})


def _serialize(frame: pd.DataFrame) -> tuple[str, str]:
    """Serializa a JSON. Devuelve ``(payload, orient)``.

    ``orient='table'`` conserva los dtypes; si falla (índices o columnas raras)
    se cae a ``split``, que siempre funciona aunque pierda algún tipo.
    """
    flat = frame.copy()
    flat.columns = [str(c) for c in flat.columns]
    if flat.columns.duplicated().any():
        flat.columns = pd.io.common.dedup_names(list(flat.columns), is_potential_multiindex=False)
    try:
        return flat.to_json(orient="table", index=False, date_format="iso"), "table"
    except Exception:
        return flat.to_json(orient="split", index=False, date_format="iso"), "split"


def main() -> int:
    try:
        # La entrada la serializa SIEMPRE el proceso padre, nunca el usuario.
        # La SALIDA, que sí depende del código generado, viaja como JSON
        # precisamente para no deserializar objetos ni aquí ni en el padre.
        request = pickle.loads(sys.stdin.buffer.read())
        df: pd.DataFrame = request["df"]
        code: str = request["code"]
        max_rows: int = int(request.get("max_rows", 50_000))
        max_memory: int = int(request.get("max_memory_bytes", 0))
    except Exception as exc:  # pragma: no cover - fallo de protocolo
        sys.stdout.write(json.dumps({"ok": False, "error_type": "protocol", "error": str(exc)}))
        return 2

    if max_memory > 0:
        _apply_memory_limit(max_memory)

    try:
        safe_code = validate_code(code)
    except ValueError as exc:
        sys.stdout.write(json.dumps({"ok": False, "error_type": "policy", "error": str(exc)}))
        return 0

    scope: dict[str, Any] = {
        "__builtins__": dict(ALLOWED_BUILTINS),
        "df": df,
        "pd": pd,
        "np": np,
    }

    try:
        exec(safe_code, scope, scope)
    except Exception as exc:
        # MemoryError aparte: el codigo agoto el limite, no es un fallo de datos.
        kind = "memory" if isinstance(exc, MemoryError) else "runtime"
        sys.stdout.write(
            json.dumps({"ok": False, "error_type": kind, "error": f"{type(exc).__name__}: {exc}"})
        )
        return 0

    if "result_df" not in scope or scope["result_df"] is None:
        sys.stdout.write(
            json.dumps({"ok": False, "error_type": "runtime", "error": "el código no creó `result_df`"})
        )
        return 0

    try:
        frame = _coerce_to_frame(scope["result_df"])
        truncated = len(frame) > max_rows
        if truncated:
            frame = frame.head(max_rows)
        payload, orient = _serialize(frame)
    except Exception as exc:
        sys.stdout.write(
            json.dumps({"ok": False, "error_type": "serialize", "error": f"{type(exc).__name__}: {exc}"})
        )
        return 0

    sys.stdout.write(json.dumps({"ok": True, "payload": payload, "orient": orient, "truncated": truncated}))
    return 0


if __name__ == "__main__":  # pragma: no cover - punto de entrada del subproceso
    raise SystemExit(main())
