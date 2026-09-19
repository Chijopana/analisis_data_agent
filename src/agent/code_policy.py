"""Política de seguridad para el código Python generado por un LLM.

Diseño: **lista de permitidos (allowlist)**, no de prohibidos.

El enfoque anterior era una lista negra de nombres peligrosos; cualquier método no
previsto pasaba. Eso permitía, entre otros, ``pd.read_pickle(url)`` -> ejecución
remota de código, y ``df.to_csv(ruta)`` -> escritura arbitraria de ficheros.

Aquí el conjunto de atributos permitidos se **deriva de la API pública real** de
pandas/numpy y luego se recorta con reglas duras (nada de ``read_*``, nada de
``to_*`` que escriba a disco, nada privado). Un nombre que no esté en el conjunto
se rechaza aunque sea inofensivo: es preferible un falso positivo a una fuga.
"""

from __future__ import annotations

import ast
from typing import Any, Final

import numpy as np
import pandas as pd

MAX_CODE_LINES: Final = 120
MAX_CODE_CHARS: Final = 20_000

#: Nombres de nivel superior que el código puede leer.
ALLOWED_GLOBAL_NAMES: Final[frozenset[str]] = frozenset({"df", "pd", "np", "result_df"})

#: Builtins expuestos al código generado. Sin ``__import__``, ``open``, ``eval``...
ALLOWED_BUILTINS: Final[dict[str, Any]] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}

#: Únicos ``to_*`` permitidos: convierten en memoria, no escriben a disco ni red.
_SAFE_TO_METHODS: Final[frozenset[str]] = frozenset(
    {
        "to_frame",
        "to_series",
        "to_numpy",
        "to_list",
        "tolist",
        "to_dict",
        "to_datetime",
        "to_numeric",
        "to_timedelta",
        "to_period",
        "to_timestamp",
        "to_pydatetime",
        "to_flat_index",
        "to_records",
    }
)

#: Nombres vetados explícitamente aunque pertenezcan a la API pública.
_DENY: Final[frozenset[str]] = frozenset(
    {
        # Evaluación dinámica de expresiones.
        "eval",
        "query",
        "exec",
        "compile",
        # Entrada/salida no cubierta por los prefijos read_/to_.
        "clipboard",
        "memmap",
        "fromfile",
        "tofile",
        "load",
        "loads",
        "save",
        "savez",
        "savez_compressed",
        "savetxt",
        "loadtxt",
        "genfromtxt",
        "fromregex",
        "DataSource",
        "get_include",
        "show_config",
        "info",  # escribe en un stream arbitrario
        "set_option",
        "get_option",
        "reset_option",
        "option_context",
        "register_extension_dtype",
        "show_versions",
        "test",
        "testing",
        "ctypeslib",
        "f2py",
        "distutils",
        "core",
        "lib",
        # Introspección y acceso al sistema.
        "os",
        "sys",
        "subprocess",
        "socket",
        "system",
        "popen",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "open",
        "input",
        "help",
        "breakpoint",
        "dir",
    }
)


def _public_api_names(obj: Any) -> set[str]:
    return {name for name in dir(obj) if not name.startswith("_")}


def _build_allowed_attributes() -> frozenset[str]:
    """Deriva el conjunto permitido de la API pública real de pandas/numpy."""
    candidates: set[str] = set()
    for obj in (
        pd,
        pd.DataFrame,
        pd.Series,
        pd.Index,
        pd.MultiIndex,
        pd.DatetimeIndex,
        pd.Timestamp,
        pd.Timedelta,
        pd.Categorical,
        pd.core.groupby.DataFrameGroupBy,
        pd.core.groupby.SeriesGroupBy,
        pd.Series.str,
        pd.Series.dt,
        pd.Series.cat,
        np,
        np.ndarray,
    ):
        try:
            candidates |= _public_api_names(obj)
        except Exception:  # noqa: S112 - pragma: no cover
            # Una clase ausente en esta version de pandas solo reduce el conjunto
            # permitido; nunca lo amplia, asi que fallar en silencio es seguro.
            continue

    # Accesores y atributos habituales que no siempre aparecen en ``dir``.
    candidates |= {"str", "dt", "cat", "loc", "iloc", "at", "iat", "values", "index", "columns", "T"}

    allowed: set[str] = set()
    for name in candidates:
        if name in _DENY:
            continue
        if name.startswith("read_"):  # read_pickle/read_html/read_sql -> RCE y SSRF
            continue
        if name.startswith("to_") and name not in _SAFE_TO_METHODS:  # to_csv/to_pickle -> escritura
            continue
        allowed.add(name)
    allowed |= _SAFE_TO_METHODS
    return frozenset(allowed)


ALLOWED_ATTRIBUTES: Final[frozenset[str]] = _build_allowed_attributes()


class CodePolicyError(ValueError):
    """El código no cumple la política. El mensaje es apto para mostrar al usuario."""


_FORBIDDEN_NODES: Final[dict[type, str]] = {
    ast.Import: "no se permiten imports",
    ast.ImportFrom: "no se permiten imports",
    ast.FunctionDef: "no se permite definir funciones",
    ast.AsyncFunctionDef: "no se permite definir funciones",
    ast.ClassDef: "no se permite definir clases",
    ast.Lambda: "no se permiten lambdas",
    ast.Global: "no se permite 'global'",
    ast.Nonlocal: "no se permite 'nonlocal'",
    ast.With: "no se permite 'with'",
    ast.AsyncWith: "no se permite 'with'",
    ast.Try: "no se permite 'try/except'",
    ast.Raise: "no se permite 'raise'",
    ast.While: "no se permiten bucles 'while' (riesgo de bucle infinito)",
    ast.Await: "no se permite 'await'",
    ast.Yield: "no se permite 'yield'",
    ast.YieldFrom: "no se permite 'yield from'",
    ast.Delete: "no se permite 'del'",
    ast.Assert: "no se permite 'assert'",
}


class _PolicyVisitor(ast.NodeVisitor):
    """Recorre el AST y rechaza todo lo que no esté explícitamente permitido."""

    def __init__(self) -> None:
        self.assigned: set[str] = set()

    def generic_visit(self, node: ast.AST) -> None:
        reason = _FORBIDDEN_NODES.get(type(node))
        if reason is not None:
            raise CodePolicyError(reason)
        super().generic_visit(node)

    # -- nombres -----------------------------------------------------------------
    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            if node.id.startswith("_"):
                raise CodePolicyError(f"nombre no permitido: {node.id}")
            self.assigned.add(node.id)
            return
        if node.id in ALLOWED_GLOBAL_NAMES or node.id in self.assigned or node.id in ALLOWED_BUILTINS:
            return
        raise CodePolicyError(f"nombre no permitido: {node.id}")

    def _visit_comprehension_node(self, node: ast.AST) -> None:
        """Registra las variables de la comprensión ANTES de visitar su cuerpo.

        ``generic_visit`` recorre primero el elemento (``[c for c in ...]`` -> ``c``)
        y después los generadores, así que sin este paso previo la variable se
        rechazaba por no estar aún declarada.
        """
        for generator in getattr(node, "generators", []):
            for sub in ast.walk(generator.target):
                if isinstance(sub, ast.Name):
                    self.assigned.add(sub.id)
        self.generic_visit(node)

    visit_ListComp = _visit_comprehension_node
    visit_SetComp = _visit_comprehension_node
    visit_DictComp = _visit_comprehension_node
    visit_GeneratorExp = _visit_comprehension_node

    def visit_For(self, node: ast.For) -> None:
        for sub in ast.walk(node.target):
            if isinstance(sub, ast.Name):
                self.assigned.add(sub.id)
        self.generic_visit(node)

    # -- atributos ---------------------------------------------------------------
    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            raise CodePolicyError(f"acceso a atributo privado no permitido: {node.attr}")
        if node.attr not in ALLOWED_ATTRIBUTES:
            raise CodePolicyError(f"atributo no permitido: {node.attr}")
        self.generic_visit(node)


def _strip_code_fences(code: str) -> str:
    """Quita las vallas markdown que los LLM añaden pese a pedirles JSON limpio."""
    text = code.strip()
    fence = "`" * 3
    if not text.startswith(fence):
        return text
    lines = text.splitlines()[1:]
    while lines and lines[-1].strip().startswith(fence):
        lines.pop()
    return "\n".join(lines).strip()


def validate_code(code: str) -> str:
    """Valida ``code`` contra la política y devuelve el fuente saneado.

    Lanza :class:`CodePolicyError` con un motivo legible si no cumple.
    """
    if not isinstance(code, str) or not code.strip():
        raise CodePolicyError("el modelo no devolvió código ejecutable")

    cleaned = _strip_code_fences(code)
    if len(cleaned) > MAX_CODE_CHARS:
        raise CodePolicyError(f"código demasiado largo (máximo {MAX_CODE_CHARS} caracteres)")
    if len(cleaned.splitlines()) > MAX_CODE_LINES:
        raise CodePolicyError(f"código demasiado largo (máximo {MAX_CODE_LINES} líneas)")

    try:
        tree = ast.parse(cleaned, mode="exec")
    except SyntaxError as exc:
        raise CodePolicyError(f"el código no es sintácticamente válido: {exc.msg}") from exc

    visitor = _PolicyVisitor()
    visitor.visit(tree)

    if "result_df" not in visitor.assigned:
        raise CodePolicyError("el código debe asignar el resultado final a `result_df`")

    return cleaned
