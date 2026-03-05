import ast
from typing import Any

import numpy as np
import pandas as pd


FORBIDDEN_CALL_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "__import__",
    "help",
    "dir",
}

FORBIDDEN_ATTR_NAMES = {
    "__dict__",
    "__class__",
    "__globals__",
    "__subclasses__",
    "to_pickle",
    "to_parquet",
    "to_sql",
    "to_feather",
    "to_hdf",
    "read_csv",
    "read_excel",
    "read_json",
    "read_sql",
    "read_parquet",
    "system",
    "popen",
    "remove",
    "unlink",
    "rmdir",
    "mkdir",
    "makedirs",
}

ALLOWED_BUILTINS: dict[str, Any] = {
    "len": len,
    "min": min,
    "max": max,
    "sum": sum,
    "round": round,
    "sorted": sorted,
    "abs": abs,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "float": float,
    "int": int,
    "str": str,
    "bool": bool,
}


class CodeSafetyError(ValueError):
    pass


class SafetyVisitor(ast.NodeVisitor):
    def visit_Import(self, node):
        raise CodeSafetyError("No se permiten imports en el código generado.")

    def visit_ImportFrom(self, node):
        raise CodeSafetyError("No se permiten imports en el código generado.")

    def visit_With(self, node):
        raise CodeSafetyError("No se permite el uso de with.")

    def visit_Try(self, node):
        raise CodeSafetyError("No se permite el uso de try/except.")

    def visit_Raise(self, node):
        raise CodeSafetyError("No se permite el uso de raise.")

    def visit_FunctionDef(self, node):
        raise CodeSafetyError("No se permite definir funciones.")

    def visit_ClassDef(self, node):
        raise CodeSafetyError("No se permite definir clases.")

    def visit_Lambda(self, node):
        raise CodeSafetyError("No se permite lambda.")

    def visit_Global(self, node):
        raise CodeSafetyError("No se permite global.")

    def visit_Nonlocal(self, node):
        raise CodeSafetyError("No se permite nonlocal.")

    def visit_Attribute(self, node):
        if node.attr in FORBIDDEN_ATTR_NAMES or node.attr.startswith("__"):
            raise CodeSafetyError(f"Acceso a atributo no permitido: {node.attr}")
        self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
            raise CodeSafetyError(f"Llamada no permitida: {node.func.id}")
        if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_ATTR_NAMES:
            raise CodeSafetyError(f"Llamada no permitida: {node.func.attr}")
        self.generic_visit(node)


def _validate_code(code: str) -> str:
    lines = code.splitlines()
    if len(lines) > 120:
        raise CodeSafetyError("El código generado es demasiado largo (máximo 120 líneas).")

    sanitized_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            continue
        sanitized_lines.append(line)
    sanitized_code = "\n".join(sanitized_lines)

    try:
        tree = ast.parse(sanitized_code, mode="exec")
    except SyntaxError as exc:
        raise CodeSafetyError("El código generado no es sintácticamente válido.") from exc

    SafetyVisitor().visit(tree)
    return sanitized_code


def _result_to_df(result: Any) -> pd.DataFrame:
    if isinstance(result, pd.DataFrame):
        return result
    if isinstance(result, pd.Series):
        return result.rename(result.name or "value").reset_index()
    if isinstance(result, dict):
        try:
            result_df = pd.DataFrame(result)
            if result_df.empty:
                result_df = pd.DataFrame([result])
            return result_df
        except Exception:
            return pd.DataFrame([result])
    if isinstance(result, (list, tuple, set)):
        values = list(result)
        if not values:
            return pd.DataFrame()
        if isinstance(values[0], dict):
            return pd.DataFrame(values)
        return pd.DataFrame({"value": values})
    return pd.DataFrame({"value": [result]})


def execute_generated_code(df: pd.DataFrame, code: str) -> pd.DataFrame:
    safe_code = _validate_code(code)

    local_scope: dict[str, Any] = {"df": df.copy(), "pd": pd, "np": np}
    global_scope = {"__builtins__": ALLOWED_BUILTINS}

    try:
        exec(safe_code, global_scope, local_scope)
    except Exception as exc:
        raise ValueError("No se pudo ejecutar el análisis generado de forma segura.") from exc

    result = local_scope.get("result_df")
    if result is None:
        raise ValueError("El código generado no creó `result_df`.")

    return _result_to_df(result)
