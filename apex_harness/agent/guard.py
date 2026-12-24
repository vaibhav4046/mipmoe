"""Run Python that a local model wrote.

This is a guard rail, not a sandbox. An import list rejects most modules. In `run_python` an audit hook also stops new processes,
network use, and access to files outside the Python installation. It stops mistakes and simple misuse. Code that is written to break
out can do so, the program runs with the rights of the user, and there is no memory limit.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ALLOWED_IMPORTS = {"abc", "array", "bisect", "cmath", "collections", "copy", "dataclasses", "datetime", "decimal", "enum", "fractions", "functools",
                   "heapq", "io", "itertools", "math", "operator", "queue", "random", "re", "statistics", "string", "sys", "time", "typing"}
BANNED_NAMES = {"open", "exec", "eval", "__import__", "compile", "breakpoint", "globals", "getattr", "setattr", "vars"}
OUTPUT_CHARS = 4_000
# The allowed modules are imported before the hook, so an import in the program needs no file. A read below the Python folder stays possible for late imports.
RUNNER = f"""import sys, {", ".join(sorted(ALLOWED_IMPORTS))}
def guard(event, args, bad=("subprocess.", "os.", "socket.", "ctypes.", "_winapi.", "winreg.", "shutil.", "gc."), lib=sys.base_prefix.lower()):
    read = event == "open" and isinstance(args[0], str) and args[1] in ("r", "rb") and args[0].lower().startswith(lib) and ".." not in args[0]
    if event.startswith(bad) or event == "open" and not read:
        raise PermissionError(event + " is not allowed")
code = sys.stdin.read()
sys.addaudithook(guard)
del guard
exec(code, {{"__name__": "__main__"}})
"""


def blocked(code: str) -> bool:
    """Raises SyntaxError when the code cannot be read."""
    for node in ast.walk(ast.parse(code)):
        mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        if any(m.split(".")[0] not in ALLOWED_IMPORTS for m in mods) or isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return True
        if isinstance(node, ast.Attribute) and (node.attr.startswith("__") and node.attr != "__init__" or node.attr == "modules"):
            return True
    return False


def run_python(code: str, seconds: float = 10) -> tuple[bool, str]:
    """(the program ran to its end, the end of its output or the reason why not). It runs in an empty temporary folder."""
    try:
        if blocked(code):
            return False, "not run: the program uses an import or a name that is not allowed"
    except (SyntaxError, ValueError, RecursionError) as exc:
        return False, f"not run: {type(exc).__name__}: {exc}"
    env = {k: v for k, v in os.environ.items() if k.upper() == "SYSTEMROOT"}      # no keys or tokens of the user
    with tempfile.TemporaryDirectory(prefix="apex_calc_", ignore_cleanup_errors=True) as tmp:
        script = Path(tmp) / "run.py"
        script.write_text(RUNNER, "utf-8")
        with (Path(tmp) / "output.txt").open("w+b") as out:     # a file, so a program that prints without end costs no RAM here
            try:
                done = subprocess.run([sys.executable, "-I", "-X", "utf8", str(script)], input=code.encode("utf-8", "replace"), stdout=out, stderr=subprocess.STDOUT,
                                      cwd=tmp, env=env, timeout=seconds, check=False)
            except subprocess.TimeoutExpired:
                return False, f"stopped after {seconds} s"
            out.seek(max(0, out.seek(0, 2) - OUTPUT_CHARS))
            text = out.read().decode("utf-8", "replace").replace("\r\n", "\n")
    return done.returncode == 0, text
