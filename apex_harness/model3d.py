"""`apex model3d`: a text model builds a 3D scene in Blender, layer by layer.

Each layer is one `apex solve` loop on the same file, model.py. The check runs the script in Blender without a window, demands at
least one mesh with a real size, and exports model.glb. A layer that does not pass leaves the model of the layer before it.

The script guard stops imports and calls that reach outside the scene. It is a guard rail for local model output and not a
sandbox: Blender runs the code with the rights of the user.
"""
from __future__ import annotations

import ast
import asyncio
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ALLOWED_IMPORTS = {"bpy", "bmesh", "math", "mathutils", "random"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "getattr", "setattr", "vars"}
BANNED_ATTRIBUTES = {"wm", "app", "utils", "script", "libraries", "texts", "msgbus", "driver_namespace", "render", "export_scene", "import_scene",
                     "export_mesh", "import_mesh", "filepath", "save", "save_render"}
LAYERS = ["the main shapes, with correct proportions and positions", "the smaller parts and details", "materials and colours for every part"]
TIMEOUT_S = 180
# Changes in Blender 5 that models trained on older code get wrong. Each one was checked against Blender 5.2.2.
PITFALLS = ('Blender 5 notes: the Principled BSDF has no "Specular" input; a mesh has no use_auto_smooth; the subdivision modifier type is "SUBSURF"; '
            'cones take radius1 and radius2, not diameter1; the boolean solver is "FLOAT", "EXACT" or "MANIFOLD".')
RUNNER = '''
import json, math, sys, bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
source = open("model.py", encoding="utf-8").read()
exec(compile(source, "model.py", "exec"), {"__name__": "model"})
bpy.context.view_layer.update()
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons)]
if not meshes:
    sys.exit("APEX no mesh with faces in the scene")
for o in meshes:
    if not all(math.isfinite(v) for v in o.dimensions) or max(o.dimensions) <= 0:
        sys.exit("APEX object without a real size: " + o.name)
import os
if os.path.exists(".keep"):
    lost = sorted(set(json.load(open(".keep"))) - {o.name for o in meshes})
    if lost:
        sys.exit("APEX parts of the layer before are missing (keep their names): " + ", ".join(lost[:12]))
bpy.ops.export_scene.gltf(filepath="model.glb")
print("APEX " + json.dumps({"meshes": len(meshes), "faces": sum(len(o.data.polygons) for o in meshes), "names": [o.name for o in meshes],
                            "size": [round(max(o.dimensions[i] + o.location[i] for o in meshes), 2) for i in range(3)]}))
'''


def guard(code: str) -> str | None:
    """Why the script may not run, or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError in line {exc.lineno}: {exc.msg}"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or "."]
            if any(m.split(".")[0] not in ALLOWED_IMPORTS for m in modules):
                return f"only these modules may be imported: {', '.join(sorted(ALLOWED_IMPORTS))}"
            if isinstance(node, ast.ImportFrom) and any(a.name in BANNED_ATTRIBUTES for a in node.names):
                return "that part of Blender is not allowed"
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"{node.id} is not allowed"
        if isinstance(node, ast.Attribute) and (node.attr in BANNED_ATTRIBUTES or node.attr.startswith("__")):
            return f".{node.attr} is not allowed: the script only builds the scene, Apex saves and exports it"
    return None


def find_blender() -> str | None:
    if found := os.environ.get("APEX_BLENDER") or shutil.which("blender"):
        return found
    installed = sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender *\blender.exe") + glob.glob("/Applications/Blender*.app/Contents/MacOS/Blender"))
    return installed[-1] if installed else None


def run_blender(folder: str | Path, timeout: float = TIMEOUT_S) -> tuple[bool, str]:
    """Build model.py in the folder. (passed, report or the end of the error)."""
    folder = Path(folder).resolve()
    if why := guard((folder / "model.py").read_text("utf-8")):
        return False, why
    blender = find_blender()
    if blender is None:
        return False, "Blender was not found. Install it, or set APEX_BLENDER to the program."
    (folder / ".runner.py").write_text(RUNNER, "utf-8")
    try:
        done = subprocess.run([blender, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "7", "--python", ".runner.py"], cwd=folder,
                              capture_output=True, text=True, errors="replace", timeout=timeout, stdin=subprocess.DEVNULL, check=False)
    except subprocess.TimeoutExpired:
        return False, f"stopped after {timeout:.0f} s"
    output = done.stdout + done.stderr
    report = next((line[5:] for line in output.splitlines() if line.startswith("APEX ")), "")
    if done.returncode == 0 and report.startswith("{"):
        return True, report
    return False, report or output[-2500:]


async def build(client, brief: str, layers: list[str], folder: str | Path, *, check: str = "", attempts: int = 2, repairs: int = 2, think: int = 4096) -> list[dict]:
    from apex_harness.agent.solve import Limits, solve      # imported here: this file also runs alone as the check

    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    check = check or f'"{sys.executable}" "{Path(__file__).resolve()}" check'
    done: list[dict] = []
    keep = folder / ".keep"
    keep.unlink(missing_ok=True)
    for number, layer in enumerate(layers, 1):
        task = (f"You build a 3D model in Blender 5 with Python, in layers. The model: {brief}\n\nLayer {number} of {len(layers)}: {layer}.\n\n"
                "Write the complete script. Keep what the earlier layers built. Import only bpy, bmesh, math, mathutils and random. "
                f"The scene starts empty. Do not save, render or export: that happens outside the script. Name every object.\n{PITFALLS}")
        out = await solve(client, task, "model.py", check, folder, limits=Limits(think=think, attempts=attempts, repairs=repairs))
        if out.passed and (report := run_blender(folder))[0]:
            keep.write_text(json.dumps(json.loads(report[1])["names"]), "utf-8")
        done.append({"layer": layer, "ok": out.passed, "requests": out.requests, "seconds": out.seconds, "reason": out.reason})
    return done


def register(subparsers) -> None:
    parser = subparsers.add_parser("model3d", help="build a 3D model in Blender, layer by layer")
    parser.add_argument("brief", help='what to build, for example "a wooden chair with four legs"')
    parser.add_argument("--folder", default="model3d-out")
    parser.add_argument("--layer", action="append", metavar="TEXT", help="one layer; repeat for more (default: shapes, details, materials)")
    parser.add_argument("--base-url", default=None)

    def _run(args) -> int:
        from apex_harness.agent.client import ENGINE_URL, HttpChatClient, find_local_server

        url = args.base_url or find_local_server() or ENGINE_URL
        out = asyncio.run(build(HttpChatClient(url), args.brief, args.layer or LAYERS, args.folder))
        for layer in out:
            print(f"{'ok  ' if layer['ok'] else 'kept the layer before'}  {layer['layer']}  ({layer['requests']} requests, {layer['seconds']} s)")
        print(f"model: {Path(args.folder).resolve() / 'model.glb'}" if any(x["ok"] for x in out) else "no layer passed")
        return 0 if any(x["ok"] for x in out) else 1

    parser.set_defaults(func=_run)


if __name__ == "__main__":      # the check of one layer: run in the model's folder
    passed, text = run_blender(Path.cwd())
    print(text)
    sys.exit(0 if passed else 1)
