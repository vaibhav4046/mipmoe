"""`apex model3d`: a model built in layers. The script guard, the layer loop and one real Blender run."""
import asyncio
import sys

import pytest

from apex_harness import model3d


@pytest.mark.parametrize("code", [
    "import os", "import subprocess\nsubprocess.run('x')", "open('x','w')", "eval('1')", "__import__('os')",
    "import bpy\nbpy.ops.wm.save_as_mainfile(filepath='x')", "import bpy\nbpy.app.binary_path", "import bpy\nbpy.utils.execfile('x')",
    "import bpy\nbpy.data.libraries.load('x')", "().__class__.__bases__", "from bpy import utils", "import bpy\nbpy.context.scene.render.filepath='x'",
])
def test_the_guard_refuses_code_that_leaves_the_scene(code):
    assert model3d.guard(code)


def test_the_guard_allows_normal_modelling_code():
    assert model3d.guard("import bpy, math, random, bmesh\nfrom mathutils import Vector\nbpy.ops.mesh.primitive_cube_add(size=2)\n"
                         "m = bpy.data.materials.new('red')\nm.diffuse_color = (1, 0, 0, 1)\nbpy.context.object.data.materials.append(m)\n") is None


class Model:
    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    async def __call__(self, payload):
        self.asked.append(payload)
        return {"choices": [{"message": {"content": f"```python\n{self.replies.pop(0)}```"}}]}


def test_each_layer_keeps_the_last_model_that_passed(tmp_path, monkeypatch):
    check = tmp_path / "check.py"
    check.write_text("import sys, pathlib\nsys.exit('bad' in pathlib.Path('model.py').read_text())\n", "utf-8")
    monkeypatch.setattr(model3d, "run_blender", lambda folder: (True, '{"names": []}'))
    model = Model("a = 1\n", "bad = 2\n", "bad = 2\n", "a = 3\n")
    out = asyncio.run(model3d.build(model, "a chair", ["legs", "seat", "back"], tmp_path / "w", check=f'"{sys.executable}" "{check}"', attempts=1, repairs=1))
    assert [layer["ok"] for layer in out] == [True, False, True]
    assert (tmp_path / "w" / "model.py").read_text("utf-8") == "a = 3\n"
    assert "a = 1" in model.asked[1]["messages"][0]["content"]      # the next layer starts from what passed


@pytest.mark.skipif(model3d.find_blender() is None, reason="Blender is not installed")
def test_a_real_blender_run_builds_and_exports(tmp_path):
    (tmp_path / "model.py").write_text("import bpy\nbpy.ops.mesh.primitive_cube_add(size=2)\n", "utf-8")
    ok, report = model3d.run_blender(tmp_path)
    assert ok and '"meshes": 1' in report and (tmp_path / "model.glb").stat().st_size > 500
    (tmp_path / "model.py").write_text("import bpy\n", "utf-8")
    ok, report = model3d.run_blender(tmp_path)
    assert not ok and "no mesh" in report


@pytest.mark.skipif(model3d.find_blender() is None, reason="Blender is not installed")
def test_a_layer_may_not_lose_parts_of_the_layer_before(tmp_path):
    (tmp_path / "model.py").write_text("import bpy\nbpy.ops.mesh.primitive_cube_add()\nbpy.context.object.name = 'seat'\n", "utf-8")
    (tmp_path / ".keep").write_text('["leg"]', "utf-8")
    ok, report = model3d.run_blender(tmp_path)
    assert not ok and "leg" in report
