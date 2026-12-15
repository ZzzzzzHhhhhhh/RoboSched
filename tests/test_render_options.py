import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "examples/libero_sipb"


class RenderOptionsTest(unittest.TestCase):
    def test_rendering_defines_protocol(self):
        protocol = runpy.run_path(str(ROOT / "bench.py"))["protocol"]

        def cfg(renderer, samples):
            return SimpleNamespace(adapter="head", renderer=renderer, egl_samples=samples,
                                   seed=1, batch=8, length=180, revision="fixed")

        self.assertNotEqual(protocol(cfg("egl", 4)), protocol(cfg("egl", 2)))
        self.assertNotEqual(protocol(cfg("egl", 0)), protocol(cfg("osmesa", None)))

    def test_gl_context_rebound_on_cached_scene(self):
        activate = runpy.run_path(str(ROOT / "renderer.py"))["activate"]
        calls = []
        context = SimpleNamespace(gl_ctx=SimpleNamespace(make_current=lambda: calls.append("bind")))
        sim = SimpleNamespace(_render_context_offscreen=context)
        activate(SimpleNamespace(env=SimpleNamespace(sim=sim)))
        self.assertEqual(calls, ["bind"])

    def test_no_default_egl_dependency(self):
        renderer = runpy.run_path(str(ROOT / "renderer.py"))
        with patch.dict(os.environ, EXP_RENDERER="osmesa"), patch.dict(sys.modules, {"robosuite": None}):
            renderer["configure_worker"]()
            with renderer["creation_options"]():
                pass
