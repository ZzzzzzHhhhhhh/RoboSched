"""Build the optional per-pass mesh renderer from a local, pinned MuJoCo checkout.

Use the Python interpreter of the simulator. No package, upstream source
or system library is changed. See examples/libero_sipb/README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def patch(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unrecognized MuJoCo rendering code")
    return text.replace(old, new)


def prepare(source, version, root):
    """Fail closed on a changed source, including the depth and sorting routines."""
    if version not in ("3.2.3", "3.3.2"):
        raise ValueError(f"Unvalidated MuJoCo {version}")
    for line in (HERE / "source.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        if not name.startswith(version + "-"):
            continue
        filename = name[len(version)+1:]
        relative = Path(filename.split("_")[0]) / filename
        content = (source / "src" / relative).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Expected the original {version} source for {relative}")
        text = content.decode()
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if filename == "engine_vis_init.c":
            target = root / "rbound.inc"
            header = text[:text.index("#include")]
            text = (header + "\n// Modified for RoboSched. Retain only the bounding radius routine.\n"
                    + text[text.index("float mjv_rbound("):])
        elif filename in ("render_gl3.c", "render_util.c"):
            text = patch(text, '#include "render/glad/glad.h"',
                         "// Modified for RoboSched. Use the OSMesa bindings from draw.c.")
            if filename == "render_gl3.c":
                # Only mesh submission is conditional. All material, stencil,
                # blending, ordering and lighting code stays intact.
                call = "glCallList(con->baseMesh + geom->dataid);"
                text = patch(text, call,
                             "if (!(rs_mask[geom - scn->geoms] & rs_current)) { "
                             "rs_list(con->baseMesh, geom->dataid); }")
                ref = "renderGeom(scn->geoms+id, mjrRND_NORMAL, headpos, scn, con);"
                text = patch(text, ref, "rs_current=2; " + ref + " rs_current=1;")
        target.write_text(text)


def main():
    import mujoco as mj

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Root of the matching MuJoCo checkout")
    parser.add_argument("--mesa", required=True, type=Path, help="The simulator's libOSMesa.so.8")
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    version = mj.__version__
    lib = Path(mj.__file__).resolve().parent
    mesa = a.mesa.resolve(strict=True)
    if a.out.suffix != ".so" or a.out.exists():
        parser.error("Choose a new .so output file")
    if not mesa.name.startswith("libOSMesa.so.8"):
        parser.error("Use libOSMesa.so.8")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        prepare(a.source, version, root)
        target = root / "draw.so"
        command = [os.environ.get("CC", "gcc"), "-std=c11", "-O3", "-ffp-contract=off",
                   "-shared", "-fPIC", "-fvisibility=hidden", "-Wl,-z,defs", "-Wl,-Bsymbolic",
                   "-I" + str(lib / "include"), "-I" + directory, str(HERE / "draw.c"),
                   str(lib / ("libmujoco.so." + version)), str(mesa), "-lm", "-o", str(target)]
        subprocess.run(command, check=True)
        code = target.read_bytes()
        with a.out.open("xb") as out:
            out.write(code)
    print(json.dumps(dict(mujoco=version, file=str(a.out), sha256=hashlib.sha256(code).hexdigest())))


if __name__ == "__main__":
    main()
