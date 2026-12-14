"""Pinned copies of the parts AMP shares with ReActor (AMP ADR 0001, open question 6 -> pinned copy).

Shared, so that the ReActor-vs-AMP comparison runs on the same robot with the same test metrics:
  g1/            G1 MJCF (g1.xml, scene.xml, meshes) from Reactor/robots/g1/      (robot model)
  reactor/       metrics.py (Reactor/core/metrics.py), config.py (Reactor/robots/g1/config.py, FEET/PAIRS for the
                 probe), probe.py (functions `ancestors`, `probe` from Reactor/sim/mujoco/kinematic_baseline.py)
AMP code imports only these copies, never `Reactor`. MANIFEST.json holds the SHA-256 of every copy and of its source
at pin time. `check()` warns when a copy was edited or when the ReActor original changed since pinning (then the
comparison may have to be re-run on the new version and the copy re-pinned on purpose).

  python -m AMP.third_party.pin check     # compare (default)
  python -m AMP.third_party.pin pin       # (re)copy everything and rewrite MANIFEST.json
"""
import ast
import hashlib
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
MANIFEST = HERE / "MANIFEST.json"

FILES = {  # pinned path (relative to third_party/) -> source path (relative to the workspace)
    "g1/g1.xml": "Reactor/robots/g1/g1.xml",
    "g1/scene.xml": "Reactor/robots/g1/scene.xml",
    "g1/LICENSE": "Reactor/robots/g1/LICENSE",
    "g1/SOURCE.txt": "Reactor/robots/g1/SOURCE.txt",
    "reactor/metrics.py": "Reactor/core/metrics.py",
    "reactor/config.py": "Reactor/robots/g1/config.py",
}
DIRS = {"g1/assets": "Reactor/robots/g1/assets"}
FUNCTIONS = {  # pinned module -> (source file, function names copied verbatim)
    "reactor/probe.py": ("Reactor/sim/mujoco/kinematic_baseline.py", ["ancestors", "probe"]),
}
PROBE_HEADER = '''"""PINNED COPY (AMP/third_party/pin.py): functions copied verbatim from {src}. Do not edit; re-pin instead."""
import mujoco
import numpy as np

from .config import FEET, PAIRS


'''


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _functions_source(src: Path, names):
    text = src.read_text()
    tree = ast.parse(text)
    seg = {n.name: ast.get_source_segment(text, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    missing = [n for n in names if n not in seg]
    if missing:
        raise KeyError(f"{src}: functions {missing} not found")
    return "\n\n\n".join(seg[n] for n in names) + "\n"


def _entries(ws: Path):
    """-> list of (pinned rel path, source rel path, kind, source bytes) as they are now in the workspace."""
    out = []
    for dst, src in FILES.items():
        out.append((dst, src, "file", (ws / src).read_bytes()))
    for dst, src in DIRS.items():
        for f in sorted((ws / src).iterdir()):
            if f.is_file():
                out.append((f"{dst}/{f.name}", f"{src}/{f.name}", "file", f.read_bytes()))
    for dst, (src, names) in FUNCTIONS.items():
        body = _functions_source(ws / src, names)
        out.append((dst, f"{src}::{','.join(names)}", "functions", (PROBE_HEADER.format(src=src) + body).encode()))
    return out


def pin(ws: Path = WS, root: Path = HERE):
    files = {}
    for dst, src, kind, data in _entries(ws):
        p = root / dst
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        files[dst] = dict(source=src, kind=kind, sha256=sha(data))
    for pkg in ("reactor",):
        (root / pkg / "__init__.py").write_text('"""Pinned ReActor parts (see AMP/third_party/pin.py)."""\n')
    (root / MANIFEST.name).write_text(json.dumps(dict(pinned=time.strftime("%Y-%m-%d %H:%M:%S"), files=files),
                                                 indent=1, sort_keys=True) + "\n")
    return files


def check(ws: Path = WS, root: Path = HERE, warn=True):
    """-> dict(edited=[...], upstream_changed=[...], upstream_missing=[...], new_upstream=[...]); warns unless clean."""
    man = json.loads((root / MANIFEST.name).read_text())["files"]
    res = dict(edited=[], upstream_changed=[], upstream_missing=[], new_upstream=[])
    for dst, e in man.items():
        p = root / dst
        if not p.exists() or sha(p.read_bytes()) != e["sha256"]:
            res["edited"].append(dst)
    try:
        now = {dst: sha(data) for dst, _, _, data in _entries(ws)}
    except (FileNotFoundError, KeyError) as err:
        res["upstream_missing"].append(str(err))
        now = {}
    for dst, e in man.items():
        if now and dst not in now:
            res["upstream_missing"].append(e["source"])
        elif dst in now and now[dst] != e["sha256"]:
            res["upstream_changed"].append(e["source"])
    res["new_upstream"] = sorted(set(now) - set(man))
    if warn and any(res.values()):
        warnings.warn(f"AMP pinned ReActor parts differ from the manifest or from ReActor: {res}. The AMP baseline "
                      "uses the pinned copies; re-pin (python -m AMP.third_party.pin pin) only on purpose.",
                      stacklevel=2)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "pin":
        f = pin()
        print(f"pinned {len(f)} files -> {MANIFEST}")
    else:
        r = check(warn=False)
        print(json.dumps(r, indent=1))
        sys.exit(1 if any(r.values()) else 0)
