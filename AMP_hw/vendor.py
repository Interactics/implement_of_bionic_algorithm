"""Vendor the authors' rsl_rl fork (AMP_for_hardware, rsl_rl 1.0.2) as the package `AMP_hw.amp_rsl_rl`.

The clone lives in AMP_hw/third_party/AMP_for_hardware (git-ignored, pinned commit below). This script copies
rsl_rl/rsl_rl/** into AMP_hw/amp_rsl_rl/ and changes ONLY the absolute imports `rsl_rl.` -> `AMP_hw.amp_rsl_rl.`, so it
can live next to the installed rsl_rl 6.1.0 without touching it. Every changed line is written to
AMP_hw/amp_rsl_rl/VENDOR_DIFF.txt; file hashes (source and vendored) to AMP_hw/amp_rsl_rl/VENDOR.json.

  python -m AMP_hw.vendor           # (re)create the vendored package
  python -m AMP_hw.vendor --check   # verify the vendored files still equal "source + import rename"
"""
import argparse
import difflib
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC_REPO = HERE / "third_party/AMP_for_hardware"
SRC = SRC_REPO / "rsl_rl/rsl_rl"
DST = HERE / "amp_rsl_rl"
COMMIT = "bfb0dbdcf32bdf83a916790bddf193fffc7e79b8"     # escontra/AMP_for_hardware main, 2022-04-27
URL = "https://github.com/escontra/AMP_for_hardware"
PAT = re.compile(r"^(\s*)(from|import) rsl_rl(\b)", re.M)


def rename(text):
    return PAT.sub(r"\1\2 AMP_hw.amp_rsl_rl\3", text)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def plan():
    head = subprocess.run(["git", "-C", str(SRC_REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    if head.strip() != COMMIT:
        sys.exit(f"clone is at {head.strip() or '?'}, expected {COMMIT}: git -C {SRC_REPO} checkout {COMMIT}")
    for f in sorted(SRC.rglob("*.py")):
        rel = f.relative_to(SRC)
        src = f.read_text()
        yield rel, src, rename(src)


def vendor():
    if DST.exists():
        shutil.rmtree(DST)
    manifest, diff = dict(url=URL, commit=COMMIT, rule="rsl_rl. -> AMP_hw.amp_rsl_rl. in import lines", files={}), []
    for rel, src, out in plan():
        (DST / rel).parent.mkdir(parents=True, exist_ok=True)
        (DST / rel).write_text(out)
        manifest["files"][str(rel)] = dict(source=sha(src.encode()), vendored=sha(out.encode()))
        diff += difflib.unified_diff(src.splitlines(True), out.splitlines(True), f"upstream/{rel}", f"vendored/{rel}")
    shutil.copy(SRC_REPO / "LICENSE", DST / "LICENSE")
    (DST / "VENDOR.json").write_text(json.dumps(manifest, indent=1))
    (DST / "VENDOR_DIFF.txt").write_text("".join(diff))
    print(f"vendored {len(manifest['files'])} files, {sum(l.startswith('+') and not l.startswith('+++') for l in diff)}"
          f" changed lines -> {DST}")


def check():
    m = json.loads((DST / "VENDOR.json").read_text())
    bad = [str(rel) for rel, src, out in plan()
           if m["files"].get(str(rel), {}).get("source") != sha(src.encode())
           or sha((DST / rel).read_bytes()) != sha(out.encode())]
    print(json.dumps(dict(commit=m["commit"], mismatched=bad)))
    return not bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    sys.exit(0 if check() else 1) if a.check else vendor()
