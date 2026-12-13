"""Environment check that works even when the package import is broken.

Runs `fusiontrack3d doctor` with src/ on sys.path and warns about a macOS pitfall: files that
carry the UF_HIDDEN flag (e.g. copied from some package caches) make Python >= 3.13 skip
`.pth` files, so an editable install silently stops working. Fix: chflags nohidden <site-packages>/*.pth
"""

import os
import stat
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

site = Path(sysconfig.get_paths()["purelib"])
hidden = [p for p in site.glob("*.pth") if getattr(os.stat(p), "st_flags", 0) & getattr(stat, "UF_HIDDEN", 0)]
if hidden:
    print(f"WARNING: hidden .pth files are ignored by Python: {[p.name for p in hidden]}\n"
          f"  fix: chflags nohidden '{site}'/*.pth")
try:
    import fusiontrack3d  # noqa: F401
except ImportError:
    pass

from fusiontrack3d.cli import main  # noqa: E402

sys.exit(main(["doctor"]))
