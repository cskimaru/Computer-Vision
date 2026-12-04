"""Tiny helper so the examples can `import cvgeom` without installing anything.

It adds the repo's `src/` folder to Python's search path and returns the
`results/` folder where figures are saved.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
