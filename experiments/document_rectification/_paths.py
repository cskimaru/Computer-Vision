"""Lets these scripts `import cvgeom` without installing anything, and finds results/."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results" / "document_rectification"
RESULTS.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data" / "document_rectification"
