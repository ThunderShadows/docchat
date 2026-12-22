import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]

# Let the tests import the eval scripts (eval/ is not a package) and the backend's `app`
# package (scoring.py shares the app's fixed "I don't know" message instead of copying it).
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(EVAL_DIR.parent / "backend"))
