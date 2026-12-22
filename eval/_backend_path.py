"""Put backend/ on sys.path so the eval scripts can `import app...` when run directly.

Imported first (for its side effect) by scoring.py, safety.py and run_eval.py. The eval is
not a package and the backend is not installed, so without this `python eval/run_eval.py`
cannot find the app code it reuses.
"""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
