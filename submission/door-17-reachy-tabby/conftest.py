"""Path setup for tests — make ``src.*`` importable regardless of invocation dir.

Door-22 relies on pytest's rootdir insertion; here we insert the submission
root (the dir holding ``pytest.ini``) explicitly, so ``from src.sim`` /
``from src.tabpfn4_rest`` resolve even when pytest is invoked from elsewhere.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))