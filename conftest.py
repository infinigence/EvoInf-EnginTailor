# Root conftest: put the repository root on sys.path so `pytest tests/`
# resolves `enginetailor`, `orchestrate`, `scripts`, `vendor`, and `native` imports
# without requiring an installed package (`python -m pytest` already does this;
# a bare `pytest` invocation does not).
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
