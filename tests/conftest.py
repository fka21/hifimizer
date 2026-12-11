import sys
from pathlib import Path

# hifimizer imports its helpers as ``utils.*`` with src/ on the path, the way
# the container runs it (python src/hifimizer.py); the tests do the same.
SRC = Path(__file__).resolve().parents[1] / "src"
BENCHMARK = Path(__file__).resolve().parents[1] / "benchmark"
for p in (SRC, BENCHMARK):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
