from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUNTIME_DEPS = ROOT / "artifacts" / ".runtime_deps"
SRC = ROOT / "src"
if RUNTIME_DEPS.is_dir() and str(RUNTIME_DEPS) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DEPS))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from llm_eval_harness.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
