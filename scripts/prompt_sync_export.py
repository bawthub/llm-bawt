"""Run llm_bawt.prompts.sync from a source checkout without app dependencies (TASK-2127).

Loads the stdlib-only sync, promotion and template-text modules under a bare
``llm_bawt`` package so the package ``__init__`` and its deps are skipped.
Usage: python3 -I scripts/prompt_sync_export.py <src-dir> check|export [args]
"""

import sys
import types
from pathlib import Path

src = Path(sys.argv[1]).resolve()
package = types.ModuleType("llm_bawt")
package.__path__ = [str(src / "llm_bawt")]
sys.modules["llm_bawt"] = package

from llm_bawt.prompts.sync import main  # noqa: E402

raise SystemExit(main(sys.argv[2:]))
