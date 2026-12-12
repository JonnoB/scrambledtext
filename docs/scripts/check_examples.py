"""Run every Python code block in the docs and README, so the examples cannot go stale.

    python docs/scripts/check_examples.py

The blocks of each page run in order, in one namespace, in a temporary directory (so a
page can save a file in one block and load it in the next). A RuntimeWarning from the
library, such as an unreachable WER/CER target, counts as a failure.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import tempfile
import traceback
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES = sorted((ROOT / "docs").rglob("*.md")) + [ROOT / "README.md"]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)


def run_page(path: Path) -> list[str]:
    failures = []
    namespace: dict = {"__name__": "__docs__"}
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            for number, match in enumerate(BLOCK.finditer(path.read_text()), 1):
                line = path.read_text()[: match.start()].count("\n") + 1
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", RuntimeWarning)
                        with contextlib.redirect_stdout(io.StringIO()):
                            exec(compile(match.group(1), f"{path.name}:{line}", "exec"), namespace)
                except Exception:
                    failures.append(
                        f"{path.relative_to(ROOT)}, block {number} (line {line}):\n"
                        + traceback.format_exc(limit=-1)
                    )
        finally:
            os.chdir(cwd)
    return failures


def main() -> int:
    failures = [failure for page in PAGES for failure in run_page(page)]
    blocks = sum(len(BLOCK.findall(page.read_text())) for page in PAGES)
    for failure in failures:
        print(failure)
    print(f"{blocks - len(failures)} of {blocks} code blocks ran without errors")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
