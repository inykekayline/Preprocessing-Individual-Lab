"""Print the text outputs of executed notebook cells that contain any of the given words.

Usage: python tests/show_outputs.py "Downloaded" "Sentence Transformer"
"""

import json
import sys
from pathlib import Path

import nbformat

EXEC = Path(__file__).resolve().parent / "_executed"


def main(words: list[str]) -> None:
    timings = EXEC / "timings.json"
    if timings.exists():
        for name, t in json.loads(timings.read_text()).items():
            print(f"{name}: {'OK' if t['ok'] else 'FAILED'} in {t['seconds']:.0f} s")
    for path in sorted(EXEC.glob("*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        for i, cell in enumerate(nb.cells):
            for out in cell.get("outputs", []):
                text = out.get("text") or out.get("data", {}).get("text/plain") or ""
                if any(w in text for w in words):
                    print(f"--- {path.stem}, cell {i}\n{text}")


if __name__ == "__main__":
    main(sys.argv[1:])
