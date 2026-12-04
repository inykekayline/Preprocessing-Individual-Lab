"""Execute every book notebook on a fresh kernel and record how long each one takes.

Usage:
    python tests/run_notebooks.py            # run all notebooks listed in book/_toc.yml
    python tests/run_notebooks.py 01_EDA_tabular

Each executed copy is written to tests/_executed/<name>.ipynb and the run times to
tests/_executed/timings.json. A last cell is appended before execution that saves the
names, types and scalar values of the notebook's global variables to
tests/_executed/<name>.vars.json, so the tests can check that numeric results were
stored in Python variables, as the course requires.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import nbformat
import yaml
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "book"
OUT = Path(__file__).resolve().parent / "_executed"

DUMP_CELL = r'''
import json as _json, numbers as _numbers
_dump = {}
for _k, _v in list(globals().items()):
    if _k.startswith("_") or callable(_v) or type(_v).__name__ == "module":
        continue
    _entry = {"type": type(_v).__name__}
    if isinstance(_v, (bool, _numbers.Number)):
        try:
            _entry["value"] = float(_v)
        except Exception:
            pass
    elif hasattr(_v, "shape"):
        _entry["shape"] = list(getattr(_v, "shape", []) or [])
    if type(_v).__name__ == "DataFrame":
        _entry["columns"] = [str(c) for c in _v.columns][:200]
        _entry["index"] = [str(i) for i in _v.index][:200]
    if isinstance(_v, dict):
        _entry["keys"] = [str(k) for k in list(_v.keys())[:200]]
    _dump[_k] = _entry
with open(__DUMP_PATH__, "w", encoding="utf-8") as _f:
    _json.dump(_dump, _f, ensure_ascii=False, indent=1)
'''


def notebooks_in_toc() -> list[str]:
    toc = yaml.safe_load((BOOK / "_toc.yml").read_text(encoding="utf-8"))
    names = []
    for part in toc.get("parts", []):
        for ch in part.get("chapters", []):
            if (BOOK / f"{ch['file']}.ipynb").exists():
                names.append(ch["file"])
    return names


def run(name: str, timeout: int = 1800) -> dict:
    OUT.mkdir(exist_ok=True)
    nb = nbformat.read(BOOK / f"{name}.ipynb", as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    dump_path = (OUT / f"{name}.vars.json").as_posix()
    nb.cells.append(nbformat.v4.new_code_cell(DUMP_CELL.replace("__DUMP_PATH__", repr(dump_path))))
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3",
                            resources={"metadata": {"path": str(BOOK)}})
    start = time.perf_counter()
    error = None
    try:
        client.execute()
    except CellExecutionError as exc:
        error = str(exc)[-3000:]
    elapsed = time.perf_counter() - start
    nb.cells.pop()  # drop the helper cell from the saved copy
    nbformat.write(nb, OUT / f"{name}.ipynb")
    return {"seconds": round(elapsed, 1), "ok": error is None, "error": error}


def main(argv: list[str]) -> int:
    names = argv or notebooks_in_toc()
    timings_path = OUT / "timings.json"
    OUT.mkdir(exist_ok=True)
    timings = json.loads(timings_path.read_text()) if timings_path.exists() else {}
    status = 0
    for name in names:
        print(f"Running {name} ...", flush=True)
        result = run(name)
        timings[name] = result
        timings_path.write_text(json.dumps(timings, indent=1))
        print(f"  {'OK' if result['ok'] else 'FAILED'} in {result['seconds']:.0f} s", flush=True)
        if not result["ok"]:
            print(result["error"])
            status = 1
    total = sum(t["seconds"] for t in timings.values())
    print(f"Total: {total:.0f} s ({total / 60:.1f} min)")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
