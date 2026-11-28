"""Replace {{path.to.value|fmt}} tokens in markdown cells with numbers from reports/metrics.json."""
import json
import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
nb_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "notebooks" / "DeepCSAT_ANN_Submission.ipynb"
metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
TOKEN = re.compile(r"\{\{([^}|]+)\|?([^}]*)\}\}")


def lookup(path):
    node = metrics
    for part in path.split("."):
        node = node[part]
    return node


def repl(m):
    val = lookup(m.group(1).strip())
    fmt = m.group(2) or ""
    return format(val, fmt) if fmt else str(val)


nb = nbformat.read(nb_path, as_version=4)
missing = []
for cell in nb.cells:
    if cell.cell_type == "markdown" and "{{" in cell.source:
        try:
            cell.source = TOKEN.sub(repl, cell.source)
        except KeyError as exc:
            missing.append(str(exc))
nbformat.write(nb, nb_path)
print("filled", nb_path.name, "| missing keys:", missing or "none")
