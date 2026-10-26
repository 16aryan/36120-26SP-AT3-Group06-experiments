"""Execute all official cells unchanged in a fresh repository-local kernel.

Run from experiments: .venv/Scripts/python.exe -X utf8 scripts/execute_student_c_notebook.py
The notebook replays hash-verified actual artifacts by default; enable RETRAIN
in its editable setup cell to repeat the identical 30-trial experiment.
"""

import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
print("Starting Student C clean-kernel execution", flush=True)
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep kernel configuration, connection files and plotting cache inside .venv.
local = ROOT / ".venv"
os.environ["JUPYTER_PATH"] = str(local / "share/jupyter")
os.environ["JUPYTER_RUNTIME_DIR"] = str(local / "jupyter-runtime")
os.environ["IPYTHONDIR"] = str(local / "ipython")
os.environ["MPLCONFIGDIR"] = str(local / "matplotlib-cache")
os.environ["PYTHONUTF8"] = "1"
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
for key in ["JUPYTER_RUNTIME_DIR", "IPYTHONDIR", "MPLCONFIGDIR"]:
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
kernel_dir = local / "share/jupyter/kernels/student-c"
kernel_dir.mkdir(parents=True, exist_ok=True)
(kernel_dir / "kernel.json").write_text(json.dumps({
    "argv": [sys.executable, "-X", "utf8", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": "Student C experiment (.venv)", "language": "python",
}), encoding="utf-8")
print("Repository-local kernel configured", flush=True)

import nbformat
from nbclient import NotebookClient

path = ROOT / "notebooks/36120_26SP_AT3_Group06_26150110_experiment.ipynb"
manifest = json.loads((ROOT / "reports/student_c/template_manifest.json").read_text())
nb = nbformat.read(path, as_version=4)
for p in manifest["protected_cells"]:
    assert hashlib.sha256(nb.cells[p["index"]].source.encode()).hexdigest() == p["sha256"]
start = time.monotonic()
status = {"success": False, "execution_runtime": sys.version, "mode": "clean-kernel artifact replay",
          "protected_cells": 34, "training_repeated": False}
try:
    client = NotebookClient(nb, timeout=1800, kernel_name="student-c",
                            resources={"metadata": {"path": str(ROOT)}}, allow_errors=False,
                            on_cell_start=lambda cell, cell_index: print(f"cell {cell_index}", flush=True))
    client.execute()
    errors = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"
              for o in c.outputs if o.output_type == "error"]
    if errors:
        raise RuntimeError(f"Notebook error cells: {errors}")
    status.update(success=True, executed_code_cells=sum(c.cell_type == "code" and c.execution_count is not None for c in nb.cells),
                  stored_error_outputs=0)
except Exception as exc:
    status["error"] = repr(exc)
    raise
finally:
    status["elapsed_seconds"] = time.monotonic() - start
    nbformat.write(nb, path)
    (ROOT / "reports/student_c/notebook_execution.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2), flush=True)
