"""Execute the filled official notebook with the project Python 3.12 kernel."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "notebooks/36120_26SP_AT3_Group06_StudentD_24998534_experiment.ipynb"
notebook = nbformat.read(PATH, as_version=4)
client = NotebookClient(notebook, kernel_name="uts-at3-student-d", timeout=180,
                        resources={"metadata": {"path": str(ROOT)}})
client.execute()
nbformat.write(notebook, PATH)
print("Executed", PATH, "code cells", sum(c.cell_type == "code" for c in notebook.cells))
