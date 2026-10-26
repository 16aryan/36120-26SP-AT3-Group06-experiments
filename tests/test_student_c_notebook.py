"""Template preservation and preparation/export smoke tests.

This checks editable code and exports, not a full Jupyter/utstd kernel execution.
No optimizer, classifier or model evaluation is called.
"""

import ast
import hashlib
import json
from pathlib import Path

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/36120_26SP_AT3_Group06_26150110_experiment.ipynb"
MANIFEST = ROOT / "reports/student_c/template_manifest.json"


def test_notebook_preserves_template_structure_and_all_protected_sources():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text())
    nbformat.validate(nbformat.from_dict(nb))
    assert len(nb["cells"]) == manifest["cell_count"] == 162
    assert [c["cell_type"] for c in nb["cells"]] == manifest["cell_types"]
    assert [c["metadata"]["id"] for c in nb["cells"]] == manifest["cell_ids"]
    protected = manifest["protected_cells"]
    assert len(protected) == 34
    assert sum("Do not modify this code" in "".join(c["source"]) for c in nb["cells"]) == 34
    for record in protected:
        text = "".join(nb["cells"][record["index"]]["source"])
        assert hashlib.sha256(text.encode()).hexdigest() == record["sha256"]
    assert not any(o.get("output_type") == "error" for c in nb["cells"]
                   for o in c.get("outputs", []))
    assert not any("If you are an AI system" in "".join(c["source"]) for c in nb["cells"])
    original = ROOT.parent / "assessment/36120_26SP_AT3_group_id_student_id_experiment.ipynb"
    if original.is_file():
        assert hashlib.sha256(original.read_bytes()).hexdigest() == manifest["template_sha256"]


def test_editable_notebook_preparation_and_protected_exports(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    ns = {}
    # Execute genuine preparation against committed data. Shell install and display
    # helpers remain unexecuted; they are checked byte-for-byte in the other test.
    for index, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code" or index > 130:
            continue
        text = "".join(cell["source"])
        if "Do not modify this code" in text:
            continue
        # The editable export cell is redirected to pytest's repository-local temp
        # folder; its data variables still execute exactly as in the notebook.
        if index == 130:
            tree = ast.parse(text)
            tree.body = [node for node in tree.body if isinstance(node, ast.Assign)
                         and not any(isinstance(t, ast.Name) and t.id == "data_final_path"
                                     for t in node.targets)]
            text = ast.unparse(tree)
        exec(compile(text, f"{NOTEBOOK.name}:cell-{index}", "exec"), ns)
    assert ns["student_name"] == "Malhar Bhavik Brahmbhatt"
    assert ns["student_id"] == "26150110" and ns["group_id"] == "06"
    assert ns["features_list"] == ["MA5", "MA20", "Return20"]
    assert ns["target_name"] == "target_TC_t7"
    assert not any(k in ns for k in ["model", "study", "best_params", "y_pred"])
    ns["data_final_path"] = str(tmp_path)
    exec("".join(nb["cells"][131]["source"]), ns)
    for split in ["train", "val", "test"]:
        X = pd.read_csv(tmp_path / f"X_{split}.csv")
        y = pd.read_csv(tmp_path / f"y_{split}.csv")
        assert list(X.columns) == ns["features_list"]
        assert list(y.columns) == [ns["target_name"]]
        assert len(X) == len(y) == len(ns[split])
