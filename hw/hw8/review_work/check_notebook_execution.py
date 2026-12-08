"""Execute the original notebook in order against an isolated database copy."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

ROOT = Path(__file__).resolve().parents[1]
notebook_path = ROOT / "hw8.ipynb"
database_path = ROOT / "chinook.sqlite"
tracked = [notebook_path, database_path, ROOT / "chinook.sqlite-wal"]
before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked}
notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
namespace = {}
executed = []
original_cwd = os.getcwd()
try:
    with tempfile.TemporaryDirectory(prefix="hw8_readonly_review_") as directory:
        source = sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)
        target = sqlite3.connect(str(Path(directory) / "chinook.sqlite"))
        source.backup(target)
        target.close()
        source.close()
        os.chdir(directory)
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]),
                             f"hw8.ipynb:cell-{index}", "exec"), namespace)
                executed.append(index)
        namespace["con"].close()
finally:
    os.chdir(original_cwd)

torch = namespace["torch"]
model = namespace["LogisticRegression"]()
x = torch.full((1, 6), 10.0)
y = torch.zeros((1, 1))
pred = model(x)
loss = namespace["neg_log"](y, pred)
loss.backward()
logits = x @ model.w.detach() + model.b.detach()
stable_loss = torch.nn.functional.binary_cross_entropy_with_logits(
    logits, y, reduction="sum")

def json_number(value):
    if isinstance(value, float):
        if value != value:
            return "NaN"
        if value == float("inf"):
            return "+Infinity"
        if value == float("-inf"):
            return "-Infinity"
    if isinstance(value, list):
        return [json_number(item) for item in value]
    return value

after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked}
result = {
    "fresh_notebook_execution": "PASS",
    "executed_code_cells_zero_based": executed,
    "code_cell_count": len(executed),
    "original_assertion_cell_count": 7,
    "torch_version": torch.__version__,
    "finite_input_saturation": {
        "x": x.tolist(), "y": y.tolist(),
        "logit": logits.item(), "probability": pred.item(),
        "probability_nll": json_number(loss.item()),
        "weight_gradients": json_number(model.w.grad.tolist()),
        "bias_gradient": json_number(model.b.grad.tolist()),
        "stable_logit_nll": stable_loss.item(),
    },
    "original_files_unchanged": before == after,
    "hashes": after,
}
assert before == after
out = ROOT / "review_work" / "notebook_execution_results.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
               encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
