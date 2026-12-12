"""Verify fresh artifacts, run the suite, and prove averaging removal is detected."""

import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
from src.data_loader import load_benchmark
from src.experiments import evaluate_model
from src.provenance import provenance


def main():
    records = {name: json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))
               for name in ("metrics", "optimization_search", "representation_study",
                            "nested_validation", "feature_provenance")}
    expected = provenance()
    for name, record in records.items():
        if record["provenance"] != expected:
            raise AssertionError(f"Regenerate {name}: executable/data provenance differs")
    _, test, _, labels, _ = load_benchmark()
    measured = evaluate_model(joblib.load(ROOT / "results/perceptron.joblib"), test, labels)
    for key, value in measured.items():
        assert records["metrics"]["tuned_perceptron"][key] == value, key
    completed = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT,
                               text=True, capture_output=True, check=True)
    print(completed.stdout, end="")
    count = int(re.search(r"(\d+) passed", completed.stdout).group(1))
    # Disable averaging in a child process to check that the tests catch the error.
    mutation = """
from pathlib import Path
import pytest
import src.perceptron as module
source = Path('src/perceptron.py').read_text(encoding='utf-8')
source = source.replace('w_eff = w - u / counter', 'w_eff = w.copy()')
source = source.replace('b_eff = b - beta / counter', 'b_eff = b')
exec(compile(source, 'src/perceptron.py', 'exec'), module.__dict__)
raise SystemExit(pytest.main(['-q', 'tests/test_perceptron.py::TestAveragingArithmetic']))
"""
    broken = subprocess.run([sys.executable, "-c", mutation], cwd=ROOT,
                             text=True, capture_output=True)
    if broken.returncode != 1 or not re.search(r"\d+ failed", broken.stdout):
        raise AssertionError("Averaging-removal mutation was not detected by numerical tests")
    report = {"provenance": expected, "tests_passed": count,
              "averaging_removal_mutation_detected": True,
              "saved_pipeline_test_metrics_match": True,
              "all_result_source_and_dataset_fingerprints_match": True,
              "evaluation_status": "Exploratory; verification does not establish an untouched evaluation or lexicon provenance."}
    (ROOT / "results/verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Verified artifact fingerprints, saved-model metrics and averaging mutation detection.")


if __name__ == "__main__":
    main()
