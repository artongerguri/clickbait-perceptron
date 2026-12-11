"""Regenerate the training-only search, matched study and fully nested validation."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_benchmark
from src.provenance import provenance
from src.research import run_nested_validation, run_representation_study, run_search
from src import features


def feature_provenance():
    import hashlib
    # Sort sets for a repeatable fingerprint and preserve the order of phrase lists.
    lexicons = {name: sorted(value) if isinstance(value, set) else value
                for name, value in vars(features).items()
                if name.isupper() and not name.startswith("_") and isinstance(value, (set, list))}
    encoded = json.dumps(lexicons, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    return {"status": "Manual hypotheses; external source and original construction procedure are undocumented. Independence from historical evaluation feedback is unknown.",
            "first_phrase_list_commit": "eedc7ecbb0ff1355afbadebd7e5886deecaa80c1",
            "first_recorded_date": "2026-11-04",
            "webis_migration_commit": "c012db7269b9c25659425a422f3721c9bf67210a",
            "webis_migration_date": "2026-12-01",
            "lexicons_sha256": hashlib.sha256(encoded).hexdigest(),
            "hash_encoding": "JSON sorted keys, sorted sets, preserved phrase-list order, ASCII, compact separators",
            "lexicons": lexicons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train, _, labels, _, audit = load_benchmark()
    metadata = {"provenance": provenance(), "data_audit": audit,
                "evaluation_status": "Exploratory: this corpus and its official test results were previously inspected. No fresh-independent-test claim."}
    def write(name, value):
        (args.output_dir / name).write_text(json.dumps({**metadata, **value}, indent=2) + "\n", encoding="utf-8")
    progress = lambda message: print(message, flush=True)
    write("feature_provenance.json", feature_provenance())
    write("optimization_search.json", run_search(train, labels, seed=args.seed, progress=progress))
    write("representation_study.json", run_representation_study(train, labels, seed=args.seed, progress=progress))
    write("nested_validation.json", run_nested_validation(train, labels, seed=args.seed,
                                                           folds=args.folds, progress=progress))
    print(f"Fresh research records written to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
