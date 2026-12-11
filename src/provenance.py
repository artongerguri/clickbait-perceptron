"""Portable fingerprints for the executable experiments and input data."""

import hashlib
from importlib.metadata import version
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parents[1]


def provenance():
    paths = [ROOT / "main.py", *sorted((ROOT / "src").glob("*.py")),
             *sorted((ROOT / "scripts").glob("*.py"))]
    source = hashlib.sha256()
    for path in paths:
        source.update(path.relative_to(ROOT).as_posix().encode())
        source.update(b"\0")
        # Normalize line endings across platforms while retaining comments in the hash.
        source.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in
                     ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib")},
        "dataset_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in sorted((ROOT / "data").glob("webis17_*.csv"))},
        "source_sha256": source.hexdigest(),
        "source_hash_scope": "main.py, src/*.py, scripts/*.py; relative paths and LF-normalized UTF-8 bytes",
    }
