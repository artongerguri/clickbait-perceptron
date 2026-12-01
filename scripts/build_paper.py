"""Compile the IEEE LaTeX paper with Tectonic, preserving the previous PDF on failure."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PDF_NAME = "Perceptron-Based Text Classification for Detecting Clickbait Headlines.pdf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tectonic", default="tectonic", help="Tectonic executable name or path")
    args = parser.parse_args()
    executable = shutil.which(args.tectonic)
    if executable is None:
        parser.error("Tectonic was not found; install it or supply --tectonic PATH. See docs/README.md.")
    with tempfile.TemporaryDirectory(prefix="clickbait-paper-") as build:
        subprocess.run(
            [str(Path(executable).resolve()), "--keep-logs", "--outdir", build, "paper.tex"],
            cwd=ROOT / "docs", check=True,
        )
        destination = ROOT / "docs" / PDF_NAME
        shutil.copyfile(Path(build) / "paper.pdf", destination)
        print(f"Paper written to {destination}")


if __name__ == "__main__":
    main()
