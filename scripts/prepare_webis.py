"""Convert the official Webis-Clickbait-17 ZIPs to compact text-only CSVs.

Usage: python scripts/prepare_webis.py TRAIN_ZIP TEST_ZIP
Extracted archive directories are also accepted. No media or article content is
used. Labels belong to postText, not to the linked article's targetTitle.
"""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"clickbait": 1, "no-clickbait": 0}
FIELDS = ["id", "text", "clickbait", "postTimestamp"]


@contextmanager
def member(source, name):
    """Open exactly one named JSONL member without extracting ZIP paths."""
    source = Path(source)
    if source.is_dir():
        matches = [source / name] if (source / name).is_file() else list(source.rglob(name))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {name} in {source}")
        with matches[0].open("rb") as stream:
            yield stream
    else:
        with zipfile.ZipFile(source) as archive:
            matches = [n for n in archive.namelist() if Path(n).name == name]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {name} in {source}")
            with archive.open(matches[0]) as stream:
                yield stream


def convert(source, destination):
    # Join by ID because posts and annotations can appear in different orders.
    with member(source, "truth.jsonl") as stream:
        labels = {}
        for line in stream:
            record = json.loads(line)
            identifier = str(record["id"])
            if identifier in labels:
                raise ValueError(f"Duplicate label ID: {identifier}")
            labels[identifier] = LABELS[record["truthClass"]]
    rows, seen = [], set()
    with member(source, "instances.jsonl") as stream:
        for line in stream:
            record = json.loads(line)
            identifier = str(record["id"])
            if identifier in seen:
                raise ValueError(f"Duplicate post ID: {identifier}")
            seen.add(identifier)
            fragments = record["postText"]
            if not isinstance(fragments, list) or not all(isinstance(t, str) for t in fragments):
                raise ValueError(f"Invalid postText for {identifier}")
            rows.append({"id": identifier, "text": " ".join(fragments),
                         "clickbait": labels[identifier],
                         "postTimestamp": record.get("postTimestamp", "")})
    if seen != set(labels):
        raise ValueError("Post and label IDs must match one-to-one")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {"n_samples": len(rows), "n_clickbait": sum(r["clickbait"] for r in rows),
            "empty_texts": sum(not r["text"].strip() for r in rows),
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_archive", type=Path)
    parser.add_argument("test_archive", type=Path)
    args = parser.parse_args()
    for partition, source in (("train", args.train_archive), ("test", args.test_archive)):
        path = ROOT / "data" / f"webis17_{partition}.csv"
        print(partition, json.dumps(convert(source, path)))


if __name__ == "__main__":
    main()
