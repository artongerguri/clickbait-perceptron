"""Protect the official split and verify input-only training deduplication."""

import csv
import json
import zipfile

import numpy as np
import pytest

from scripts.prepare_webis import convert
from src.data_loader import load_benchmark, load_dataset


def write_posts(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "text", "clickbait", "postTimestamp"])
        writer.writerows([*row, ""] for row in rows)


def test_cleanup_uses_text_only_and_preserves_the_complete_test_set(tmp_path):
    train, test = tmp_path / "train.csv", tmp_path / "test.csv"
    write_posts(train, [("1", "Original post", 0), ("2", "original POST", 0),
                        ("3", "Shared text", 1), ("4", "", 1),
                        ("5", "A different post", 1)])
    write_posts(test, [("6", "SHARED TEXT", 1), ("7", "", 0)])
    texts, heldout, labels, _, audit = load_benchmark(train, test)
    assert list(texts) == ["Original post", "A different post"]
    assert list(heldout) == ["SHARED TEXT", ""]
    assert audit["removed_empty_train_posts"] == 1
    assert audit["removed_train_posts_matching_test_text"] == 1
    assert audit["removed_repeated_train_posts"] == 1
    write_posts(test, [("6", "SHARED TEXT", 0), ("7", "", 1)])
    changed = load_benchmark(train, test)
    np.testing.assert_array_equal(texts, changed[0])
    np.testing.assert_array_equal(labels, changed[2])


def test_loader_rejects_fractional_labels_instead_of_truncating(tmp_path):
    path = tmp_path / "posts.csv"
    write_posts(path, [("1", "Some text", 0.5), ("2", "Other text", 1)])
    with pytest.raises(ValueError, match="binary labels"):
        load_dataset(path)


def test_official_partition_ids_must_not_overlap(tmp_path):
    train, test = tmp_path / "train.csv", tmp_path / "test.csv"
    write_posts(train, [("1", "Training", 0)])
    write_posts(test, [("1", "Testing", 1)])
    with pytest.raises(ValueError, match="disjoint"):
        load_benchmark(train, test)


def test_archive_conversion_joins_by_id_and_uses_post_text(tmp_path):
    path, output = tmp_path / "corpus.zip", tmp_path / "posts.csv"
    instances = [{"id": "b", "postText": ["A", "teaser"], "targetTitle": "Different title"},
                 {"id": "a", "postText": []}]
    truth = [{"id": "a", "truthClass": "no-clickbait"},
             {"id": "b", "truthClass": "clickbait"}]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("corpus/instances.jsonl", "\n".join(map(json.dumps, instances)))
        archive.writestr("corpus/truth.jsonl", "\n".join(map(json.dumps, truth)))
    result = convert(path, output)
    texts, labels = load_dataset(output)
    assert list(texts) == ["A teaser", ""]
    assert list(labels) == [1, 0]
    assert result["empty_texts"] == 1
