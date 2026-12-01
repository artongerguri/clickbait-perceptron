# Webis-Clickbait-17

The default dataset is the Webis Clickbait Corpus 2017 by Martin Potthast,
Tim Gollub, Matti Wiegmann, Benno Stein, Matthias Hagen, Kristof Komlossy,
Sebastian Schuster, and Erika Patricia Garces Fernandez.

- Dataset and citation: https://webis.de/data/webis-clickbait-17.html
- Official release: https://zenodo.org/records/5530410
- Paper: https://aclanthology.org/C18-1127/
- License: Creative Commons Attribution 4.0 International (CC BY 4.0), as
  specified in the official record's machine-readable metadata.

## Text-only files

| File | Official partition | Posts | Clickbait | File size (bytes) |
|---|---|---:|---:|---:|
| `webis17_train.csv` | `clickbait17-train-170630.zip` | 19,538 | 4,761 | 2,439,814 |
| `webis17_test.csv` | `clickbait17-test-170720.zip` | 18,979 | 4,515 | 2,360,430 |

The two UTF-8 CSVs contain **38,517 objects and four stored attributes** in total,
using 4,800,244 bytes (about 4.58 MiB). The raw files remain unchanged by runtime
cleanup.

| Attribute | Meaning | Role |
|---|---|---|
| `id` | Original post identifier | Join/audit metadata |
| `text` | Space-joined `postText` | Sole model input |
| `clickbait` | Official binary label, 1 or 0 | Prediction target |
| `postTimestamp` | Original publication timestamp | Audit metadata |

The four stored attributes are distinct from the 32 derived linguistic features
used by the perceptrons and the learned TF-IDF vocabulary used by logistic
regression.

Each CSV stores `id`, `text`, `clickbait`, and `postTimestamp`. `text` is the
space-joined `postText` list, with original casing preserved; `clickbait` maps
the supplied `truthClass` values `clickbait` and `no-clickbait` to 1 and 0.
Records and labels are joined by ID. The annotations describe the social-media
news teaser, which may differ from the linked article headline. Article titles,
article bodies, images, timestamps, and IDs are not model features.

The 2017 corpus covers 27 news publishers and uses five human ratings per post.
Annotators rated clickbait strength as 0, 0.33, 0.66, or 1. The release also
provides an aggregated strength score, but this project uses its supplied binary
class rather than deriving a new label from those ratings.
It remains a historical social-media benchmark. The compact challenge JSON does
not provide a publisher identifier, so this project does not claim a
publisher-held-out evaluation.

## Reproduce the conversion

Download the two named ZIPs from the official release, then run:

```bash
python scripts/prepare_webis.py /path/to/clickbait17-train-170630.zip /path/to/clickbait17-test-170720.zip
```

Extracted archive directories also work. The script selects only
`instances.jsonl` and `truth.jsonl`; media and linked articles are unused. The
provided compact CSVs let the normal pipeline run without the large archives.

Official archive MD5 checksums:

- Train: `8f074f3f035393b81a559bfc8bd9a467`
- Test: `ed6cdee7fc4f8e7abbb45da6b162a1a5`

SHA-256 of the derived UTF-8 CSVs (LF line endings):

- Train: `ada9a616005c2aa3dcdd7e04a1eb1089a3d0f3a7969ac9bb650296b1cc635f6c`
- Test: `ea7559489c97a0a6bb20ed9bcdf90d228149d64d387e29468e97fa481c9e8b88`

## Fixed training cleanup

Keep the official partition boundaries. Before fitting any model, normalize
text using the project's Unicode/whitespace cleaning and lowercase it for
duplicate matching only. Remove 54 empty training posts, 737 training rows whose
nonempty normalized text occurs in test inputs, and 288 further repeated
training texts (keep the first occurrence). This leaves **18,459 training
posts**, including 4,282 clickbait posts.

The matching policy consults test input text, never test labels. It removes
training examples rather than changing the test population. All **18,979 test
posts** are retained, including 66 with empty text. Thus this is a documented
training-cleaned variant of the published benchmark, rather than an exact
reproduction of the original challenge training setup. `results/metrics.json`
records the cleanup counts and data fingerprints on every run.

The raw training partition has 412 repeated nonempty normalized text rows,
including 67 text groups with different binary labels. The complete test
partition has 390 repeated nonempty text rows and 45 groups with differing
labels. Identical text can accompany different images, so these are text-level
duplicates rather than necessarily identical complete posts. The conservative
cleanup rule is independent of those labels; the complete test set is retained.

`clickbait_data.csv` is the previous Stop Clickbait headline corpus, retained
for historical reference. It is not loaded by the default pipeline; the earlier
97.50% headline result does not describe the Webis benchmark.
