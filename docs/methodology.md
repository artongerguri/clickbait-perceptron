# Methods and experimental decisions

This guide explains the implemented NLP pipeline and the choices behind the
reported results. The [README](../README.md) contains the main score tables;
[data/README.md](../data/README.md) specifies the dataset and cleanup policy.

## Task and representations

The input is an English social-media news teaser. The output is its supplied
binary clickbait class. The perceptron receives numeric features rather than
raw strings, so feature extraction is part of the classifier pipeline.
Manually defined features do not mean manually assigned predictions: training
learns their weights and intercept from labeled examples.

There are **three trained pipelines**, plus a majority-class reference that
always predicts non-clickbait. The first two share one custom NumPy averaged
perceptron implementation. The third uses scikit-learn logistic regression.

| Pipeline | Representation | Learning and decision rule |
|---|---|---|
| Reference perceptron | 32 standardized linguistic features | Averaged perceptron; score > 0 |
| Optimized perceptron | The same 32 features, `log1p`, standardization | Averaged perceptron; raw score >= training-selected cutoff |
| Text baseline | Word 1–2 gram and character 3–5 gram TF-IDF | Class-balanced logistic regression |

The model type and representation are separate choices. A perceptron can use
TF-IDF, and logistic regression can use engineered features. We tried sparse
TF-IDF perceptrons during development; their results did not justify replacing
the compact engineered representation in the final perceptron.

## Tokenization, linguistic cues, and n-grams

For engineered features, `src/preprocessing.py` applies Unicode NFKC, normalizes
configured apostrophe variants, and collapses whitespace. Its word regex is
`[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*`: letters/digits form tokens, with internal
apostrophes and hyphens retained. For example, `You won't believe these tricks!`
becomes `You`, `won't`, `believe`, `these`, `tricks`. A lowercase copy supports
lexical matching; the case-preserving tokens support capitalization features.
The ASCII-oriented regex has limited coverage of accented and non-English words.

The 32 derived features cover numeric/listicle cues, first/second-person
pronouns, demonstratives and forward references, a curated phrase lexicon,
question structure, superlatives and intensifiers, punctuation, length,
capitalization, slang, affect words, and a stopword ratio. Features include
counts, ratios and binary indicators. Empty text maps to an all-zero feature
vector before scaling. The exact names and definitions are in
[src/features.py](../src/features.py).

A final `?` is one cue among 32; it does not determine the label by itself.
Curated expressions such as `you need to` capture selected multiword patterns.
The text baseline additionally learns a vocabulary of word unigrams/bigrams
and character 3–5 grams within word boundaries (`char_wb`). For `you need these
tricks`, the word bigrams are `you need`, `need these`, and `these tricks`.
Its tokenizer is the vectorizer's default tokenizer, not the engineered regex;
for example, contractions can be split differently.

Each TF-IDF branch lowercases, normalizes accents, uses sublinear term frequency
(`1 + log(tf)` for positive counts), and retains at most 20,000 terms. Each
branch receives its own L2 normalization before concatenation. Vocabulary and
IDF statistics are learned only from the relevant fitting data. The fitted
baseline has 40,000 terms in total and uses `C=1`, `liblinear`, balanced class
weights, seed 42, and at most 1,000 optimization iterations.

## Perceptron learning and averaging

Encode the binary class as `y` in {-1,+1}. For a transformed feature vector `x`,
the score is `w·x + b`. Start `w`, `b`, and the averaging caches at zero. With
learning rate 1, update when `y*(w·x+b) <= 0`:

```text
w = w + y*x
b = b + y
u = u + counter*y*x
beta = beta + counter*y
```

The counter starts at 1 and advances after **every** example, including examples
that do not trigger an update. Prediction uses `w_avg = w - u/counter` and
`b_avg = b - beta/counter`; this cache convention includes the initial zero
state. Training shuffles each epoch with NumPy's seed-42 generator and runs up
to 30 epochs, stopping early if an epoch has no updates. A zero-margin event
triggers an update even when a chosen tie-breaking prediction happens to match
the class, so update counts are not simply prediction-error counts.

The reference predicts clickbait only for a strictly positive score. The
optimized wrapper predicts clickbait for `raw_score >= cutoff`, returning
`raw_score - cutoff` as its public decision score. These are unbounded margins,
not probabilities. See [src/perceptron.py](../src/perceptron.py) and
[src/threshold.py](../src/threshold.py).

## What we tried and why we retained the selected model

The earlier Stop Clickbait corpus gave 97.50% accuracy on a 6,400-headline test
set, but only 50.17% after sentence casing. That prompted a switch to an
established annotated corpus with an official split and explicit robustness
checks. The old accuracy is historical motivation, not a comparable Webis result.
Kaggle and UCI were recommended sources in the course brief; using the original
Webis release preserves its provenance and published benchmark connection.

An initial training-only feasibility pilot compared light cleaning, lowercasing,
emoji removal, mention removal, and cutoff selection. It did not establish a
clear benefit from deleting emoji or lowercasing every engineered input. Its
split and prototypes differ from the later screen, so its scores should not be
mixed into a controlled final ablation. We did not conduct a full stemming,
lemmatization, or stopword-removal study. We retained pronouns and function
words because they supply features; keeping them is a design choice rather
than proof that removing them is always harmful.

The later [20-candidate screen](../results/optimization_search.json) used one
fixed stratified 60/20/20 split of the cleaned training set: 11,075 examples for
fitting, 3,692 for cutoff calibration, and 3,692 for development comparison.
It combined five representations, ordinary or class-balanced updates, and
10 or 30 epochs. Each representation's learned transformations used only the
fitting subset; its cutoff used only calibration labels.

| Choice | Evidence and decision |
|---|---|
| Raw 32 cues | Best development F1 0.6040; retained as the reference representation. |
| `log1p` on 32 cues | Best development F1 0.6142; compresses large counts/lengths while retaining the small feature set. Applied to every nonnegative cue, including binary ones, before scaling. |
| Word TF-IDF perceptron | Best development F1 0.5791; omitted from the final runtime. |
| Word + character TF-IDF perceptron | Best development F1 0.5912; omitted from the final runtime. The logistic-regression comparator uses this representation successfully. |
| Pairwise feature products | 528 total features; best development F1 0.6062, adding complexity without improving on log-scaled cues. |
| Balanced updates | The best log-scaled candidate used balanced updates and 10 epochs, F1 0.6142. Ordinary updates and 30 epochs reached 0.6130 with higher accuracy, so we preferred the simpler learner for a 0.0012 F1 difference. |
| Separate cutoff | Retained to align the decision rule with minority-class F1. On the same frozen final optimized fit, test F1 is 0.6209 at zero and 0.6299 at the selected cutoff. |

The recorded selection admitted candidates within 0.005 F1 of the best; we do
not claim this tolerance was registered before seeing development results.
The log transform and cutoff change together distinguish the final optimized
pipeline from the reference, so their full difference is not a one-factor
ablation. The same-fit zero-cutoff comparison isolates only the cutoff effect.

For a binary cue, `log1p` merely rescales 0/1 to 0/ln(2), and the subsequent
standardization cancels that constant factor apart from floating-point rounding.
The transform changes the relative spacing of larger counts and lengths.

Aggressive text deletion was not needed. Emoji remain in the cleaned string,
but are not word tokens in the engineered tokenizer. Preserving them is not
equivalent to providing an explicit semantic emoji feature. The TF-IDF baseline
performs its own lowercasing inside its vectorizers; it does not call the
engineered cleaning function.

## Fitting, validation, and limits on inference

Training cleanup uses normalized input text to remove empty, overlapping, and
repeated training examples. Test input text informs overlap removal; test
labels do not. All 18,979 test rows remain. The data guide records exact counts
and the differences from the original challenge protocol.

The final optimized model makes a stratified 80/20 split of the 18,459 cleaned
training posts. Only 14,767 fit the scaler and weights; 3,692 select cutoff
**-3.821242334632151** by maximizing clickbait F1. Candidate thresholds include
distinct calibration margins and zero. Equal F1 values within `1e-12` prefer
the cutoff closest to zero, then the larger cutoff. Scaler and weights remain
frozen afterwards: refitting would change the margin scale. The reference and
logistic regression fit all 18,459 training posts.

Five paired stratified outer folds provide descriptive training-population
validation. A fresh pipeline fits in every fold, with the optimized model's
inner 80/20 split confined to that fold's training portion. Cutoff selection
is nested; the earlier 20-candidate configuration search is not repeated inside
the outer folds. These folds reuse the population used for development, and
their standard deviations are not confidence intervals or significance tests.

The official test set was inspected in earlier development rounds. This
round's settings and cutoff did not use its labels for selection, but the
reported test results remain exploratory follow-up. They do not establish
transfer to a new publisher, current news, or another language.

Clickbait F1 is the main metric because only 23.79% of test posts are positive.
Always predicting non-clickbait already gives 76.21% accuracy and zero clickbait
F1. We also report precision, recall, macro-F1, ROC-AUC, average precision and
confusion counts. Casing interventions keep all models and thresholds frozen.
The baseline's identical predictions follow from its lowercase representation
under these interventions; they do not establish general robustness.

## Code organization, tests, and artifacts

| Location | Responsibility |
|---|---|
| `src/data_loader.py`, `scripts/prepare_webis.py` | CSV loading, fixed cleanup, archive conversion |
| `src/preprocessing.py`, `src/features.py` | Normalization, tokenization, 32 linguistic cues |
| `src/perceptron.py`, `src/threshold.py` | Custom learner, averaging, separate cutoff selection |
| `src/models.py` | The three raw-text pipelines |
| `src/evaluate.py`, `src/experiments.py` | Metrics, paired folds, frozen casing checks |
| `src/interpret.py` | Reference-model weights, stability and illustrative explanations |
| `main.py` | Run orchestration and artifact export |
| `tests/` | 207 automated checks at the documented revision |

Tests cover small known learning problems, the averaging cache convention,
input validation, empty text, token/phrase boundaries, duplicate cleanup,
disjoint fitting/calibration data, scaler fitting boundaries, threshold ties,
metrics, casing behavior, end-to-end execution and serialized predictions.
Run `python -m pytest -q`; the tests use small fixtures rather than requiring
the complete development search.

Simplification consolidated shared loops and feature extraction, removed
discarded search prototypes and unused helpers, and retained validation at
public interfaces. Before/after checks found identical complete feature
matrices and final decision scores. This reduces maintenance work without
claiming a new predictive improvement. The archived search contains candidate
scores and settings; `main.py` reproduces the three final models, not that
discarded search implementation.

`results/perceptron.joblib` stores the **optimized** raw-text pipeline. Weight,
stability, convergence, and per-post explanation artifacts describe the
separate full-training **reference** fit. Their coefficients describe
conditional score contributions among correlated cues, not causal effects.
`metrics.json` records data/source hashes and package versions. After a
dependency update, rerun the tests and experiments before expecting identical
numeric output; the recorded versions document the reported environment.
