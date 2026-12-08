# Methods and experimental decisions

The executable code, checked-in JSON and generated paper tables describe the same fresh revision.
The experiments remain exploratory: official test results were inspected during earlier development.
Re-execution and fully nested automatic selection cannot undo possible historical human adaptation.

## Task and fixed pipelines

Inputs are English social-media news teasers, using Webis `postText`, and targets are supplied binary
`truthClass` labels. Only text enters the models. The assigned headline title does not imply that
linked article titles or bodies are used. Detecting clickbait presentation does not assess factual truth.

`main.py` evaluates three previously specified fixed recipes, plus a majority-class baseline:

| Pipeline | Representation | Fitting and decision |
|---|---|---|
| Reference | 32 standardized custom cues | Ordinary averaged perceptron, score > 0 |
| Log-scaled | 32 cues, log1p, standardization | Ordinary averaged perceptron, training-calibrated cutoff |
| Text comparator | Word 1?2 + character 3?5 TF-IDF | Balanced logistic regression, C=1 |

These compare complete pipelines. The feature extractor, classifier, weighting, decision rule and
number of fitting posts differ. The matched representation study below addresses that confounding.
The fresh configuration search does not retroactively change these fixed reference recipes.

## Preprocessing and exact representations

Custom features apply Unicode NFKC, normalize configured apostrophe variants, and collapse whitespace.
Tokens use `[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*`, retaining internal apostrophes and hyphens. Case-preserving
tokens supply capitalization cues; lowercase copies supply lexical matching. Punctuation is counted
from the cleaned string. This ASCII-oriented tokenizer has limited coverage of accented and other
non-English words. Emoji remain in the string without an explicit semantic emoji feature.

The 32 named cues cover numbers/listicles, pronouns, forward references, phrase rules, questions,
superlatives/intensifiers, punctuation, length, capitalization, slang, affect words and stopword ratio.
Counts, booleans and ratios are defined in [features.py](../src/features.py). Empty text maps to zeros
before scaling. A phrase count counts distinct matching lexicon entries, not repeated occurrences;
overlapping entries can each contribute. Feature values are cues, never manually assigned predictions.

The TF-IDF factory is shared by final models and research. Word unigrams/bigrams and character
`char_wb` 3?5 grams each lowercase, strip Unicode accents, use sublinear term frequency and retain up
to 20,000 terms. Each branch uses default smooth IDF and its own L2 normalization, followed by
concatenation. Vocabulary and IDF fit only the relevant fitting subset. The word-only representation
uses the word branch alone. The vectorizer tokenizer is independent of the custom tokenizer.

The interaction representation expands raw custom values with `PolynomialFeatures(degree=2,
interaction_only=True, include_bias=False)`, then standardizes the resulting 528 columns. Log custom
representations apply `log1p` before standardization. For binary cues the log transform is a constant
rescaling canceled by standardization, apart from rounding. It changes the spacing of larger counts.

The phrase ablation removes both `clickbait_phrase_count` and `has_clickbait_phrase` before log1p and
scaling; all 30 other columns remain exactly unchanged. The hybrid concatenates the two TF-IDF branches
and 32 log-standardized custom columns, with no additional branch normalization or weight tuning.
Relative branch scaling is therefore part of the evaluated hybrid recipe.

## Manual feature provenance

All hand-defined word lists are manual hypotheses. Git first records the phrase list in commit
`eedc7ecbb0ff1355afbadebd7e5886deecaa80c1`, dated 4 November 2026. The Webis migration is recorded
in `c012db7269b9c25659425a422f3721c9bf67210a`, dated 1 December 2026. Commit timing provides
history, not proof of when or from what material the list was conceived.

No external source or contemporaneous construction procedure is documented, so original provenance
and independence from historical evaluation feedback are unknown. We do not invent a citation or
claim that the list was independently designed. `results/feature_provenance.json` publishes the exact
public lexicons and a canonical JSON SHA-256 fingerprint. The artifact is frozen for the recorded runs;
the fingerprint identifies its content rather than establishing its independence.

Removing the two phrase columns measures sensitivity to those rules. It cannot prove the remaining
30 cues were independently designed, establish absence of historical leakage, or restore a pristine test set.

## Perceptron mathematics

Map the two labels to y in {-1,+1}. Initialize w, b and averaging caches u, beta to zero, and c=1.
With score s=w?x+b, update on y*s <= 0:

```text
delta = learning_rate * sample_weight * y
w += delta * x
b += delta
u += c * delta * x
beta += c * delta
```

Advance c after every example, including non-updates. Return `w_avg = w - u/c` and
`b_avg = b - beta/c`. This equals the explicit mean of the initial zero parameters and each
post-example parameter state. Dense matrices and canonical CSR rows use the same rule. Sparse rows
sum duplicate indices first. Ordinary candidates and the fixed perceptrons use sample weight 1.
Balanced research candidates use `n_fit / (2 * fitting_class_count)`, estimated only from fitting labels.
The learning rate is 1. Each epoch shuffles using NumPy's seed-42 generator in canonical runs.

Stop at the epoch budget or after an epoch with no updates. The latter establishes separation by
running parameters, not necessarily by their finite average. Perceptron convergence requires linear
separability, which is not assumed for clickbait. Zero-margin examples trigger updates even when a
prediction's tie-breaker agrees with the label; plots therefore report updates, not mistakes.

The fixed reference predicts positive at score > 0. Calibrated research and log-scaled pipelines use
raw score >= cutoff and expose raw score minus cutoff. Scores are unbounded margins, not probabilities.
A cutoff changes the decision intercept while preserving the perceptron weight-learning algorithm.

## Data boundaries

The official training release has 19,538 posts. Fixed text-only cleanup removes 54 empty posts,
737 rows matching nonempty normalized test text, and 288 other repeated training texts, keeping the
first occurrence. This leaves 18,459 posts, 4,282 positive. The policy uses test inputs and changes
the published training benchmark; it never uses held-out labels. All 18,979 test rows remain, including
66 empty texts. Exact normalized duplicates cannot cross training folds after this cleanup. Near-duplicate
stories, publisher overlap and image-dependent label conflicts remain possible. See [data](../data/README.md).

The fixed log-scaled pipeline splits cleaned training 80/20, stratified with seed 42. Only 14,767 posts
fit the scaler and weights; 3,692 choose the F1 cutoff. The reference and logistic comparator fit all
18,459. Cutoff candidates are distinct calibration scores plus zero. F1 ties within 1e-12 prefer the
cutoff nearest zero, then the larger cutoff. Scaler and weights remain frozen afterwards. An all-negative
cutoff is unnecessary for this objective because, with both classes present, all-positive F1 exceeds zero.

## Fresh executable search

Run `python scripts/run_research.py`. The previous prototype JSON had no complete executable procedure;
its scores are superseded. The new code explicitly defines a fresh experiment over the documented
candidate space and does not claim to reconstruct undocumented prototypes or their split construction.

For the full cleaned training population, first reserve 20% as development using `train_test_split`
with stratification and seed 42, then reserve 25% of the remaining rows as calibration with the same
seed and stratification. Counts are 11,075 fitting, 3,692 calibration and 3,692 development. Every
configuration shares these indices. Index hashes, class counts, package versions, data/source hashes,
thresholds, complete metrics and every candidate are retained in `results/optimization_search.json`.

The 20 candidates combine five representations (raw custom, log custom, word TF-IDF, word+character
TF-IDF, interaction expansion), ordinary/balanced updates, and 10/30 epochs. Each learned transform
and update-weight calculation sees fitting data only. Calibration labels choose that frozen model's
cutoff. Development F1 alone selects the candidate. Ties within 1e-12 prefer ordinary updates, fewer
columns, fewer epochs, then representation name. The rule was fixed for this executable revision
before its fresh run, not historically preregistered. The old 0.005 post-hoc tolerance is not used.

## Matched study and fully nested validation

`results/representation_study.json` compares custom, log custom, log custom without both phrase columns,
word+character TF-IDF, and hybrid features. All use the same 60/20/20 indices, ordinary averaged
perceptron, 30 epochs, and a cutoff independently calibrated for each fitted representation. This
isolates the stated representation pipelines and measures phrase sensitivity on one development split.
It is descriptive; those extra candidates are not part of nested automatic selection.

`results/nested_validation.json` evaluates the complete 20-candidate automatic procedure. Five outer
stratified seed-42 folds each repeat the full search inside their own training portion. The selected
configuration is then refitted and calibrated on an 80/20 split of that outer-training portion and
is evaluated once on outer-validation posts. Learned vocabulary, scaling, class weights, configuration
and cutoff never use outer-validation posts. Each fold retains every inner candidate and selected recipe.

`metrics.json` also reports five-fold CV of the three fixed recipes. That evaluates a different procedure;
only its log-scaled recipe's cutoff selection is nested. It must not be described as selection-aware CV.
Fold SDs describe variation rather than confidence intervals. No statistical significance is asserted.
The full training population and official test results were inspected historically. Correct current
fitting boundaries, nested automatic selection and ablation do not remove possible human adaptation.
All reported scores remain exploratory. Independent confirmation requires fresh data after
freezing all choices, including feature definitions and candidate space.

## Artifacts, verification and paper generation

Run the default research runner, then `python main.py`, `python scripts/verify_results.py`,
`python scripts/update_report.py`, and the paper builder. The verifier runs the whole test suite,
checks saved-model metrics and all source/data fingerprints, and requires an in-memory removal of
averaging to fail its numerical tests. Tests include hand-calculated weights and bias, explicit
snapshot averaging, non-update steps, weighted sparse inputs, phrase ablation, and selection/calibration
boundaries. The fresh verification JSON records the actual passing test count.

Source hashes cover `main.py`, `src/*.py` and `scripts/*.py`, with normalized LF bytes and relative
paths. All research JSON and main metrics must share the same fingerprint before public tables are
generated. This avoids a Windows checkout's line-ending conversion masquerading as a code change.
Runtime package versions are recorded; rerun after changes instead of assuming identical floating-point output.

`docs/generated_results.tex` and the README are generated from verified JSON. The paper uses its
numeric macros and table definitions. Handwritten prose explains the experiment; numerical values
are not copied from an obsolete prototype record. The build guide requires visual inspection of the compiled PDF.

The saved model is the fixed log-scaled pipeline, including preprocessing and cutoff. Weight, stability,
training-progress and example explanation artifacts describe the separate full-training reference.
Coefficients and contribution decompositions are conditional descriptions, not causal effects. Fit
times are single-run wall times, include extraction and inner calibration where applicable, and exclude
outer validation and research. The 32-column dense training matrix occupies about 4.51 MiB, not total memory.

Use the saved raw-text pipeline directly:

```python
import joblib
model = joblib.load("results/perceptron.joblib")
model.predict(["You won't believe these amazing tricks!"])
```
