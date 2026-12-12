<p align="center"><img src="assets/up-logo.png" alt="University of Prishtina" width="150"></p>

# Perceptron-Based Text Classification for Detecting Clickbait Headlines

University of Prishtina “Hasan Prishtina”, Faculty of Electrical and Computer Engineering.  
Master in Computer and Software Engineering, semester III; Natural Language Processing, 2026/27.  
Professor: Prof. Asst. Dr. Mërgim H. HOTI. Students: Arton Gërguri and Jon Klinaku.

A NumPy averaged perceptron classifies English news teasers (`postText`) from Webis-Clickbait-17.
The input may differ from the linked article headline. The task concerns presentation, not factual truth.

## Evaluation status

**All results are exploratory.** Official test results were inspected during earlier development.
Fresh reruns and nested validation cannot undo that historical exposure or establish the original
independence of manual feature design. Independent confirmation requires a fresh dataset evaluated
after freezing the complete procedure. No claim of statistical significance or current-news,
publisher-held-out, or state-of-the-art performance is made.

## Fresh fixed-pipeline results

`main.py` reproduces three previously specified fixed pipelines: standardized 32 custom cues with an
averaged perceptron; the same cues with `log1p` and a training-calibrated perceptron cutoff; and balanced
logistic regression over concatenated word and character TF-IDF. A majority-class baseline needs no fit.

| Fixed pipeline | Accuracy | Precision | Recall | Clickbait F1 |
|---|---|---|---|---|
| Majority class | 76.21% | 0.0000 | 0.0000 | 0.0000 |
| Reference perceptron | 83.40% | 0.6888 | 0.5515 | 0.6125 |
| Log-scaled perceptron | 82.24% | 0.6247 | 0.6352 | 0.6299 |
| TF-IDF LogReg | 81.99% | 0.5966 | 0.7493 | 0.6643 |

These are complete-pipeline comparisons. The learner, representation, weighting and fitting size differ;
they do not isolate the contribution of feature extraction. All 18,979 official test rows are retained.
The tuned model fits 14,767 posts and selects cutoff -3.8212 on 3,692 separate
training posts. Scaler and weights remain frozen. Its same-fit zero-cutoff F1 is 0.6209.
The other two pipelines fit all 18,459 cleaned training posts.

## Reproducible research

`scripts/run_research.py` regenerates a fully specified 20-candidate training-only search, a matched
representation study, and five-fold validation that repeats the complete search within each outer
training fold. It uses the same NumPy perceptron for dense and sparse inputs. Balanced candidates
multiply each update by `n_fit / (2 * class_count_in_fit)`; the averaging clock advances per example.

The old, non-executable prototype scores have been superseded by fresh records from this code.
This is a new reproducible evaluation of the documented candidate space, not a reconstruction of
undocumented prototype details. A fixed stratified 60/20/20 split has 11,075 fitting, 3,692 calibration
and 3,692 development examples. Learned transforms and class weights use fitting data only.

| Representation | Best development F1 |
|---|---|
| Custom features | 0.5854 |
| Log-scaled custom | 0.5880 |
| Word TF-IDF | 0.5510 |
| Word + character TF-IDF | 0.5711 |
| Custom + pairwise products | 0.5911 |

The new search selects **Custom + pairwise products, balanced updates, 10 epochs**, development F1 **0.5911**.
Selection maximizes development F1; ties within `1e-12` prefer ordinary updates, fewer features,
fewer epochs, then representation name. This rule was fixed for this executable revision before
its fresh run; it was not historically preregistered. The three fixed pipelines above remain separate
reference recipes and are not retroactively reselected by this search.

## Matched representation and phrase study

All rows below use identical fitting/calibration/development posts, ordinary averaged-perceptron
updates, 30 epochs, and an individually calibrated F1 cutoff. Custom columns use training-fitted
standardization; log variants apply `log1p` first. TF-IDF is word 1–2 plus `char_wb` 3–5 grams,
with at most 20,000 terms per branch. Hybrid features concatenate TF-IDF and log-scaled custom cues
without extra branch-weight tuning. This study is descriptive and is excluded from nested selection.

| Representation | Features | Development F1 |
|---|---|---|
| Custom features | 32 | 0.5804 |
| Log-scaled custom | 32 | 0.5869 |
| Log custom w/o phrases | 30 | 0.5785 |
| Word + character TF-IDF | 40000 | 0.5492 |
| TF-IDF + log custom | 40032 | 0.6174 |

The phrase ablation removes **both** `clickbait_phrase_count` and `has_clickbait_phrase`, leaving 30 cues.
It measures dependence on those rules; it does not prove the remaining cues have independent provenance.
The phrase list first appears in Git commit `eedc7ec` (4 November 2026), before the Webis migration
`c012db7` (1 December 2026). Its external source and original construction procedure are undocumented.
[Exact lexicons and their fingerprint](results/feature_provenance.json) identify the evaluated artifact,
not its historical independence.

## Fully nested validation

Each outer fold repeats the complete 20-candidate search inside its training portion, then fits
and calibrates the selected recipe on an inner 80/20 split before evaluating outer-validation posts.
The selected procedure has mean clickbait F1 **0.5963 ± 0.0084 fold SD**.
Fold SD is descriptive, not a confidence interval. Historical human adaptation remains possible.
The fixed-pipeline CV results in `metrics.json` evaluate fixed recipes; the separate
[nested record](results/nested_validation.json) evaluates automatic selection. These are different procedures.

## Data and robustness

Training cleanup removes 54 empty posts, 737 rows matching normalized test inputs, and 288 further
repeated training texts. It uses test input text and changes the original training benchmark; it
does not use held-out labels. The [data guide](data/README.md) records provenance, licensing, hashes
and conversion. Prepared CSVs are included. Models use text alone; labels may also reflect attached images.

Custom features retain casing, punctuation and Unicode-normalized text, with an ASCII-oriented word
tokenizer and lowercase lexical matching. Pronouns and function words supply features. No reproducible
full stemming, lemmatization, or stopword-removal study is claimed.

All models remain frozen in capitalization checks. Sentence case lowercases names/acronyms as well;
token-initial capitalization preserves other characters. The log-scaled perceptron's F1 falls to
0.5140 under the latter intervention. Lowercase TF-IDF is invariant to these
specified edits, which does not establish general robustness.

![Frozen-model casing checks](results/figures/capitalization_robustness.png)

## Run, verify and rebuild

```bash
python -m venv .venv
# Activate .venv for your shell.
pip install -r requirements.txt
python scripts/run_research.py
python main.py
python scripts/verify_results.py
python scripts/update_report.py
python scripts/build_paper.py --tectonic .venv/paper-tools/tectonic.exe
```

The paper compiler is optional for model execution; see [build instructions](docs/README.md).
`main.py --no-cv` skips fixed-pipeline CV; the canonical report and verifier require the complete default run.
Research defaults are seed 42, five outer folds, and epoch budgets 10/30. Main also accepts epochs,
seed, folds and output directory. Canonical results use the defaults.

The verification run passed **238 tests**, including hand-calculated and explicit-snapshot
averaging oracles, dense/sparse weighted-update checks and fitting-boundary tests. An in-memory mutation
that removes averaging is required to fail. Saved-pipeline test metrics and all source/data fingerprints
must match before summaries are generated. Source hashes normalize line endings and cover `main.py`,
`src/*.py` and `scripts/*.py`. Runtime package versions are recorded.

The saved `results/perceptron.joblib` accepts raw text. Weight, stability, convergence and example
explanations describe the separate reference perceptron. Coefficients are conditional score contributions,
not causal effects. Update counts include zero-margin events and are not classification-error counts.
The 32-column full training matrix occupies about 4.51 MiB; this excludes total process memory.
Fresh single-run fit times are 4.126 s, 3.528 s and
3.375 s for the reference, tuned and logistic pipelines respectively. These include
feature extraction and inner cutoff selection where applicable, and exclude outer CV. They are not a
hardware-independent speed comparison. Console logs are captured separately when commands are run.

Read the [methods](docs/methodology.md), [paper source](docs/paper.tex),
[PDF](docs/Perceptron-Based%20Text%20Classification%20for%20Detecting%20Clickbait%20Headlines.pdf)
and [submission notes](docs/submission.md). Published comparison scores in the paper are contextual,
using Table 7 of [Indurthi et al. (2020)](https://aclanthology.org/2020.coling-main.425/), with different
training protocols, inputs and objectives.
