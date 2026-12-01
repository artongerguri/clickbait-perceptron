<p align="center"><img src="assets/up-logo.png" alt="University of Prishtina" width="150"></p>

# Perceptron-Based Text Classification for Detecting Clickbait Headlines

University of Prishtina “Hasan Prishtina”<br>
Faculty of Electrical and Computer Engineering<br>
Computer and Software Engineering, Master, semester III<br>
Course: Natural Language Processing (Procesimi i gjuhëve natyrale)<br>
Professor: Prof. Asst. Dr. Mërgim H. HOTI<br>
Students: Arton Gërguri and Jon Klinaku<br>
Academic year: 2026/27

A compact NLP project with a NumPy averaged perceptron and 32 named linguistic
features. The default corpus is **Webis-Clickbait-17** news teaser text, which
can differ from linked article headlines. Three final pipelines compare the
reference perceptron, an improved perceptron, and a stronger text baseline.
The assigned title refers to headlines; this implementation evaluates short
social-media news teasers (`postText`), not the linked articles' `targetTitle`.
It predicts clickbait presentation, not whether an article is true.

Start with this README, then read the [methods and decisions](docs/methodology.md),
the [dataset description](data/README.md), and the
[paper](docs/Perceptron-Based%20Text%20Classification%20for%20Detecting%20Clickbait%20Headlines.pdf).
[Submission notes](docs/submission.md) map the deliverables to the course rubric.

## Results

The improved perceptron achieves **0.6299 clickbait F1** and
**82.24% accuracy** on all 18,979 official test posts. The
previous calibrated version reached 0.6212 F1 and
80.66% accuracy. Precision improves from 58.15%
to 62.47%, while recall falls from 66.67% to
63.52%. This is a modest improvement with a recall tradeoff.

| Model | Accuracy | Macro-F1 | Precision | Recall | Clickbait F1 |
|---|---:|---:|---:|---:|---:|
| Majority class | 76.21% | 0.4325 | 0.0000 | 0.0000 | 0.0000 |
| Reference perceptron | 83.40% | 0.7535 | 0.6888 | 0.5515 | 0.6125 |
| Log-scaled, F1-tuned perceptron | 82.24% | 0.7566 | 0.6247 | 0.6352 | 0.6299 |
| Balanced word + character LogReg | 81.99% | 0.7706 | 0.5966 | 0.7493 | 0.6643 |

Balanced word + character logistic regression still has the highest clickbait
F1 of these models. Majority accuracy is high because only 23.79% of test posts
are clickbait. Full confusion counts, ROC-AUC, and average precision are in
[results/metrics.json](results/metrics.json); the compact comparison is
[results/model_comparison.csv](results/model_comparison.csv).

## What changed

The improved perceptron applies **`log1p` to the 32 nonnegative feature values**
before standardization. This compresses large counts and lengths. It keeps
ordinary perceptron updates, 30 epochs, and seed 42. A separate training subset
selects its decision cutoff for clickbait F1.

The normal pipeline now contains three models. Shared fitting, evaluation,
validation, casing checks, and plotting replace repeated model-specific blocks.
Feature extraction uses one named dictionary and shares tokenization/counts
instead of separate getters. The NumPy learning equations remain unchanged.
Discarded sparse, weighted-update, and interaction prototypes are absent from
the final runtime. Exact feature matrices and decision scores were checked
before and after this code simplification.

Further cleanup removes the unused random-split helper and redundant perceptron
state, reuses the final epoch's prediction parameters, and fits/transforms the
calibration model's fitting subset in one step. The update order, averaging,
validation rules, and calibration boundaries stay unchanged. All 207 tests pass;
full-data predictions and decision scores match exactly before and after cleanup.

## Training-only selection and validation

A fixed stratified 60/20/20 split of cleaned training data provided
11,075 fitting, 3,692 calibration,
and 3,692 development examples. Twenty candidates
compared five representations, ordinary/balanced updates, and 10/30 epochs.
Transformations fit only the fitting subset; each cutoff used only calibration.

| Representation | Best development F1 |
|---|---:|
| 32 linguistic features | 0.6040 |
| Log-scaled linguistic features | 0.6142 |
| Word TF-IDF | 0.5791 |
| Word + character TF-IDF | 0.5912 |
| Features + pairwise interactions | 0.6062 |

The selected ordinary log-scaled model has development F1
0.6130, within 0.005 of the best candidate,
with higher accuracy and simpler updates. The
[search audit](results/optimization_search.json) records all candidates, the
selection tradeoff, previous test results, and the prior/current training-fold
comparison. It is an audit of the discarded prototypes; `main.py` reproduces
the final selected models rather than rerunning that search.

| Model | Accuracy, mean ± SD | Clickbait F1, mean ± SD |
|---|---:|---:|
| Reference perceptron | 82.12% ± 0.47 | 0.5529 ± 0.0144 |
| Log-scaled, F1-tuned perceptron | 79.90% ± 1.51 | 0.5831 ± 0.0092 |
| Balanced word + character LogReg | 81.11% ± 0.37 | 0.6317 ± 0.0039 |

These five paired folds use only cleaned training data. The previous calibrated
perceptron's mean validation F1 was 0.5793; the log-scaled version reaches
0.5831. Fold SDs describe variability,
not confidence intervals or statistical significance. Model selection already
used this training population, so subsequent CV is descriptive.

Within each outer training fold, the improved model fits its scaler and weights
on 80% and selects its F1 cutoff on the remaining 20%. The model stays frozen
after selection. Final weights use 14,767 posts; another
3,692 select cutoff -3.8212.
The same final model has test F1 0.6209 at
cutoff zero and 0.6299 at the selected cutoff. Calibration, validation,
and test metrics remain separate. Other final models fit all 18,459 cleaned
training posts.

The official test set had already been inspected in earlier rounds. Its labels
select neither these settings nor the cutoff, but this remains exploratory
follow-up; a new independent corpus is needed to confirm generalization.

## Dataset and evaluation

Webis-Clickbait-17 samples news posts from 27 publishers and has five human
clickbait ratings per example. We use its provided binary `truthClass` labels
and `postText`, joined by ID. Only text enters the models. The public challenge
files omit publisher identifiers, so this is not a publisher-held-out study.

| Partition | Posts | Clickbait |
|---|---:|---:|
| Official training release | 19,538 | 4,761 |
| Training after cleanup | 18,459 | 4,282 |
| Complete official test release | 18,979 | 4,515 |

The official split contains repeated text. A fixed policy removes 54 empty
training posts, 737 training rows whose normalized text occurs in test inputs,
and 288 other repeated training texts. Matching uses cleaned lowercase input
text and never test labels. All test rows, including 66 empty-text posts, are
retained. This is a **training-cleaned variant** of the published benchmark.
The audit is recorded with every run.

The prepared CSVs are included, so no dataset download is needed to run the
project. Attribution, license, archive URLs, hashes, and conversion instructions
are in [data/README.md](data/README.md).

## Preprocessing and robustness

Engineered features normalize Unicode, apostrophes, and whitespace, retaining
casing, punctuation, and emoji. Lexical matching has its own lowercase view.
Keep pronouns and stopwords because they supply named features. Both earlier
training checks and this round favor light preprocessing.

The logistic-regression baseline combines lowercase word 1–2 gram and character
3–5 gram TF-IDF inside word boundaries, with at most 20,000 terms per branch,
accent normalization, `C=1.0`, and balanced class weights.

All models, cutoffs, and transformations stay frozen in casing checks. Sentence
case uses `str.capitalize()` and also lowercases names/acronyms. The second
intervention capitalizes ASCII token initials while preserving punctuation,
Unicode forms, contractions, and spacing.

| Frozen model | Original F1 | Sentence-case F1 | Capitalized-token F1 |
|---|---:|---:|---:|
| Reference perceptron | 0.6125 | 0.6169 | 0.4417 |
| Log-scaled, F1-tuned perceptron | 0.6299 | 0.6177 | 0.5140 |
| Balanced word + character LogReg | 0.6643 | 0.6643 | 0.6643 |

The engineered models remain casing-sensitive. TF-IDF is invariant to these
specified transformations; this does not establish general semantic robustness.
All metrics and prediction-change counts are in
[results/capitalization_robustness.csv](results/capitalization_robustness.csv).

![Frozen-model casing checks](results/figures/capitalization_robustness.png)

## Run and use

```bash
python -m venv .venv
# Activate .venv using the command for your shell.
pip install -r requirements.txt
python main.py
python -m pytest -q
```

`--no-cv` skips outer validation while retaining final cutoff calibration.
Other options are `--epochs`, `--seed`, `--folds`, and `--output-dir`.
The final pipeline, including features, log transform, scaler, weights, and
cutoff, is saved to `results/perceptron.joblib`:

```python
import joblib
model = joblib.load("results/perceptron.joblib")
model.predict(["You won't believe these amazing tricks!"])
```

Reports and eight figures go to `results/`. The existing `run_log.txt` is a
captured console transcript; `main.py` does not capture it automatically.
JSON records runtime versions and source/data hashes. Saved weights,
coefficient stability, convergence, and per-post explanations describe the
unchanged full-training **reference perceptron**, a separate fitted model from
the improved version. Correlated coefficients describe conditional score
contributions, not causal effects.

The paper is available as [HTML](docs/paper.html),
[PDF](docs/Perceptron-Based%20Text%20Classification%20for%20Detecting%20Clickbait%20Headlines.pdf),
and [IEEE LaTeX source](docs/paper.tex). See the
[paper build instructions](docs/README.md).

## Comparison with published work

The original Clickbait Challenge ranked clickbait-strength regression primarily
by mean squared error. The following binary F1 and accuracy values are reproduced
in Table 7 of [Indurthi et al. (2020)](https://aclanthology.org/2020.coling-main.425/).

| Published system | Clickbait F1 | Accuracy |
|---|---:|---:|
| Challenge baseline | 0.5521 | 83.24% |
| pineapplefish, linguistically infused neural model | 0.6313 | 82.75% |
| zingel, self-attentive recurrent model | 0.6827 | 85.63% |
| goldfish1, RoBERTa-based regression model | 0.7408 | 87.64% |
| This project's optimized perceptron | 0.6299 | 82.24% |
| This project's word + character logistic regression | 0.6643 | 81.99% |

Our perceptron is below zingel and goldfish1 in both measures and numerically
close to pineapplefish in F1. These are contextual comparisons on the same
official test population, not controlled replications: training cleanup,
available inputs, pretrained resources, objectives, and development histories
differ. Our test set was also inspected during earlier development. We do not
claim a new best result.

## Efficiency and verification

The saved run records fit times of 4.167 s for the reference perceptron,
3.863 s for the optimized perceptron, and 3.233 s for logistic regression.
These are single-run wall times, including pipeline fitting and the optimized
model's inner cutoff selection; they exclude outer cross-validation and are
not a hardware-independent speed comparison. The perceptrons use 32 dense
features, while the text baseline has 40,000 fitted sparse TF-IDF terms.

For `n` examples, `d=32` features, and `E` epochs, the perceptron learning loop
costs `O(E*n*d)` and stores `O(d)` parameters and averaging caches, in addition
to the `O(n*d)` feature matrix, sample ordering and epoch history.
A float64 feature matrix for all 18,459 cleaned
training posts occupies 4,725,504 bytes (about 4.51 MiB); this is not total
process memory. Shared tokenization avoids repeated text scans, NumPy handles
vector operations, and sparse TF-IDF avoids a dense 40,000-column matrix.

The 207 automated tests cover learning and averaging, feature extraction,
invalid and empty inputs, cleanup, cutoff selection and data boundaries,
evaluation, casing interventions, and saved-pipeline predictions. The
[methods guide](docs/methodology.md) connects these checks to the implementation.

## Limits

- Historical English social-media data does not establish current-news or
  publisher-held-out performance.
- Labels may consider attached images; the models use text alone.
- Precision, recall, and accuracy trade off. The models are educational baselines.
- Fixed lexicons and an ASCII-oriented engineered tokenizer have limited coverage.
- Repeated model development on this corpus makes independent evaluation necessary.

The old Stop Clickbait corpus's 97.50% accuracy relied heavily on capitalization.
It is not directly comparable to this task and protocol.
`data/clickbait_data.csv` remains only as historical reference.

## References

1. Potthast et al. (2018). [Crowdsourcing a Large Corpus of Clickbait on Twitter](https://aclanthology.org/C18-1127/).
2. [Webis-Clickbait-17 dataset release](https://zenodo.org/records/5530410), CC BY 4.0.
3. Freund and Schapire (1999). [Large margin classification using the perceptron algorithm](https://doi.org/10.1023/A:1007662407062).
4. Zhou (2017). [Clickbait Detection in Tweets Using Self-attentive Network](https://arxiv.org/abs/1710.05364).
5. Glenski et al. (2017). [Fishing for Clickbaits in Social Images and Texts with Linguistically-Infused Neural Network Models](https://arxiv.org/abs/1710.06390).
6. Indurthi et al. (2020). [Predicting Clickbait Strength in Online Social Media](https://aclanthology.org/2020.coling-main.425/).
