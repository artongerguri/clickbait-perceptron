<p align="center"><img src="assets/up-logo.png" width="96" alt="University of Prishtina"></p>

# Perceptron-Based Text Classification for Detecting Clickbait Headlines

**Can a model flag clickbait and show which words or stylistic choices led to its decision?** We implemented an averaged perceptron in NumPy and trained it on 32 named features of English news teasers. The calibrated model found **2,868 of the 4,515 clickbait posts** in the Webis test set. A worked example below shows how to trace a prediction back to the text.

| Course information | Details |
|---|---|
| Institution | University of Prishtina “Hasan Prishtina”, Faculty of Electrical and Computer Engineering |
| Programme | Master in Computer and Software Engineering, semester III |
| Course | Natural Language Processing, academic year 2026/27 |
| Professor | Prof. Asst. Dr. Mërgim H. HOTI |
| Students | Arton Gërguri and Jon Klinaku |

[IEEE paper (PDF)](docs/Perceptron-Based%20Text%20Classification%20for%20Detecting%20Clickbait%20Headlines.pdf) · [LaTeX source](docs/paper.tex) · [Test results](#test-results) · [Run the project](#run-the-project) · [Course requirements](#course-requirements)

## A prediction explained

> 17 Things Only People Who Love Coffee Will Understand

The **reference perceptron** classified this example as **clickbait**. Starting with a number added **21.92** to its score. The phrase-count feature added **9.50** for the match “things only”. Capitalizing the initial letter of every word pulled the score down by **9.83**. After all 32 contributions and the bias were included, the score was **+14.95**, above the reference model’s cutoff of zero. The same cue can appear in an ordinary headline. Its learned weight is meaningful alongside the other cues. [Recorded example scores](results/metrics.json) · [Feature weights](results/feature_weights.csv)

## Data and task

We chose **Webis-Clickbait-17** because it provides human annotations and an official train/test split. It contains **38,517 posts from 27 news publishers**, with five ratings per post. We use the supplied binary clickbait label. The annotated text is the publisher’s social-media teaser (`postText`), which can differ from the linked article’s headline. The prediction describes how the news is presented. [Webis corpus](https://webis.de/data/webis-clickbait-17.html) · [Potthast et al., 2018](https://aclanthology.org/C18-1127/)

The two included CSVs occupy **4,800,244 bytes (4.58 MiB)** and have **four columns**. `id` identifies the post, `text` is the model input, `clickbait` is the target (0 or 1), and `postTimestamp` records publication time. The corpus is distributed under CC BY 4.0. [Dataset guide, download and conversion](data/README.md)

Of 19,538 official training posts, we removed 54 empty texts, 737 rows whose normalized text also occurred in the test inputs, and 288 further repeats. This left **18,459 training posts** and reduced the risk of learning a repeated teaser. The overlap check used only the test text. We retained **all 18,979 official test posts**, including 66 with empty text. [Data loader](src/data_loader.py)

## How the classifier learns

1. **Extract the cues.** We normalize Unicode and whitespace, preserve case and punctuation, and use lowercase copies for word and phrase matching. This lets the model distinguish a question mark, direct address such as “you”, a number at the start, and a familiar clickbait phrase. Removing these details during cleaning would discard some of the evidence we want to measure. [Feature definitions](src/features.py)
2. **Learn the weights.** For a standardized feature vector `x`, the reference perceptron computes `score = w · x + b`. When a training example is on the wrong side of the boundary or exactly on it, the perceptron updates its weights toward the correct label. Predictions use the weights and bias averaged across training steps. [NumPy implementation](src/perceptron.py)
3. **Choose a decision rule.** The reference perceptron fits all 18,459 cleaned training posts and uses a cutoff of zero. The calibrated variant first applies `log1p` to reduce the influence of large feature counts. It fits its scaler and weights on 14,767 posts, then chooses the cutoff (−3.8212) that maximizes clickbait F1 on another 3,692 training posts. The fitted weights stay fixed during calibration. [Threshold selection](src/threshold.py)

## Test results

Only **23.79%** of the official test posts are clickbait. A model can therefore achieve **76.21% accuracy** by calling every post ordinary and missing every clickbait. We emphasize **clickbait F1**, the harmonic mean of precision (how many flagged posts are clickbait) and recall (how many clickbait posts are found).

| Model | Accuracy | Precision | Recall | Clickbait F1 |
|---|---:|---:|---:|---:|
| Majority-class baseline | 76.21% | 0.0000 | 0.0000 | 0.0000 |
| Reference perceptron · 32 cues | **83.40%** | **0.6888** | 0.5515 | 0.6125 |
| Log-scaled, calibrated perceptron · 32 cues | 82.24% | 0.6247 | 0.6352 | 0.6299 |
| Balanced logistic regression · 40,000 word and character TF-IDF features | 81.99% | 0.5966 | **0.7493** | **0.6643** |

The calibrated perceptron found **378 more clickbait posts** than the reference model and raised **598 more false alarms**. The full pipelines differ in scaling, cutoff and fitting size. To measure the cutoff’s contribution alone, we kept the calibrated model’s weights fixed. Changing only its cutoff raised test F1 from **0.6209 to 0.6299**. Logistic regression found the most clickbait overall. The 32-cue models let us explain each individual decision in linguistic terms. [Model comparison](results/model_comparison.csv) · [Confusion matrix for the calibrated model](results/figures/confusion_tuned_perceptron.png)

**How much does writing style matter?** Capitalizing the initials of the tokens changed **2,375 predictions** from the calibrated perceptron and lowered its F1 from **0.6299 to 0.5140**. The words were the same. The TF-IDF model, which lowercases its input, gave identical predictions under this edit. [Capitalization experiment](results/capitalization_robustness.csv)

<details>
<summary>View the capitalization results, feature experiments and published comparison</summary>

![Clickbait F1 with original casing, sentence case and capitalized token initials for each of the three models](results/figures/capitalization_robustness.png)

- **Which features help?** On the same development posts, with the same perceptron and calibration procedure, log-scaled cues scored **0.5869 F1**. Removing both phrase features reduced this to **0.5785**. Adding word and character TF-IDF to the 32 log-scaled cues reached **0.6174** on that development split. [Matched representation study](results/representation_study.json)
- **How stable is model selection?** A training-only search over 20 configurations selected pairwise feature products, balanced updates and 10 epochs (**0.5911 development F1**). Repeating the entire selection procedure within each of five outer folds gave **0.5963 mean F1**, with a fold standard deviation of **0.0084**. [Search results](results/optimization_search.json) · [Nested validation](results/nested_validation.json)
- **How do published systems compare?** Table 7 of Indurthi et al. reports **0.6827 F1** for the neural system *zingel*. Training protocols, model inputs and pretraining vary across systems, so this figure provides context for our comparison. [Indurthi et al., 2020](https://aclanthology.org/2020.coling-main.425.pdf)

</details>

**Scope of the findings.** We inspected official test results during earlier development, so the reported scores are exploratory. The original construction of the manual phrase list is undocumented. Some annotations may also reflect images, while our models see only English text. An independent check would require freezing the features, weights and cutoff before evaluating newly labelled data. [Methods and limitations](docs/methodology.md) · [Recorded lexicons](results/feature_provenance.json)

## Run the project

From the repository root, create a virtual environment. The recorded run used Python 3.12.10. Exact library versions for loading the saved model are in the [verification record](results/verification.json).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`. To try the saved **calibrated perceptron**, start `python` in the same directory and run this example. The two inputs differ by one punctuation mark.

```python
import joblib

model = joblib.load("results/perceptron.joblib")
teaser = "Scientists discover a new species of frog in the Amazon"
print(model.predict([teaser, teaser + "!"]).tolist())  # [0, 1]
```

For this pair, the added exclamation mark moves the score just across the decision boundary. A prediction of `1` means clickbait.

<details>
<summary>Run the tests, reproduce the experiments and rebuild the paper</summary>

```bash
python -m pytest -q
python scripts/run_research.py
python main.py
python scripts/verify_results.py
python scripts/update_report.py
```

`run_research.py` evaluates the training-only search and feature studies. `main.py` trains the three fixed models and writes their metrics, model file and figures. The verifier checks the saved model against the reported scores, runs the tests, and compares source and dataset fingerprints. The final command regenerates the main README and the LaTeX result tables. To compile the PDF with Tectonic, run `python scripts/build_paper.py`. [Paper build instructions](docs/README.md)

</details>

## Implementation and verification

The feature extractor computes the 32 named cues, the perceptron learns their weights, and the model factory combines the transformations and classifiers. The learner accumulates the average during training, so it can discard earlier weight vectors. Its dense training matrix occupies **4.51 MiB**. The TF-IDF model stores its 40,000 features in sparse matrices. In the recorded run, fitting took **4.126 s** for the reference perceptron, **3.528 s** for the calibrated perceptron and **3.375 s** for logistic regression. These single-run times include feature extraction and any calibration, and exclude cross-validation. [Model definitions](src/models.py) · [Run metrics](results/metrics.json)

The recorded verification passed **238 automated tests**. They cover empty and invalid inputs, duplicate handling, data splits, saved predictions and the perceptron arithmetic. One test checks hand-calculated weights. A separate verification deliberately removes averaging in memory and confirms that the numerical tests catch the change. [Test suite](tests/) · [Verification record](results/verification.json)

## Course requirements

| Assessment criterion | Points | Where to inspect the work |
|---|---:|---|
| Accuracy and functionality | 4 | [Official test results](#test-results) and [runnable prediction](#run-the-project) |
| Efficiency and performance | 3 | [Training time, matrix storage and averaging](#implementation-and-verification) |
| Code, testing and verification | 4 | [Source modules](src/), [edge cases and numerical tests](tests/) |
| Technical documentation | 1 | [Installation and commands](#run-the-project), [component and method descriptions](docs/methodology.md) |
| IEEE structure and formatting | 2 | [Compiled two-column paper](docs/Perceptron-Based%20Text%20Classification%20for%20Detecting%20Clickbait%20Headlines.pdf) and [IEEEtran source](docs/paper.tex) |
| Clarity and organization | 2 | [Dataset and task](#data-and-task), [method](#how-the-classifier-learns) and [discussion](#test-results) |
| Technical writing | 1 | [Paper](docs/paper.tex), including definitions of the score, cutoff and evaluation protocol |
| Conclusions, original contribution and citations | 3 | [Worked prediction](#a-prediction-explained), [style experiment](results/figures/capitalization_robustness.png), and the paper’s conclusion and eight numbered references |

The course allows up to three students per group and expects equal contributions. For each phase, submit the source scripts, results and prepared dataset to GClassroom with the GitHub link, following the instructions given in class. The course prohibits commits between a phase’s submission and its defence. The stated final deadline is **13 December 2026 at 23:59:59**. [GitHub repository](https://github.com/artongerguri/clickbait-perceptron) · [Phase submission notes](docs/submission.md)
