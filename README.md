<p align="center">
  <img src="assets/up-logo.png" width="112" alt="University of Prishtina seal">
</p>

<h2 align="center">University of Prishtina “Hasan Prishtina”</h2>

<p align="center">
  <strong>Faculty of Electrical and Computer Engineering</strong><br>
  Master in Computer and Software Engineering · Semester III<br>
  Natural Language Processing (NLP) · Academic year 2026/27
</p>

<h1 align="center">Perceptron-Based Text Classification<br>for Detecting Clickbait Headlines</h1>

<p align="center">
  Arton Gërguri · Jon Klinaku<br>
  <strong>Professor</strong> · Prof. Asst. Dr. Mërgim H. HOTI<br>
  <strong>Teaching Assistant</strong> · Mr. sc. Blend Berisha
</p>

## Introduction

> *Scientists discover a new species of frog in the Amazon*
>
> *You won't believe what scientists discovered in the Amazon*

These two headlines could introduce the same story. The first reveals the discovery. The second addresses the reader directly and withholds the finding, creating an information gap that a click promises to close. Our calibrated classifier labels the first example *non-clickbait* and the second *clickbait*.

**Which features of the language explain that decision, and how reliably do they identify clickbait across thousands of posts?**

We implemented an *averaged perceptron* in NumPy and represented each post with **32 lexical and stylistic features**. We evaluated its predictions on Webis-Clickbait-17, compared them with a TF-IDF classifier and tested how sensitive the models were to changes in capitalization. The linear scoring rule lets us trace a prediction back to individual features of the text.

## Problem definition

The classifier assigns a short English news teaser one of two labels, `1` for *clickbait* or `0` for *non-clickbait*. The label describes how the publisher presents a story. Assessing factual accuracy falls outside the scope of this task.

Webis annotators rated the text used to share a news story on social media. We therefore use the post’s `postText` field, which may differ from the headline of the linked article [1]. A question, a number or an exclamation mark can also appear in an informative headline. The challenge is to learn how much weight each cue deserves in combination with the others.

## Method

1. **Prepare the text.** We normalize Unicode, apostrophes and whitespace. We match words and phrases on a lowercase copy while retaining the original capitalization and punctuation for style analysis.
2. **Extract features.** We encode each post as 32 indicators, counts and ratios. Examples include whether the text starts with a number, how often the writer addresses the reader as “you” and the fraction of words that begin with a capital letter.
3. **Learn the weights.** The perceptron computes `s = w · x + b`, where `x` is the feature vector, `w` contains the weights and `b` is the bias. A misclassification or a score of zero triggers an update. Averaging the parameters across training steps reduces the influence of the final updates [6], [7].
4. **Classify the post.** The reference perceptron predicts *clickbait* when `s > 0`. A second variant selects the threshold that maximizes clickbait F1 on a separate calibration subset of the training data.

### Explaining a prediction

> 17 Things Only People Who Love Coffee Will Understand

For the **reference perceptron**, each feature contributes its standardized value multiplied by its learned weight. The three largest contributions by absolute value show how different cues can pull the score in opposite directions.

| Component | Contribution to the score |
|---|---:|
| Opening number “17” | +21.92 |
| Phrase count for the match “things only” | +9.50 |
| Every word begins with a capital letter | −9.83 |
| Remaining 29 features combined | +6.91 |
| Bias | −13.55 |
| **Final score** | **+14.95 → clickbait** |

The opening number contributed more than any other feature. Even after accounting for the negative contributions from capitalization and the bias, the score exceeded zero. These values explain this particular prediction.

## Dataset and preparation

We selected **Webis-Clickbait-17** for its official train/test split and five human ratings per post. It covers **27 news publishers**. We use the binary `truthClass` supplied by the authors. The corpus is available under CC BY 4.0 [1], [8].

| File | Posts | Clickbait | Size in bytes |
|---|---:|---:|---:|
| `webis17_train.csv` | 19,538 | 4,761 | 2,439,814 |
| `webis17_test.csv` | 18,979 | 4,515 | 2,360,430 |
| **Total** | **38,517** | **9,276** | **4,800,244 (4.58 MiB)** |

Each CSV has **four columns**. The identifier `id` joins a post to its annotation, `text` holds the teaser, `clickbait` stores its label and `postTimestamp` records the publication time. We derive all 32 features from `text` alone.

To prevent repeated text from appearing on both sides of the split, we removed 54 empty training posts, 737 training rows matching normalized test inputs and 288 further duplicates. The overlap check used only the test text. This left **18,459 training posts**, including 4,282 *clickbait* examples. We retained all 18,979 official test posts, including 66 with empty text.

## Installation and use

The repository includes both CSV files and the trained model. Run these commands from the directory containing `main.py`. We used Python 3.12.10 and scikit-learn 1.9.1 for the saved model. The full list of package versions is in `results/verification.json`.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Linux and macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Try the saved model

What happens if we keep every word of the first teaser and add one exclamation mark? Start `python` in the terminal and run the following example with the **calibrated perceptron**.

```python
import joblib

model = joblib.load("results/perceptron.joblib")
title = "Scientists discover a new species of frog in the Amazon"
texts = [title, title + "!"]

print(model.predict(texts).tolist())                     # [0, 1]
print(model.decision_function(texts).round(3).tolist())  # [-0.329, 0.214]
```

`decision_function` returns the score minus the calibrated threshold. Adding `!` changes two features, the exclamation count and the character count. Together they move the margin from **−0.329 to +0.214**. The prediction flips because the original score was close to the threshold.

### Training and evaluation

Exit the interpreter with `exit()`. To train all three models, run five-fold cross-validation, and save the model, metrics and figures in `results/`, use the following command.

```bash
python main.py
```

The code below reproduces the training loop in `main.py` with the default settings. `fit` learns from the training posts. `evaluate_model` applies each fitted model to the same test set.

```python
from src.data_loader import load_benchmark
from src.models import make_models
from src.experiments import evaluate_model

train, test, y_train, y_test, audit = load_benchmark()
models = make_models(epochs=30, seed=42)

for name, model in models.items():
    model.fit(train, y_train)
    metrics = evaluate_model(model, test, y_test)
    print(f"{name}: F1 = {metrics['f1']:.4f}")
```

The three F1 scores are **0.6125**, **0.6299** and **0.6643**, respectively. For a faster run that skips cross-validation and writes to a separate directory, use `python main.py --no-cv --output-dir results-demo`.

## Results and discussion

Only **23.79%** of the test posts are *clickbait*. Predicting *non-clickbait* for every post gives 76.21% accuracy while missing all 4,515 positive examples. We therefore use **clickbait F1** as the primary metric. It is the harmonic mean of *precision*, the share of flagged posts that are clickbait, and *recall*, the share of actual clickbait posts detected.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority baseline (always *non-clickbait*) | 76.21% | 0.0000 | 0.0000 | 0.0000 |
| Reference perceptron | **83.40%** | **0.6888** | 0.5515 | 0.6125 |
| Calibrated perceptron | 82.24% | 0.6247 | 0.6352 | 0.6299 |
| Logistic regression with TF-IDF | 81.99% | 0.5966 | **0.7493** | **0.6643** |

**How did the two perceptrons differ?** The calibrated variant detected 2,868 clickbait posts compared with 2,490 for the reference model. It found **378 more cases** and raised **598 more false alarms**. The reference model had the highest *precision*, while logistic regression detected the most clickbait.

**How much of the gain came from the threshold alone?** The reference model trained on all 18,459 cleaned posts. For the calibrated variant, we applied `log1p` to compress large counts before standardization, fitted the scaler and weights on 14,767 posts, and reserved 3,692 for threshold selection. With those weights fixed, moving the threshold from zero to −3.8212 increased test F1 from **0.6209 to 0.6299**.

**Why include TF-IDF?** TF-IDF gives less weight to terms that occur in many posts. We trained class-balanced logistic regression on 40,000 features drawn from words, word pairs and sequences of 3–5 characters. This lets the model recognize expressions outside our hand-built lists.

### Feature comparisons and cross-validation

To isolate the effect of representation, we used the same averaged perceptron, a maximum of 30 epochs and identical training partitions for each row. Of the 18,459 posts, we used 11,075 for fitting, 3,692 for calibration and 3,692 for development. We calibrated each model separately.

| Perceptron features | Count | Development F1 |
|---|---:|---:|
| Standardized manual features | 32 | 0.5804 |
| Manual features with `log1p` and standardization | 32 | 0.5869 |
| Same model with both phrase features removed | 30 | 0.5785 |
| Word and character TF-IDF | 40,000 | 0.5492 |
| TF-IDF and manual features with `log1p` | 40,032 | 0.6174 |

Removing the two features that capture phrase presence and count lowered F1 by 0.0084. Combining TF-IDF with the manual features gave the highest F1 on this development split.

In five-fold cross-validation on the training data, mean F1 reached **0.5529** for the reference perceptron, **0.5831** for the calibrated perceptron and **0.6317** for logistic regression. The models ranked in the same order as on the official test set, with lower scores across all three.

A separate search evaluated 20 configurations. Pairwise feature interactions, class-balanced updates and 10 epochs gave the highest development F1 (**0.5911**). Repeating the complete selection procedure within each of five outer folds yielded a mean F1 of **0.5963**, with a fold standard deviation of **0.0084**.

### Sensitivity to writing style

We capitalized each word’s initial letter and repeated the evaluation with all models and thresholds fixed. The calibrated perceptron changed **2,375 predictions**. Its F1 fell from **0.6299 to 0.5140**. Logistic regression produced identical predictions because its TF-IDF vectorizers lowercase the input.

<p align="center">
  <img src="results/figures/capitalization_robustness.png" width="680" alt="Clickbait F1 for original text, sentence case and capitalized word initials across all three models">
</p>

### Comparison with published work

The *Clickbait Challenge 2017* primarily evaluated predictions of clickbait strength [2]. For a binary comparison, Table 7 of Indurthi et al. [5] reports F1 scores of 0.6313 for *pineapplefish* [4] and 0.6827 for the *zingel* neural network [3]. Our calibrated perceptron scored 0.6299. Differences in model inputs and training protocols limit direct comparisons.

## Code organization

### Core modules and their responsibilities

| Component | Responsibility |
|---|---|
| `main.py` | Runs training and evaluation and saves the fitted model and results. |
| `data_loader.py` · `preprocessing.py` | Read the CSV files, validate labels and normalize text. |
| `features.py` · `perceptron.py` | Extract the 32 features and implement the averaged perceptron. |
| `models.py` · `threshold.py` | Assemble the three classifiers and select the decision threshold. |
| `evaluate.py` · `interpret.py` | Compute metrics and explain individual feature contributions. |
| `experiments.py` · `research.py` | Run cross-validation, style checks and configuration searches. |

## Efficiency and performance

For `n` examples with `d` dense features, one training epoch takes `O(n · d)` operations. Scoring one example takes `O(d)` after feature extraction. The perceptron maintains running sums for averaging, so it can discard earlier weight vectors.

The full training matrix of 18,459 rows and 32 `float64` features occupies **4.51 MiB**. The TF-IDF model uses *sparse* matrices to store nonzero values and their positions.

| Model | Features | Fit time | ROC-AUC |
|---|---:|---:|---:|
| Reference perceptron | 32 | 4.126 s | 0.8242 |
| Calibrated perceptron | 32 | 3.528 s | 0.8333 |
| Logistic regression with TF-IDF | 40,000 | 3.375 s | 0.8745 |

Fit times come from a single run. They include feature extraction and any threshold calibration, and exclude cross-validation. One opportunity to reduce repeated work is to extract the 32 raw features once for both perceptrons, then fit each scaler separately within its training split.

<p align="center">
  <img src="results/figures/roc_curves.png" width="550" alt="ROC curves on the official test set. Logistic regression has the largest area, followed by the calibrated and reference perceptrons.">
</p>

The ROC curves show how the detection rate changes with the false positive rate as the threshold varies. Logistic regression had the largest area under the curve (**0.8745**). Among the two perceptrons, the log-scaled model ranked clickbait posts slightly better. Changing a threshold alone leaves the ranking intact.

## Testing and verification

```bash
python -m pytest -q
```

The recorded verification passed **238 automated tests**. They check the learned weights against hand calculations and cover empty text, invalid labels, duplicate posts and the separation of training and calibration data. A separate check disabled averaging in memory and confirmed that the numerical tests detected the error.

### Reproduce the experiments and verify the saved model

The source fingerprint includes comments. To verify this version and preserve the original results, run all three commands in order in a copy of the project.

```bash
python scripts/run_research.py
python main.py
python scripts/verify_results.py
```

These commands refresh the files in `results/`. The full run uses `seed = 42` and five validation folds. The verifier checks runtime versions and SHA-256 fingerprints of the source and data, then checks that the saved model reproduces the reported metrics.

## Limitations

We inspected the official test results during early development, so these findings are exploratory. Removing overlaps also changed the original training population. We provide the exact phrase list in `results/feature_provenance.json`, although its original construction process is undocumented.

The corpus contains historical English-language posts. Human raters may have used accompanying images, while the classifiers rely on text alone. An independent assessment would require newly annotated posts collected after the feature definitions, weights and threshold have been fixed.

## Conclusion

With **32 interpretable features**, the calibrated perceptron detected **2,868 of 4,515 clickbait cases** across 18,979 test posts. Logistic regression achieved the highest F1 (0.6643), followed by the calibrated perceptron (0.6299). The perceptron also gave us a way to investigate its own errors, starting from the contribution of a single feature.

Capitalization illustrates why that matters. When we capitalized each word’s initial letter, the model raised 1,237 fewer false alarms but detected **1,138 fewer clickbait posts**. Overall accuracy actually **rose from 82.24% to 82.77%**. A reader looking at accuracy alone would have missed the decline in detection.

The project connects the explanation of an individual prediction to a testable question about the model. Capitalization carried a large negative contribution in the coffee headline. Varying it systematically across the test set exposed a wider sensitivity to editorial style. An independent evaluation on new publishers could establish how well these cues transfer across editorial conventions.

## References

**[1]** M. Potthast *et al.*, “Crowdsourcing a Large Corpus of Clickbait on Twitter,” in *Proceedings of the 27th International Conference on Computational Linguistics*, 2018, pp. 1498–1507.

**[2]** Webis, “Clickbait Challenge 2017: Shared Task,” 2017.

**[3]** Y. Zhou, “Clickbait Detection in Tweets Using Self-attentive Network,” *arXiv:1710.05364*, 2017.

**[4]** M. Glenski, E. Ayton, D. Arendt and S. Volkova, “Fishing for Clickbaits in Social Images and Texts with Linguistically-Infused Neural Network Models,” *arXiv:1710.06390*, 2017.

**[5]** V. Indurthi, B. Syed, M. Gupta and V. Varma, “Predicting Clickbait Strength in Online Social Media,” in *Proceedings of the 28th International Conference on Computational Linguistics*, 2020, pp. 4835–4846, Table 7.

**[6]** Y. Freund and R. E. Schapire, “Large Margin Classification Using the Perceptron Algorithm,” *Machine Learning*, vol. 37, pp. 277–296, 1999.

**[7]** H. Daumé III, *Practical Structured Learning Techniques for Natural Language Processing*, Ph.D. dissertation, University of Southern California, 2006.

**[8]** M. Potthast *et al.*, “Webis Clickbait Corpus 2017 (Webis-Clickbait-17),” Zenodo, 2018, DOI 10.5281/zenodo.5530410.

<!-- Maintain README.md (English) and README.proposed.md (Albanian) together. The legacy scripts/update_report.py rewrites README.md, so run it in a separate copy when rebuilding the paper. -->
