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

Both headlines could describe the same story. The first tells us what the scientists discovered. The second addresses us directly with “you” but leaves the discovery out. To learn what it was, we have to click. Our perceptron labels the first headline *non-clickbait* and the second *clickbait*.

**Which words and stylistic choices explain the difference? How reliably do they signal clickbait across thousands of posts?**

We built an *averaged perceptron* in NumPy using **32 lexical and stylistic features** per post. Because the model is linear, we can calculate how much each feature raises or lowers the score. On Webis-Clickbait-17, we compared the perceptron with a TF-IDF classifier and tested how capitalization affected the predictions.

## Problem definition

The classifier reads a short news post in English and assigns it `1` for *clickbait* or `0` for *non-clickbait*. The label describes how the publisher presents the story. Checking whether the story is true is a separate task.

Webis participants rated the text publishers used to share stories on social media. We use that text from `postText` because it can differ from the article’s headline [1]. Even informative headlines can contain numbers, questions or exclamation marks. The model learns how much weight to give each feature when several occur together.

## Method

1. **Prepare the text.** We normalize Unicode, apostrophes and spacing. We use a lowercase copy to find words and phrases and keep the original capitalization and punctuation to study writing style.
2. **Extract features.** The 32 features include yes/no indicators, counts and ratios. For example, we check whether the post starts with a number, count how often the writer addresses the reader as “you” and calculate the proportion of words that start with a capital letter.
3. **Learn the weights.** The perceptron computes `s = w · x + b`, where `x` is the feature vector, `w` contains the weights and `b` is the bias. It updates the weights and bias whenever it makes a mistake or the score is zero. Averaging these parameters over all training steps reduces the influence of the last few updates [6], [7].
4. **Classify the post.** The reference perceptron predicts *clickbait* when `s > 0`. For the optimized perceptron, we set aside part of the training data and use those posts to choose the threshold that gives the highest clickbait F1.

### Explaining a prediction

> 17 Things Only People Who Love Coffee Will Understand

For the **reference perceptron**, we calculate each feature’s contribution by multiplying its standardized value by its weight. The table lists the three largest contributions by absolute value and groups the rest together.

| Component | Contribution to the score |
|---|---:|
| Opening number “17” | +21.92 |
| Phrase count (one match for “things only”) | +9.50 |
| Every word begins with a capital letter | −9.83 |
| Remaining 29 features combined | +6.91 |
| Bias | −13.55 |
| **Final score** | **+14.95 → clickbait** |

The opening number added the most to the score. Capitalization and the negative bias brought it down, but the total stayed above zero, so the model predicted clickbait.

## Dataset and preparation

[Webis-Clickbait-17](https://webis.de/data/webis-clickbait-17.html) contains **38,517 Twitter posts** from 27 major US news publishers, along with information about the articles linked in those posts. We chose this dataset because it comes with an official training and test split and five people rated each post. We used `truthClass`, the label the authors assigned to each post based on those ratings, to distinguish *clickbait* from *non-clickbait*. The dataset is available under CC BY 4.0 [1], [8].

| File | Posts before cleaning | Posts after cleaning | Clickbait before cleaning | Size in bytes |
|---|---:|---:|---:|---:|
| `webis17_train.csv` | 19,538 | 18,459 | 4,761 | 2,439,814 |
| `webis17_test.csv` | 18,979 | 18,979 | 4,515 | 2,360,430 |
| **Total** | **38,517** | **37,438** | **9,276** | **4,800,244 (4.58 MiB)** |

Each CSV file has **four columns**. We use `id` to match a post with its rating. The other columns contain the post itself (`text`), its label (`clickbait`) and the time it was published (`postTimestamp`). All 32 features come from `text` alone.

We removed 54 empty posts from the training set, 737 whose normalized text also appeared in the test set and 288 other duplicates. We checked for overlap using only the text, without consulting the test labels. That left **18,459 training posts**, including 4,282 *clickbait* posts. We kept all 18,979 official test posts, including 66 with no text.

## Installation and use

The repository includes both CSV files and the trained model. Open a terminal in the folder that contains `main.py` and run the commands for your operating system. We trained the saved model with Python 3.12.10 and scikit-learn 1.9.1. You’ll find all package versions in `results/verification.json`.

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

Would a single exclamation mark change the prediction for the first headline? Type `python` in the terminal and try both versions with the **optimized perceptron**.

```python
import joblib

model = joblib.load("results/perceptron.joblib")
title = "Scientists discover a new species of frog in the Amazon"
texts = [title, title + "!"]

print(model.predict(texts).tolist())                     # [0, 1]
print(model.decision_function(texts).round(3).tolist())  # [-0.329, 0.214]
```

`decision_function` returns the score minus the selected threshold. Adding `!` changes the exclamation count and the length of the text. That takes the headline from just below the threshold to just above it (**−0.329 to +0.214**), changing the prediction to clickbait.

### Training and evaluation

Type `exit()` to return to the terminal. The following command trains all three models, runs five-fold cross-validation and saves the optimized perceptron, metrics and figures in `results/`.

```bash
python main.py
```

This example shows how the training loop in `main.py` works with the default settings. We train each model with `fit` and use `evaluate_model` to test all three on the same posts.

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

The F1 scores are **0.6125** for the reference perceptron, **0.6299** for the optimized perceptron and **0.6643** for logistic regression. Use `python main.py --no-cv --output-dir results-demo` to skip cross-validation and save the results in a separate folder.

## Results and discussion

Only **23.79%** of test posts are *clickbait*. Labeling every post *non-clickbait* would give us 76.21% accuracy while missing all 4,515 clickbait posts. We use **clickbait F1** as our main metric. It’s the harmonic mean of *precision* (what fraction of flagged posts are clickbait) and *recall* (what fraction of all clickbait posts we find).

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority baseline (always *non-clickbait*) | 76.21% | 0.0000 | 0.0000 | 0.0000 |
| Reference perceptron | **83.40%** | **0.6888** | 0.5515 | 0.6125 |
| Optimized perceptron | 82.24% | 0.6247 | 0.6352 | 0.6299 |
| Logistic regression with TF-IDF | 81.99% | 0.5966 | **0.7493** | **0.6643** |

**How did the two perceptrons compare?** The optimized perceptron detected 2,868 clickbait posts, compared with 2,490 for the reference model. It caught **378 more cases** but also raised **598 more false alarms**. The reference perceptron had the highest *precision*, while logistic regression found the most clickbait posts.

**What changed when we adjusted only the threshold?** We trained the reference model on all 18,459 posts left after cleaning. For the optimized perceptron, we used `log1p` to reduce the influence of large counts before standardization. We used 14,767 posts to fit the scaler and learn the weights, then chose the threshold on the remaining 3,692 posts. Keeping the weights fixed and moving the threshold from zero to −3.8212 raised test F1 from **0.6209 to 0.6299**.

**Why use TF-IDF?** It lets the model pick up expressions outside our word and phrase lists and gives less weight to terms that appear in many posts. We trained logistic regression with balanced class weights and 40,000 features based on words, word pairs and sequences of 3–5 characters.

### Feature comparisons and cross-validation

We compared feature sets using the same averaged perceptron, the same training split and a limit of 30 epochs. Of the 18,459 posts, we used 11,075 for training, 3,692 to choose a threshold for each model and 3,692 to evaluate the models during development.

| Perceptron features | Count | Development F1 |
|---|---:|---:|
| Standardized manual features | 32 | 0.5804 |
| Manual features with `log1p` and standardization | 32 | 0.5869 |
| Same model without the two phrase features | 30 | 0.5785 |
| Word and character TF-IDF | 40,000 | 0.5492 |
| TF-IDF and manual features with `log1p` | 40,032 | 0.6174 |

Two features record whether a post contains any of the phrases on our list and how many distinct phrases it contains. When we removed both, F1 fell by 0.0084. Combining TF-IDF with the manual features gave the highest F1 on this development set.

In five-fold cross-validation on the training data, mean F1 was **0.5529** for the reference perceptron, **0.5831** for the optimized perceptron and **0.6317** for logistic regression. All three scored lower than on the official test set, but their ranking stayed the same.

In a separate experiment, we tested 20 configurations. A perceptron with pairwise feature interactions, class-balanced updates and 10 training epochs gave the highest development F1 (**0.5911**). We repeated the full search within each of five outer training folds. Across the corresponding validation folds, mean F1 was **0.5963** with a standard deviation of **0.0084**.

### Sensitivity to writing style

We capitalized the first letter of each word and ran the test again without changing the models or their thresholds. The optimized perceptron changed its prediction for **2,375 posts**. Its F1 fell from **0.6299 to 0.5140**. Logistic regression gave exactly the same predictions as before because its TF-IDF vectorizers convert the text to lowercase.

<p align="center">
  <img src="results/figures/capitalization_robustness.png" width="680" alt="Clickbait F1 for original text, sentence case and capitalized word initials across all three models">
</p>

### Comparison with published work

The *Clickbait Challenge 2017* focused on predicting clickbait strength [2]. For binary classification, Table 7 of Indurthi et al. [5] gives F1 scores of 0.6313 for *pineapplefish* [4] and 0.6827 for the *zingel* neural network [3]. Our optimized perceptron scored 0.6299. Different inputs and training procedures make a direct comparison difficult.

## Code organization

### Main modules

| File | What it does |
|---|---|
| `main.py` | Trains and evaluates the models, then saves the optimized perceptron and the results. |
| `data_loader.py` · `preprocessing.py` | Read the CSV files, check the labels and normalize the text. |
| `features.py` · `perceptron.py` | Extract the 32 features and implement the averaged perceptron. |
| `models.py` · `threshold.py` | Define the three models and select the decision threshold. |
| `evaluate.py` · `interpret.py` | Compute metrics and explain individual feature contributions. |
| `experiments.py` · `research.py` | Run cross-validation, test the effect of capitalization and compare model configurations. |

## Efficiency and performance

For `n` posts with `d` features in a dense matrix, one training epoch takes `O(n · d)` operations. Scoring one post after feature extraction takes `O(d)`. The perceptron keeps running sums so it can average the weights without saving a copy at each step.

The training matrix has 18,459 rows and 32 columns of `float64` values and uses **4.51 MiB** of memory. For TF-IDF, we use *sparse* matrices that store only nonzero values and their positions.

| Model | Features | Fit time | ROC-AUC |
|---|---:|---:|---:|
| Reference perceptron | 32 | 4.126 s | 0.8242 |
| Optimized perceptron | 32 | 3.528 s | 0.8333 |
| Logistic regression with TF-IDF | 40,000 | 3.375 s | 0.8745 |

We timed each model once, including feature extraction and threshold selection where applicable, but excluding cross-validation. We could save time by extracting the 32 raw features once for both perceptrons. Each model would still fit its own scaler on its training data.

<p align="center">
  <img src="results/figures/roc_curves.png" width="550" alt="ROC curves on the official test set. Logistic regression has the largest area, followed by the optimized and reference perceptrons.">
</p>

The ROC curves show how often each model detects clickbait and how often it raises a false alarm at different thresholds. Logistic regression had the largest area under the curve (**0.8745**). The optimized perceptron, which uses log-scaled features, ranked clickbait posts slightly better than the reference model. Changing the threshold alone leaves the ranking unchanged.

## Testing and verification

```bash
python -m pytest -q
```

All **238 automated tests** passed in the recorded run. We checked the learned weights against hand calculations, tested empty posts, invalid labels and duplicates, and confirmed that the perceptron learns its weights and selects its threshold on separate sets of posts. We also disabled averaging in memory to check that the numerical tests caught the error.

### Rerun the experiments and verify the saved model

The source code hash includes comments. To verify this version without overwriting the original results, run these three commands in order in a copy of the project.

```bash
python scripts/run_research.py
python main.py
python scripts/verify_results.py
```

These commands update the files in `results/`. The full run uses `seed = 42` and five validation folds. The verification script checks the Python and package versions and the SHA-256 hashes of the code and data. It then tests the saved model again and compares its metrics with the reported values.

## Limitations

We saw the official test results early in development, so we treat our findings as exploratory. Removing overlaps and duplicates also changed the original training set. The full phrase list is in `results/feature_provenance.json`, but we have no record of how it was first compiled.

The dataset contains older posts in English. The people who rated them may have considered the accompanying images, while our models use only text. For an independent evaluation, we would fix the features, weights and threshold before collecting and labeling new posts.

## Conclusion

Using **32 interpretable features**, the optimized perceptron detected **2,868 of the 4,515 clickbait posts** in a test set of 18,979 posts. Logistic regression had the highest F1 (0.6643), followed by the optimized perceptron (0.6299). With the perceptron, we could also examine a mistake one feature at a time.

In the coffee headline, capitalizing every word lowered the reference perceptron’s score. How much would that same change affect predictions across the entire test set?

When we capitalized every word, the optimized perceptron raised 1,237 fewer false alarms but detected **1,138 fewer clickbait posts**. Its accuracy **rose from 82.24% to 82.77%**. Had we looked only at accuracy, we would have missed the drop in detection. An independent test on posts from other publishers would tell us how well these features work across different writing styles.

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
