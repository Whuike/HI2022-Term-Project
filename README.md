# Predicting Breast Cancer Diagnosis with Decision Tree and Naive Bayes

**Course:** HI 2022: Introduction to Python for Health Informatics, Fall 2026
**Team members:** Huike, Jahnavi, Quan

## Overview

This project builds and compares two supervised machine learning models, a **Decision Tree** and **Gaussian Naive Bayes**, that predict whether a breast tumor is **malignant (M)** or **benign (B)**. The predictions are based on 30 measurements of cell nuclei taken from digitized images of breast mass samples. Both models are evaluated with stratified 5-fold cross-validation using accuracy, plus precision and recall for each class.

The workflow follows the seven steps of the term project:

1. Find a public healthcare dataset
2. Load and explore the data
3. Visualize the data
4. Prepare the data for supervised learning (encoding, normalization, K-fold)
5. Build and evaluate the two models
6. Compare the models
7. Conclusion and limitations

## Repository contents

| File | Description |
|---|---|
| `HI2022_Term_Project.ipynb` | Main notebook with all code, outputs, and explanations (Steps 1 to 7) |
| `data.csv` | Breast Cancer Wisconsin (Diagnostic) dataset from Kaggle |
| `README.md` | This file |

## How to run

The notebook is written for **Google Colab**.

1. Open `HI2022_Term_Project.ipynb` in Google Colab (upload it, or open it from GitHub via Colab).
2. Go to **Runtime > Run all**.
3. When the upload cell appears (Step 2.1), choose `data.csv` from this repository.

Libraries used: `numpy`, `pandas`, `matplotlib`, `scikit-learn` (all pre-installed in Colab).

## Dataset

We used the **Breast Cancer Wisconsin (Diagnostic)** dataset from Kaggle, one of the examples in the project description:
https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data

It fits the assignment's requirement for a supervised, predictive dataset: it has 30 input variables (x values) and a labeled outcome (y value), `diagnosis`, where M means malignant and B means benign. It is public and healthcare-related, all features are numeric, there are no missing values, and its 569 records are small enough to work with easily.

The features describe cell nuclei measured from digitized images of breast mass samples taken by fine needle aspirate. Ten characteristics (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension) are each recorded as a mean, a standard error, and a "worst" (largest) value, giving 30 features in total.

**Class balance:** 357 benign (about 63%) and 212 malignant (about 37%).

## Methods

### Loading and exploration
The CSV is read into a pandas DataFrame. `info()`, `shape`, `value_counts()`, and `describe()` show 569 rows and 33 columns, the class balance, and how different the feature scales are (for example, `area_mean` reaches about 2,500 while `smoothness_mean` stays below 0.2).

### Removing irrelevant attributes
`id` is only an identifier and cannot predict a diagnosis, so it is dropped. `Unnamed: 32` is completely empty (caused by a trailing comma in the CSV) and is also dropped. After cleaning, the data is 569 x 31 with no missing values.

### Visualization
Four charts are used: a bar chart (class balance), a histogram (mean radius by diagnosis), a scatter chart (mean radius vs. mean concave points), and a correlation heatmap of the ten "mean" features.

### Encoding and normalization
The diagnosis is encoded as B = 0 and M = 1 (malignant is 1 because it is the clinically important class to detect). `X` holds the 30 features and `y` holds the diagnosis. Features are rescaled to the range 0 to 1 with min-max normalization (`MinMaxScaler`).

### Cross-validation
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` splits the data into 5 folds. Each model trains on 4 folds and tests on the remaining one, so every tumor is tested exactly once. "Stratified" keeps the benign/malignant ratio the same in every fold.

To avoid data leakage, normalization runs **inside** each fold through a pipeline, `make_pipeline(MinMaxScaler(), model)`. In each fold the scaler learns the minimum and maximum from the training folds only and then applies them to the test fold.

### Models
- **Gaussian Naive Bayes** (default settings)
- **Decision Tree** (default settings, `random_state=42`)

Metrics: overall accuracy, and precision and recall for each class (benign and malignant).

## Results

Mean test scores over the 5 folds:

| Metric | Naive Bayes | Decision Tree |
|---|---|---|
| Accuracy | 0.930 | 0.910 |
| Precision, benign | 0.938 | 0.920 |
| Recall, benign | 0.953 | 0.941 |
| Precision, malignant | 0.923 | 0.896 |
| Recall, malignant | 0.892 | 0.859 |
| Training accuracy | 0.939 | 1.000 |

Out of 212 malignant tumors, Naive Bayes missed 23 and the Decision Tree missed 30. Out of 357 benign tumors, Naive Bayes labeled 17 as malignant and the Decision Tree labeled 21.

## Model comparison

Naive Bayes scored slightly higher than the Decision Tree on every metric, but the gap is small (about 2 percentage points in accuracy), and it is similar in size to the fold-to-fold variation (standard deviation about 0.02 to 0.03). With only 569 records, we cannot say the difference is statistically significant.

Likely reasons for Naive Bayes' small advantage:

1. **The Decision Tree overfits.** With default settings it keeps splitting until it classifies every training record correctly, so its training accuracy is 1.000 while its test accuracy is 0.910. Naive Bayes has nearly equal training and test accuracy (0.939 vs. 0.930).
2. **Naive Bayes combines evidence from all 30 features.** Malignant and benign tumors differ consistently across many features at once, while each tree prediction follows one path that checks only a few features.
3. **Its independence assumption is violated, but classification still works.** Features such as radius, perimeter, and area are almost perfectly correlated (see the heatmap), which makes Naive Bayes' probability estimates overconfident. It usually still gives the higher probability to the correct class, so accuracy stays high.

## Conclusion

Both models predict tumor diagnosis well, with accuracy above 90%. Gaussian Naive Bayes was slightly better (93.0% accuracy and 89.2% malignant recall, compared with 91.0% and 85.9% for the Decision Tree), and the Decision Tree's perfect training accuracy shows it overfit.

## Limitations

- **Small, single-source dataset.** Only 569 tumors, all from one institution and collected decades ago, so results may not generalize to other hospitals, equipment, or patient populations.
- **Missed cancers.** Even the better model missed about 11% of malignant tumors (23 of 212), which is too many for clinical use without expert review.
- **No tuning.** Neither model was tuned. Limiting the tree's depth (pruning) would likely reduce overfitting and could change the comparison.
- **Violated assumption.** Strongly correlated features break Naive Bayes' independence assumption. Removing redundant features was not explored.
- **No external validation.** Cross-validation was done within one dataset only.
- **Class imbalance.** Benign cases outnumber malignant ones, which may make both models better at recognizing benign tumors.

**Possible next steps:** tune the Decision Tree (for example `max_depth`), apply feature selection to remove correlated features, and test other models such as Random Forest or Logistic Regression.

## AI use disclosure

Claude (Anthropic) was used to help write code and documentation for this project. All team members reviewed the results and can explain the code.

<!-- TODO before submitting: re-run the notebook and make sure every number in this README matches the notebook output. Adjust the AI disclosure so it accurately reflects what each team member did. -->
