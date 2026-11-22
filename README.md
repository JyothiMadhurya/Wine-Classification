# Wine Quality Classification (White Wine)

Predicts the quality grade (3–9) of white wines from 11 physicochemical measurements, such as acidity, residual sugar, sulphates and alcohol. The notebook compares a **Support Vector Machine** with a **Random Forest**, handles the strongly imbalanced classes, and evaluates the best model on a held-out test set.

## Results

| Evaluation | SVM | Random Forest |
|---|---|---|
| Repeated K-fold CV accuracy (3 folds × 10 repeats), original training data | 0.568 ± 0.009 | 0.651 ± 0.013 |
| Repeated K-fold CV accuracy, re-balanced training data | 0.726 ± 0.006 | 0.916 ± 0.005 |

**Final model:** Random Forest trained on the re-balanced data.
**Held-out test set** (980 wines, stratified 20% split): **accuracy 0.65**, weighted F1-score 0.64.

> The re-balanced cross-validation scores are computed after resampling, so duplicated samples can appear in both training and validation folds. The held-out test accuracy is the most reliable measure of real performance.

## Approach

1. **Exploratory data analysis:** summary statistics, class distribution and a correlation heatmap.
2. **Preparation:** stratified 80/20 train/test split and feature scaling with `StandardScaler`.
3. **Model comparison:** SVM vs Random Forest with repeated K-fold cross-validation.
4. **Class imbalance:** `RandomOverSampler` + `RandomUnderSampler` in an imbalanced-learn pipeline.
5. **Evaluation:** confusion matrix, classification report, feature importances and an ROC curve.

## Dataset

[Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality) from the UCI Machine Learning Repository, white-wine file `winequality-white.csv` (4,898 wines, semicolon-separated). The dataset is not included in this repository.

## Run it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
jupyter notebook "white wine.ipynb"
```

Download `winequality-white.csv` and update the path in the `read_csv` call at the top of the notebook.

## Tech

Python · pandas · scikit-learn · imbalanced-learn · Matplotlib · seaborn
