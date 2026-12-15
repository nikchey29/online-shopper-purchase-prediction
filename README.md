# Predicting online purchase intention from website session behaviour

Code for my MSc dissertation (M598, MSc Data Science, AI and Digital Business, Gisma University of Applied Sciences, 2026).

Author: Chaithanya Vemuri

## What this project does

Most visitors to an online shop leave without buying anything. In this project I try to predict, from how a visitor behaves during a session, whether that session ends in a purchase. I also look at which behaviours matter most and what a shop could do with that information.

Research question: Which session behaviours best predict whether a visitor makes a purchase, and how can an online shop use these insights?

## Data

I use the Online Shoppers Purchasing Intention Dataset from the UCI Machine Learning Repository (Sakar and Kastro, 2018): https://doi.org/10.24432/C5F88Q

- 12,330 website sessions, one row per session
- 17 features (pages visited, time spent, bounce and exit rates, page value, month, visitor type, and others)
- Target: `Revenue`, whether the session ended in a purchase
- Only 15.5% of sessions ended in a purchase, so the data is imbalanced
- No missing values

The notebook downloads the data directly from UCI, so no data file is stored here.

## What is in the notebook

`Thesis_Online_Shopper_Purchase_Prediction.ipynb` goes through these steps:

1. Print the Python and package versions used
2. Load and explore the data (buyers vs non-buyers, visitor types, months)
3. Prepare the data (one-hot encoding of the category columns)
4. Split into 80% training and 20% test data, keeping the same share of buyers in both
5. Train four models: a baseline that always predicts "no purchase", logistic regression, a decision tree and a random forest
6. Evaluate them with accuracy, precision, recall, F1 and ROC-AUC
7. Repeat everything without the `PageValues` feature, because it is partly calculated from purchase data
8. Look at feature importance and the confusion matrix of the random forest
9. Check stability with 5-fold cross-validation

## Main results (test data)

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Baseline (always no) | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.482 | 0.738 | 0.583 | 0.892 |
| Decision tree | 0.482 | 0.853 | 0.616 | 0.909 |
| Random forest | 0.571 | 0.757 | 0.651 | 0.923 |

- The random forest gave the best balance between finding buyers and avoiding false alarms.
- The baseline reaches 84.5% accuracy while finding no buyers at all, which is why I do not rely on accuracy.
- Without `PageValues`, the random forest's F1 drops from 0.651 to 0.393 and its ROC-AUC from 0.923 to 0.767. Most of the signal comes from this one feature, but the other behaviours still predict better than chance.
- The most important features were PageValues, ExitRates, ProductRelated_Duration, ProductRelated and BounceRates.

5-fold cross-validation on the training data gave the same ranking (mean F1 ± standard deviation):

| Model | F1 |
|---|---|
| Logistic regression | 0.615 ± 0.021 |
| Decision tree | 0.630 ± 0.011 |
| Random forest | 0.675 ± 0.019 |

## How to run it

1. Open `Thesis_Online_Shopper_Purchase_Prediction.ipynb` in Google Colab (or Jupyter).
2. Choose Runtime → Run all.

No installation is needed in Colab. The results above were produced with Python 3.13.18, pandas 2.2.3, NumPy 2.4.6, matplotlib 3.10.0 and scikit-learn 1.6.1. Other versions may give very slightly different numbers.

## Limitations

- One dataset from one online shop, covering ten months of one year
- `PageValues` may contain information about the purchase itself
- Models use mostly default settings with little tuning
- The train/test split is random, not by time

## Reference

Sakar, C. and Kastro, Y. (2018) Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q
