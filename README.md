# Loan Default Predictor

A Python machine-learning prototype that trains two classifiers to predict whether a LendingClub loan will be fully paid or default/charged off. It compares Logistic Regression with XGBoost and can run both models on one example loan.

> **Use responsibly:** This is an educational prototype, not a validated credit-risk system. Its reported default recall is very low, so it misses most defaults.

## Project architecture

```text
LendingClub CSV files
        |
        v
LoanDefault.dataPRocess()
  - Selects columns from loan_amnt through pymnt_plan in accepted loans
  - Maps loan_status to 0 (Fully Paid) or 1 (Default / Charged Off)
  - Fills missing numeric values with medians and categorical values with UNKNOWN
  - Label-encodes categorical columns and standardizes numeric columns
        |
        v
LoanDefault.Model_Training()
  - Splits the processed data into 80% training / 20% test (random_state=42)
  - Trains Logistic Regression and XGBoost
  - Reports accuracy, precision, mean squared error, F1, and recall
        |
        +----> Plots model accuracy
        |
        v
LoanDefault.predict_external()
  - Encodes and scales the example loan using the fitted transformations
  - Prints each model's prediction
```

### Main files

- `Loandefault.py` — data loading and preprocessing, model training and evaluation, example input, prediction, and accuracy plot.
- `data/accepted_2007_to_2018Q4.csv` — accepted-loan records used to train and test the models.
- `data/rejected_2007_to_2018Q4.csv` — also loaded and inspected by the script, but not used to train or evaluate the models.

The `data/` directory is ignored by Git. Add the LendingClub CSV files locally; do not commit large datasets or personal data.

## Setup and run

Use Python with the packages imported by the script:

```powershell
python -m pip install pandas numpy scikit-learn xgboost matplotlib
```

Place the two CSV files under `data/`, then run from the project root:

```powershell
python Loandefault.py
```

The script prints evaluation metrics, opens an accuracy chart, and prints predictions for the sample loan defined in `external_input()`. Training and preprocessing operate on the full accepted-loan dataset, so the first run may take time and require substantial memory.

## Models used

### Logistic Regression

Despite its name, Logistic Regression is a classification algorithm. It combines the input features into a weighted score and converts that score into a probability for the default class. It is a useful baseline for this binary prediction task: it trains quickly, is relatively simple to interpret, and can show whether a linear relationship between the encoded loan features and default risk is informative. The project standardizes numeric columns, which is helpful for a model whose learned coefficients depend on feature scale.

Its limitation is that it learns a linear decision boundary unless feature interactions or nonlinear transformations are added. Also, label-encoded categories are treated as ordered numeric values, which may not represent their real relationships.

### XGBoost

XGBoost is a gradient-boosted decision-tree classifier. It builds trees in sequence, with later trees learning to correct errors made by earlier ones. This makes it useful for structured loan data: it can learn nonlinear patterns and interactions between features without requiring those relationships to be specified manually.

The script uses `XGBClassifier` with `eval_metric='logloss'` and `random_state=42`. In the reported run it performs somewhat better than Logistic Regression on all four listed metrics, but the improvement does not make default detection reliable: recall remains only about 8%. XGBoost can model more complex patterns, but it does not automatically solve class imbalance, data leakage, or poor feature preparation.

### Why compare both?

Logistic Regression provides a straightforward baseline; XGBoost tests whether a more flexible model can find patterns the linear model misses. Comparing their results helps assess whether that added flexibility helps on this dataset. Here, XGBoost is the stronger of the two in the reported test results, but neither model is effective at identifying most defaults yet. Their use is valuable for comparison and experimentation—not evidence that the current predictor is ready for real lending decisions.

## Reported results

The following values are from the output provided for this project. Class `1` is the default/charged-off class.

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7983 | 0.4829 | 0.0660 | 0.1162 |
| XGBoost | 0.8021 | 0.5491 | 0.0807 | 0.1407 |

Although accuracy is about 80%, recall is only about 7–8%: the models identify very few of the loans that default. The printed “Loss” values (0.2017 and 0.1979) are mean squared errors calculated from hard class predictions; they are not the models' training loss.

## Known issues and how to address them

1. **Defaults are largely missed.** The low recall and F1 make accuracy a misleading headline metric, especially when default and fully-paid classes are imbalanced. Inspect the class distribution and confusion matrix; tune the decision threshold using a validation set; consider class weighting or resampling on training data; and select models using recall, F1, or precision-recall AUC. Re-evaluate the final choice once on an untouched test set.
2. **Preprocessing happens before the train/test split.** Imputation values, label-encoder classes, and scaling statistics are learned from the full dataset in `dataPRocess()`, before `Model_Training()` splits it. This leaks information from test data into training. Split the raw rows first, then fit preprocessing only on the training partition and apply those fitted transformations to validation, test, and external inputs. A scikit-learn `Pipeline` / `ColumnTransformer` can keep these steps together.
3. **Label encoding gives categories arbitrary numeric order.** This can imply an unintended ordering, particularly for Logistic Regression. Prefer one-hot encoding for nominal categories, with an explicit policy for unseen categories at prediction time, and persist/reuse the fitted preprocessing pipeline.
4. **The reported “Loss” label is ambiguous.** The code prints mean squared error under that label. Rename it to “Mean squared error” (or calculate and clearly label a probability-based loss such as log loss).
5. **The example loan is hard-coded.** `external_input()` contains one sample, and `predict_external()` raises an error if it encounters an unseen category. Accept real input only after validating that it has the same feature schema as training and applying the exact fitted preprocessing steps.

Until preprocessing leakage and the low default recall are addressed and re-tested, treat these predictions as a demonstration only—not as a basis for lending decisions.
