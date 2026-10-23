# Train/Test Split

A model evaluated on its own training data gets an optimistic score. Keep a test set aside to estimate the performance on new data.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)
```

- `test_size=0.25` is the default: 75% for training, 25% for testing.
- Rows are shuffled by default (`shuffle=True`); `random_state` makes the split reproducible.

## Stratified split

For classification, keep the class proportions identical in both sets:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
```

## When not to split at random

- **Time series**: train on the past and test on the future (`shuffle=False` or `TimeSeriesSplit`).
- **Groups** (several rows per patient, customer or writer): keep each group on one side only (`GroupShuffleSplit`, `GroupKFold`).

## Training, validation and test sets

| Set | Used for |
| --- | --- |
| Training | Fit the model |
| Validation (usually cross-validation on the training set) | Compare models, choose hyperparameters |
| Test | Final estimate, used once at the end |

A score used to choose a model becomes optimistic. This is why the test set must never be used for tuning.

## Evaluate

```python
model.fit(X_train, y_train)
model.score(X_test, y_test)   # accuracy for a classifier, R² for a regressor
```

## Limits

A single split gives a single score that depends on the random draw, especially on small datasets. Use cross-validation for a reliable estimate and keep the test set for the final model.

Preprocessing (scaling, imputation, encoding) is fitted on the training set only: put it in a `Pipeline`.
