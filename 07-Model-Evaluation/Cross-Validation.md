# Cross-Validation

Splits the data several times into a training part and a test part, fits the model on each training part and scores it on the matching test part. More reliable than a single split, and the spread of the scores shows the uncertainty.

```python
from sklearn.model_selection import cross_val_score, cross_validate

scores = cross_val_score(model, X, y, cv=5)
print(f"{scores.mean():.3f} +/- {scores.std():.3f}")

results = cross_validate(model, X, y, cv=5, scoring=["accuracy", "balanced_accuracy"], return_train_score=True)
```

Pass the whole pipeline: each fold refits the preprocessing on its own training part.

## K-fold

```text
Fold 1: [test ] [train] [train] [train] [train]
Fold 2: [train] [test ] [train] [train] [train]
Fold 3: [train] [train] [test ] [train] [train]
Fold 4: [train] [train] [train] [test ] [train]
Fold 5: [train] [train] [train] [train] [test ]
```

Every sample is used once for testing.

## Output of `cross_validate`

| Key | Content |
| --- | --- |
| `test_score`, or `test_<metric>` | One score per fold |
| `train_score` | With `return_train_score=True`; compare it with the test score to spot overfitting |
| `fit_time`, `score_time` | Time per fold |
| `estimator` | With `return_estimator=True`: the fitted model of each fold |
| `indices` | With `return_indices=True`: training and test indices of each fold |

## The `cv` argument

- An integer `k`: `StratifiedKFold(k)` for a classifier, `KFold(k)` otherwise, both without shuffling. Default: 5.
- A splitter object, such as `KFold(n_splits=5, shuffle=True, random_state=0)`.
- An iterable of `(train_indices, test_indices)` pairs.

## Choose the splitter

| Data | Risk of a naive split | Splitter |
| --- | --- | --- |
| Independent samples | - | `KFold(shuffle=True)`, `ShuffleSplit` |
| Classification | Folds with different proportions, or without a rare class | `StratifiedKFold`, `StratifiedShuffleSplit` |
| Rows sorted by class or by source | Folds that do not represent the data | Shuffle, or stratify |
| Several rows per entity (patient, customer, writer) | The model recognizes the entity | `GroupKFold`, `GroupShuffleSplit`, `LeaveOneGroupOut`, `StratifiedGroupKFold` |
| Time series | Training on the future | `TimeSeriesSplit` |

Standard K-fold assumes i.i.d. samples: independent and identically distributed. When this is false, the score is optimistic.

### Stratification

A dataset sorted by class (iris: 50 rows per species) split by `KFold(3)` without shuffling puts one whole class in each test fold: the model never sees that class and scores 0. `StratifiedKFold` keeps the class proportions in every fold; it is the default for classifiers when `cv` is an integer.

### Groups

```python
from sklearn.model_selection import GroupKFold

scores = cross_val_score(model, X, y, groups=groups, cv=GroupKFold(n_splits=5))
```

All the samples of a group stay on the same side of the split. Otherwise, samples of the same writer or patient are in both training and test, and the score is too high for new writers or patients.

### Time series

```python
from sklearn.model_selection import TimeSeriesSplit

cv = TimeSeriesSplit(n_splits=5, gap=0)
```

Always trains on the past and tests on the following period. The training window grows at each split; `max_train_size` makes it slide; `gap` leaves samples out between training and test, against leakage through lagged features. Sort the rows by time first.

## Repeated and random splits

- `ShuffleSplit(n_splits=50, test_size=0.2)`: independent random splits; the test sets can overlap.
- `RepeatedKFold`, `RepeatedStratifiedKFold`: K-fold repeated with different shuffles, for a stabler estimate.
- `LeaveOneOut`: one sample per test set; expensive and high variance.

## Compare with a baseline

```python
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import ShuffleSplit

cv = ShuffleSplit(n_splits=30, test_size=0.2, random_state=0)
scores = pd.DataFrame({
    "model": cross_val_score(model, X, y, cv=cv),
    "dummy": cross_val_score(DummyClassifier(strategy="most_frequent"), X, y, cv=cv),
})
scores.plot.hist(bins=30, alpha=0.7, edgecolor="black")
```

The same `cv` object gives both models the same splits, so the comparison is paired. Separated histograms mean a real difference.

## Coefficients across folds

```python
results = cross_validate(model, X, y, cv=10, return_estimator=True)
coefficients = pd.DataFrame(
    [fitted[-1].coef_.ravel() for fitted in results["estimator"]],
    columns=results["estimator"][0][:-1].get_feature_names_out(),
)
coefficients.agg(["mean", "std"]).T
```

A coefficient that changes sign from one fold to another is not reliable.

## Score of a tuned model

When cross-validation scores are used to choose hyperparameters, the best score is optimistic: estimate the tuned model with nested cross-validation or a separate test set.
