# Dummy Models

`DummyClassifier` and `DummyRegressor` ignore the features and apply a fixed rule. They give the score that any useful model must beat: a model that does not clearly beat its dummy baseline has learned nothing.

```python
from sklearn.dummy import DummyClassifier, DummyRegressor

dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
dummy.score(X_test, y_test)          # accuracy of always predicting the majority class
```

## DummyClassifier

| `strategy` | Prediction | Expected accuracy, binary with positive share $p<0.5$ |
| --- | --- | --- |
| `"prior"` (default) | Majority class; `predict_proba` returns the class distribution | $1-p$ |
| `"most_frequent"` | Majority class | $1-p$ |
| `"stratified"` | Random, following the training class distribution | $p^2+(1-p)^2$ |
| `"uniform"` | Random, every class equally likely | $0.5$ |
| `"constant"` | The class given by `constant` | $p$ for the minority class |

Every strategy has an expected balanced accuracy of $1/K$ for $K$ classes, $0.5$ for a binary problem. This is why balanced accuracy is easier to read on imbalanced data: its chance level does not depend on the class proportions.

Example: with 76% negatives, always predicting "negative" gives an accuracy of 0.76. A model at 0.77 is barely better.

## DummyRegressor

| `strategy` | Constant prediction | Best constant for |
| --- | --- | --- |
| `"mean"` (default) | Mean of `y_train` | MSE |
| `"median"` | Median of `y_train` | MAE |
| `"quantile"` | Quantile given by `quantile` | Pinball loss |
| `"constant"` | Value given by `constant` | - |

$R^2 = 0$ means "as good as predicting the mean". The dummy regressor predicts the training mean, so its test $R^2$ is close to 0, usually slightly negative. A model with a negative $R^2$ is worse than this baseline.

## Compare on the same splits

```python
import pandas as pd
from sklearn.model_selection import ShuffleSplit, cross_validate
from sklearn.tree import DecisionTreeRegressor

cv = ShuffleSplit(n_splits=30, test_size=0.2, random_state=0)
scoring = "neg_mean_absolute_error"

errors = pd.DataFrame({
    "Decision tree": -cross_validate(DecisionTreeRegressor(), X, y, cv=cv, scoring=scoring)["test_score"],
    "Dummy (median)": -cross_validate(DummyRegressor(strategy="median"), X, y, cv=cv, scoring=scoring)["test_score"],
})
errors.describe()
errors.plot.hist(bins=50, edgecolor="black")
```

The same `cv` object gives the same splits to both models. Clearly separated histograms mean the model really learned something. The dummy ignores the features, so it needs no preprocessing.
