# California Housing: Gradient Boosting

Classic gradient boosting against a random forest, early stopping, then a histogram gradient boosting model tuned with nested cross-validation.

Dataset: California housing, downloaded by scikit-learn on first use. The target is in hundreds of thousands of dollars, converted here to k$.

```python
from sklearn.datasets import fetch_california_housing

X, y = fetch_california_housing(return_X_y=True, as_frame=True)
y = y * 100
```

## 1. Gradient boosting against a random forest

```python
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import cross_validate

models = {
    "Gradient boosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
    "Random forest": RandomForestRegressor(n_estimators=200, n_jobs=2, random_state=42),
}
for name, model in models.items():
    results = cross_validate(model, X, y, scoring="neg_mean_absolute_error", n_jobs=2)
    mae = -results["test_score"]
    print(f"{name}: MAE {mae.mean():.1f} +/- {mae.std():.1f} k$, "
          f"fit {results['fit_time'].mean():.1f} s, predict {results['score_time'].mean():.2f} s")
```

Compare the errors and the times: boosting uses shallow trees, so it usually predicts faster than a forest of deep trees.

## 2. Early stopping

```python
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = GradientBoostingRegressor(
    n_estimators=1000, learning_rate=0.05, n_iter_no_change=5, validation_fraction=0.1, random_state=42
)
model.fit(X_train, y_train)
print(f"Test MAE: {mean_absolute_error(y_test, model.predict(X_test)):.1f} k$, trees used: {model.n_estimators_}")
```

Early stopping uses a validation fraction of the training set; the test set stays untouched.

## 3. Histogram gradient boosting with nested cross-validation

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, KFold

search = GridSearchCV(
    HistGradientBoostingRegressor(max_iter=1000, early_stopping=True, random_state=42),
    param_grid={"max_depth": [3, 8], "max_leaf_nodes": [15, 31], "learning_rate": [0.1, 1.0]},
    scoring="neg_mean_absolute_error",
    cv=3,
    n_jobs=2,
)
outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)
results = cross_validate(
    search, X, y, cv=outer_cv, scoring="neg_mean_absolute_error", return_estimator=True, n_jobs=2
)
print(f"Nested MAE: {-results['test_score'].mean():.1f} +/- {results['test_score'].std():.1f} k$")

for fold, fitted_search in enumerate(results["estimator"], start=1):
    print(fold, fitted_search.best_params_, "trees:", fitted_search.best_estimator_.n_iter_)
```

`n_iter_` is below `max_iter` when early stopping ends the training.

## 4. Inner results over the outer folds

```python
import pandas as pd

inner = pd.concat(
    [pd.DataFrame(fitted.cv_results_).assign(outer_fold=fold)
     for fold, fitted in enumerate(results["estimator"], start=1)],
    ignore_index=True,
)
inner["mae"] = -inner["mean_test_score"]
inner.groupby(["param_max_depth", "param_max_leaf_nodes", "param_learning_rate"])["mae"].agg(["mean", "std"]).sort_values("mean")
```

A combination that ranks first in every outer fold is a stable choice. The outer test folds are never used to choose the parameters.
