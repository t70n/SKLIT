# Boosting Hyperparameters

## Main trade-off

`learning_rate` sets the size of each correction, `n_estimators` or `max_iter` the number of corrections. Tune them together:

- small learning rate and many trees: slower, often better;
- large learning rate and few trees: fast, but can overfit or underfit;
- many trees without early stopping: overfitting.

The simplest approach: a large iteration limit with early stopping, then tune the learning rate and the size of the trees.

## Size of the trees

Tune `max_depth` or `max_leaf_nodes` (one of the two: both limit the size of a tree) and `min_samples_leaf`. Depths of 3 to 8 are a usual range for classic gradient boosting.

## Histogram gradient boosting

```python
from scipy.stats import loguniform
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV

search = RandomizedSearchCV(
    HistGradientBoostingRegressor(max_iter=1000, early_stopping=True, random_state=42),
    param_distributions={
        "learning_rate": loguniform(0.01, 1.0),
        "max_leaf_nodes": [7, 15, 31, 63, 127],
        "min_samples_leaf": [10, 20, 50, 100],
        "l2_regularization": [0.0, 0.1, 1.0, 10.0],
    },
    n_iter=30,
    scoring="neg_mean_absolute_error",
    cv=5,
    random_state=42,
    n_jobs=-1,
)
```

After fitting, `search.best_estimator_.n_iter_` gives the number of trees chosen by early stopping.

## Classic gradient boosting

```python
from sklearn.ensemble import GradientBoostingRegressor

search = RandomizedSearchCV(
    GradientBoostingRegressor(n_estimators=1000, n_iter_no_change=5, random_state=42),
    param_distributions={
        "learning_rate": loguniform(0.01, 0.3),
        "max_depth": [2, 3, 5, 8],
        "min_samples_leaf": [1, 5, 10, 20],
        "subsample": [0.6, 0.8, 1.0],
    },
    n_iter=30,
    scoring="neg_mean_absolute_error",
    cv=5,
    random_state=42,
    n_jobs=-1,
)
```

## Random forest

Different logic: no learning rate. `max_features` decorrelates the trees, `min_samples_leaf` smooths the predictions, and `n_estimators` only needs to be large enough.

## Report

```python
import pandas as pd

search.fit(X_train, y_train)
results = pd.DataFrame(search.cv_results_)
results["mae"] = -results["mean_test_score"]
results.sort_values("mae")[["params", "mae", "std_test_score", "mean_fit_time"]].head()
```

Report the metric, the folds, the search space, the best parameters and the variation across the folds.
