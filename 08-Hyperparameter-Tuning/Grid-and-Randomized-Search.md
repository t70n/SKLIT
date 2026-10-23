# Grid and Randomized Search

Hyperparameters are chosen by cross-validation: try candidate values and keep the best mean score.

## Manual loop

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

model = Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression())])

for C in [1e-3, 1e-2, 1e-1, 1, 10]:
    model.set_params(classifier__C=C)
    scores = cross_validate(model, X_train, y_train, cv=5)["test_score"]
    print(f"C={C}: {scores.mean():.3f} +/- {scores.std():.3f}")
```

Useful to understand one parameter. A parameter of a pipeline step is named `<step>__<parameter>`; `model.get_params().keys()` lists them all.

## GridSearchCV

Tries every combination of a grid.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV

param_grid = {
    "learning_rate": [0.01, 0.1, 1],
    "max_leaf_nodes": [3, 10, 30],
}
search = GridSearchCV(HistGradientBoostingClassifier(random_state=0), param_grid=param_grid, cv=5, n_jobs=2)
search.fit(X_train, y_train)
search.best_params_
search.score(X_test, y_test)       # model refitted on the whole training set with the best parameters
```

$3 \times 3 = 9$ candidates and 5 folds: 45 fits, plus one final refit (`refit=True` by default).

A grid can be a list of grids, to search different parameters for different settings:

```python
param_grid = [
    {"kernel": ["linear"], "C": [0.1, 1, 10]},
    {"kernel": ["rbf"], "C": [0.1, 1, 10], "gamma": [0.01, 0.1, 1]},
]
```

## RandomizedSearchCV

Samples `n_iter` candidates from distributions. The cost is fixed whatever the size of the space, and continuous parameters get many more distinct values than on a grid.

```python
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV


class loguniform_int:
    """Integer version of loguniform, for integers spanning orders of magnitude."""

    def __init__(self, a, b):
        self._distribution = loguniform(a, b)

    def rvs(self, *args, **kwargs):
        return self._distribution.rvs(*args, **kwargs).astype(int)


param_distributions = {
    "learning_rate": loguniform(1e-3, 1),
    "max_leaf_nodes": loguniform_int(2, 256),
    "min_samples_leaf": loguniform_int(1, 100),
    "l2_regularization": loguniform(1e-6, 1e3),
}
search = RandomizedSearchCV(
    HistGradientBoostingClassifier(random_state=0),
    param_distributions=param_distributions,
    n_iter=20,
    cv=5,
    random_state=0,
    n_jobs=2,
)
search.fit(X_train, y_train)
```

| Distribution | For |
| --- | --- |
| `loguniform(a, b)` | Positive values over several orders of magnitude: `C`, `alpha`, `gamma`, `learning_rate` |
| `uniform(loc, scale)` | Linear scale, values in `[loc, loc + scale]` |
| `randint(low, high)` | Integers in `[low, high)` |
| A list | Values sampled uniformly, for categorical choices |

`loguniform` gives the same probability to `[0.001, 0.01]`, `[0.01, 0.1]` and `[0.1, 1]`, which matches how these parameters act.

## Results

| Attribute | Content |
| --- | --- |
| `best_params_` | Best combination |
| `best_score_` | Mean cross-validated score of the best combination |
| `best_estimator_` | Model refitted on the whole training set |
| `cv_results_` | Scores, times and parameters of every candidate |

```python
import pandas as pd

results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
results[["params", "mean_test_score", "std_test_score"]].head()
```

Options: `scoring` (with several metrics, `refit="<metric>"`), `cv` (integer or splitter), `n_jobs`, `return_train_score=True`.

## Grid or random

| | Grid search | Randomized search |
| --- | --- | --- |
| Cost | Product of the numbers of values: explodes with many parameters | `n_iter` × number of folds, fixed |
| Continuous parameters | Grid points only | Sampled from a distribution |
| Use | Few parameters, small grid | Many parameters, large space |

`HalvingGridSearchCV` and `HalvingRandomSearchCV` (experimental) discard poor candidates early.

## `best_score_` is optimistic

It was computed on the folds used to choose the best candidate. Estimate the tuned model on an untouched test set or with nested cross-validation.
