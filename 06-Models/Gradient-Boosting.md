# Gradient Boosting

Builds an additive model of shallow regression trees, one at a time. Each new tree fits the negative gradient of the loss at the current predictions; for the squared error, this is the residual:

$$
F_m(x) = F_{m-1}(x) + \eta\, h_m(x)
\qquad
r_i^{(m)} = y_i - F_{m-1}(x_i)
$$

$\eta$ is the `learning_rate`. For classification, $F$ is a score turned into a probability by a sigmoid (binary) or a softmax (multiclass).

```python
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42)
model.fit(X_train, y_train)
```

## Parameters

| Parameter | Effect |
| --- | --- |
| `n_estimators` | Number of trees |
| `learning_rate` | Size of each correction: a smaller value needs more trees and often generalizes better |
| `max_depth`, `max_leaf_nodes` | Size of each tree, shallow by design (depth 3 by default) |
| `min_samples_leaf` | Smoothness of the leaves |
| `subsample` | Below 1.0, each tree sees a random share of the rows (stochastic gradient boosting) |
| `max_features` | Features tried at each split |
| `loss` (regressor) | `"squared_error"`, `"absolute_error"`, `"huber"`, `"quantile"` |
| `n_iter_no_change`, `validation_fraction`, `tol` | Early stopping |

Tune `learning_rate` and the number of trees together.

## Early stopping

```python
model = GradientBoostingRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    n_iter_no_change=10,
    validation_fraction=0.1,
    random_state=42,
)
model.fit(X_train, y_train)
model.n_estimators_          # number of trees actually fitted
```

## Notes

- No scaling needed. Encode the categorical features. Missing values are not supported: impute first.
- Slow on large datasets: histogram gradient boosting is much faster above about 10,000 samples.
- Unlike a random forest, too many trees can overfit.
- `score` returns the accuracy for the classifier and $R^2$ for the regressor.
