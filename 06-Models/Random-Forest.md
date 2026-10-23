# Random Forest

An ensemble of decision trees with two sources of randomness: each tree is fitted on a bootstrap sample of the rows, and each split only considers a random subset of the features. Averaging many decorrelated deep trees reduces the variance of a single tree.

$$
\hat{f}(x)=\frac{1}{B}\sum_{b=1}^{B}f_b(x)
$$

Regression averages the predictions of the $B$ trees; classification averages their class probabilities.

```python
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

model = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42)
model.fit(X_train, y_train)
model.score(X_test, y_test)
```

## Parameters

| Parameter | Effect |
| --- | --- |
| `n_estimators` | Number of trees: more is stabler and slower, never worse |
| `max_features` | Features tried at each split, lower decorrelates the trees. Default: `"sqrt"` for classification, `1.0` (all) for regression |
| `max_depth`, `max_leaf_nodes` | Size of the trees, fully grown by default |
| `min_samples_leaf` | Larger leaves give smoother predictions |
| `max_samples` | Size of each bootstrap sample |
| `oob_score=True` | Score on the out-of-bag rows |
| `class_weight` | Weights for imbalanced classes |
| `n_jobs=-1` | Use every CPU core |

## Bootstrap and out-of-bag samples

A bootstrap sample draws $n$ rows with replacement: some rows appear several times and about 37% never appear. These out-of-bag rows give a free validation score:

```python
model = RandomForestRegressor(n_estimators=300, oob_score=True, random_state=42).fit(X_train, y_train)
model.oob_score_
```

Use it as a quick check; compare models with cross-validation.

## Bagging any model

`BaggingClassifier` and `BaggingRegressor` apply the same idea to any base model, without the random features at each split:

```python
from sklearn.ensemble import BaggingRegressor
from sklearn.neighbors import KNeighborsRegressor

bagging = BaggingRegressor(KNeighborsRegressor(), n_estimators=50, max_samples=0.5, random_state=42)
```

A random forest is bagging of trees plus random features at each split, which makes it the usual choice for trees.

## Individual trees

```python
import numpy as np

tree_predictions = np.array([tree.predict(X_test.to_numpy()) for tree in model.estimators_])
np.allclose(tree_predictions.mean(axis=0), model.predict(X_test))   # True
```

The trees are fitted on arrays without feature names, hence `.to_numpy()`.

## Feature importance

```python
import pandas as pd

pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
```

Impurity importance favors continuous and high-cardinality features. Permutation importance on held-out data is more reliable.

## Notes

- No scaling needed; categorical features with `OrdinalEncoder`.
- Missing values are handled natively since scikit-learn 1.4.
- Strong default for tabular data, but heavy in memory and slow to predict with many deep trees.
- Regression predictions stay within the range of the training targets: no extrapolation.
