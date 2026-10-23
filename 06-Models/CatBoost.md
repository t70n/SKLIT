# CatBoost

External gradient boosting library (`pip install catboost`) built for categorical features: categories are encoded internally with ordered target statistics, without leakage. Its trees are symmetric (oblivious): every node of a level uses the same split, which makes them fast and regular.

```python
from catboost import CatBoostClassifier

model = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, verbose=False, random_seed=42)
model.fit(X_train, y_train, cat_features=["workclass", "education", "occupation"])
model.predict_proba(X_test)
```

`CatBoostRegressor` works the same way, with `loss_function="RMSE"` or `"MAE"`. Categorical columns are passed raw, as strings: no one-hot or ordinal encoding.

## Ordered target statistics

A category is replaced by a smoothed mean of the target, computed only from the rows placed before the current one in a random permutation:

$$
\operatorname{Enc}(x_i)=\frac{\sum_{j<i}\mathbf{1}[x_j=x_i]\,y_j+aP}{\sum_{j<i}\mathbf{1}[x_j=x_i]+a}
$$

$P$ is a prior and $a$ a smoothing weight. A row never uses its own target, which removes the leakage of a naive target encoding. Ordered boosting applies the same principle to the model updates.

## Parameters

| Parameter | Effect |
| --- | --- |
| `iterations`, `learning_rate` | Number of trees and size of each correction |
| `depth` | Depth of the symmetric trees, 6 by default |
| `l2_leaf_reg` | L2 penalty on the leaf values |
| `loss_function` | `"Logloss"`, `"MultiClass"`, `"RMSE"`, `"MAE"`, ... |
| `cat_features` | Names or indices of the categorical columns |

## Early stopping

```python
model.fit(
    X_train, y_train,
    cat_features=categorical_columns,
    eval_set=(X_valid, y_valid),
    early_stopping_rounds=50,
)
```

## Notes

- Strong with many or high-cardinality categorical features, with little preprocessing.
- No scaling needed; missing numerical values are supported.
- Represent missing categories consistently and keep a single type per categorical column.
