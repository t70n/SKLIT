# XGBoost

External gradient boosting library (`pip install xgboost`) with an explicit regularization of the trees and a second-order approximation of the loss. Fast and accurate on tabular data, with a scikit-learn interface.

```python
from xgboost import XGBClassifier, XGBRegressor

model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
)
model.fit(X_train, y_train)
model.score(X_test, y_test)
```

## Objective

Each new tree $f_t$ is added with a learning rate: $F_t(x)=F_{t-1}(x)+\eta f_t(x)$. With $g_i$ and $h_i$ the first and second derivatives of the loss at the current prediction, the tree minimizes:

$$
\sum_i\left[g_if_t(x_i)+\frac{1}{2}h_if_t(x_i)^2\right]+\gamma T+\frac{1}{2}\lambda\sum_{j=1}^{T}w_j^2
$$

$T$ is the number of leaves and $w_j$ the leaf values. A split is kept only when its gain is positive:

$$
\text{gain}=\frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma
$$

$G$ and $H$ are the sums of $g_i$ and $h_i$ in each child.

## Parameters

| Parameter | Effect |
| --- | --- |
| `n_estimators`, `learning_rate` | Number of trees and size of each correction, tuned together |
| `max_depth`, `max_leaves` | Size of each tree |
| `min_child_weight` | Minimum Hessian sum in a child: higher is more conservative |
| `subsample`, `colsample_bytree` | Share of rows and of features per tree: below 1.0 reduces variance |
| `reg_lambda`, `reg_alpha` | L2 and L1 penalties on the leaf values |
| `gamma` | Minimum gain to split |

## Early stopping

```python
from sklearn.model_selection import train_test_split

X_fit, X_valid, y_fit, y_valid = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
)
model = XGBClassifier(n_estimators=2000, learning_rate=0.05, early_stopping_rounds=50, eval_metric="logloss")
model.fit(X_fit, y_fit, eval_set=[(X_valid, y_valid)], verbose=False)
model.best_iteration
```

The validation set comes from the training data; the test set is never used in `eval_set`. Since XGBoost 1.6, `early_stopping_rounds` is a constructor parameter.

## Notes

- No scaling needed; missing values are handled natively.
- Categorical features: encode them, or use `enable_categorical=True` with columns of `category` dtype.
- Many interacting parameters: tune them with a randomized search and cross-validation.
