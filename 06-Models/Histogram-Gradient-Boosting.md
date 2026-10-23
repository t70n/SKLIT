# Histogram Gradient Boosting

`HistGradientBoostingClassifier` and `HistGradientBoostingRegressor` are the fast gradient boosting of scikit-learn. Each feature is first binned into at most 255 values, and splits are searched over the bins instead of every distinct value. Same algorithm as classic gradient boosting, much faster, with native support of missing values and categorical features: the strong default for tabular data.

```python
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

model = HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.05, early_stopping=True, random_state=42)
model.fit(X_train, y_train)
model.n_iter_                 # iterations used before early stopping
```

## Parameters

| Parameter | Effect |
| --- | --- |
| `max_iter` | Maximum number of trees |
| `learning_rate` | Size of each correction |
| `max_leaf_nodes` (31), `max_depth` | Size of each tree |
| `min_samples_leaf` (20) | Smoothness of the leaves |
| `l2_regularization` | Shrinks the leaf values |
| `max_bins` (255) | Number of bins per feature |
| `early_stopping` | `"auto"`: on above 10,000 samples |
| `validation_fraction`, `n_iter_no_change`, `tol` | Early stopping settings |
| `loss` (regressor) | `"squared_error"`, `"absolute_error"`, `"gamma"`, `"poisson"`, `"quantile"` |
| `class_weight` (classifier) | Weights for imbalanced classes |

With early stopping, set a large `max_iter` and let the model stop by itself.

## Missing values

Handled natively: at each split, the samples with a missing value go to the side that reduces the loss most. No imputer is needed.

## Categorical features

```python
X = X.astype({"workclass": "category", "occupation": "category"})
model = HistGradientBoostingClassifier(categorical_features="from_dtype")
```

`categorical_features` accepts `"from_dtype"` (columns of `category` dtype, the default since scikit-learn 1.6), column names, indices or a boolean mask. A feature can have at most `max_bins` categories. Unknown categories at prediction time are treated as missing values. The alternative is an `OrdinalEncoder` in a pipeline.

## Notes

- No scaling needed.
- The classifier has `predict_proba` and `decision_function`.
- Binning is an approximation: on small datasets, classic gradient boosting can be slightly better.
