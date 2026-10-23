# k-Nearest Neighbors

Predicts from the $k$ closest training samples: majority vote for classification, mean for regression. Nothing is learned during `fit`: the training data is stored and the work happens at prediction time.

$$
\hat{y}(x) = \operatorname{mode}\{y_i : i \in N_k(x)\}
\qquad
d_p(x, z) = \Bigl(\sum_j \lvert x_j - z_j \rvert^p\Bigr)^{1/p}
$$

$N_k(x)$ is the set of the $k$ nearest training samples. $p = 1$ gives the Manhattan distance, $p = 2$ the Euclidean distance.

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
model.fit(X_train, y_train)
model.score(X_test, y_test)
```

`KNeighborsRegressor` predicts the mean target of the neighbors and has the same parameters.

## Parameters

| Parameter | Effect |
| --- | --- |
| `n_neighbors` | Small: flexible, high variance, overfitting; large: smooth, high bias, underfitting |
| `weights` | `"uniform"`, or `"distance"` to give closer neighbors more weight |
| `p`, `metric` | Distance: `p=2` Euclidean, `p=1` Manhattan |
| `algorithm`, `leaf_size` | Speed of the neighbor search |

Choose `n_neighbors` with a validation curve or `GridSearchCV`.

## Notes

- Always scale: a feature with a large range dominates the distance.
- `predict_proba` returns the share of neighbor votes per class.
- In high dimension, every point looks equally far (curse of dimensionality), and irrelevant features hurt: select or reduce the features.
- Prediction is slow on large datasets, since every query searches the training set.
