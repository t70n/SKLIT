# Scaling

Scaling puts numerical features on comparable ranges. It matters for models based on distances or gradients and for regularized models; trees do not need it.

| Model | Scaling |
| --- | --- |
| k-NN, SVM, PCA, k-means | Required |
| Logistic regression, Ridge, Lasso, neural networks | Recommended: faster convergence, same penalty for every feature |
| Decision trees, random forests, gradient boosting | Not needed |

## Scalers

| Scaler | Transformation | Outliers |
| --- | --- | --- |
| `StandardScaler` | $z = \frac{x - \mu}{\sigma}$: mean 0, standard deviation 1 | Sensitive |
| `MinMaxScaler` | $\frac{x - x_{min}}{x_{max} - x_{min}}$: range $[0, 1]$ | Very sensitive |
| `RobustScaler` | $\frac{x - \text{median}}{IQR}$ | Robust |
| `MaxAbsScaler` | $\frac{x}{\max \lvert x \rvert}$: range $[-1, 1]$, keeps sparse data sparse | Very sensitive |

The statistics are learned by `fit` on the training set (`mean_`, `scale_`, `data_min_`, `data_max_`) and reused by `transform`.

## Usage

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)     # training mean and std, never refit on the test set
```

The scaled test set is not exactly centered: this is expected.

In practice, put the scaler in a pipeline so that cross-validation refits it in every fold:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

model = make_pipeline(StandardScaler(), LogisticRegression())
```

## Options

```python
from sklearn.preprocessing import MinMaxScaler

StandardScaler(with_mean=False)                   # sparse input such as one-hot output: centering would densify it
MinMaxScaler(feature_range=(-1, 1))
MinMaxScaler(clip=True)                           # clip test values outside the training range
StandardScaler().set_output(transform="pandas")   # return a DataFrame with the column names
```

## Notes

- `StandardScaler` uses the population standard deviation (`ddof=0`). A constant feature gets a scale of 1 instead of a division by zero.
- Scaling does not make a skewed distribution normal: use `np.log1p`, `PowerTransformer` or `QuantileTransformer`.
- Without `clip=True`, `MinMaxScaler` maps test values outside the training range below 0 or above 1.
- After standardization, the coefficients of a linear model are comparable across features, in standard-deviation units.
