# Regression Metrics

The residual is $e_i = y_i - \hat{y}_i$. Each metric aggregates the residuals differently.

| Metric | Formula | Unit | Notes |
| --- | --- | --- | --- |
| MAE | $\frac{1}{n}\sum_i \lvert y_i-\hat{y}_i \rvert$ | Target | Average error, easy to communicate; best constant: the median |
| MSE | $\frac{1}{n}\sum_i (y_i-\hat{y}_i)^2$ | Target squared | Penalizes large errors; best constant: the mean |
| RMSE | $\sqrt{\text{MSE}}$ | Target | Always $\geq$ MAE; a large gap means a few large errors |
| Median absolute error | $\operatorname{median}_i \lvert y_i-\hat{y}_i \rvert$ | Target | Typical error, ignores the largest ones |
| MAPE | $\frac{1}{n}\sum_i \frac{\lvert y_i-\hat{y}_i \rvert}{\lvert y_i \rvert}$ | Fraction | Relative error; unstable when $y$ is close to 0 |
| $R^2$ | $1-\frac{\sum_i (y_i-\hat{y}_i)^2}{\sum_i (y_i-\bar{y})^2}$ | None | 1 is perfect, 0 is as good as the mean, negative is worse |

```python
from sklearn.metrics import (
    mean_absolute_error, mean_absolute_percentage_error, median_absolute_error,
    r2_score, root_mean_squared_error,
)

y_pred = model.predict(X_test)
mean_absolute_error(y_test, y_pred)
root_mean_squared_error(y_test, y_pred)         # scikit-learn 1.4+, before: np.sqrt(mean_squared_error(...))
median_absolute_error(y_test, y_pred)
mean_absolute_percentage_error(y_test, y_pred)  # 0.15 means 15%
r2_score(y_test, y_pred)                        # same as model.score(X_test, y_test)
```

## R² or MAE

- $R^2$ has no unit: convenient to compare models on the same dataset, meaningless across datasets. It only reaches 1 when the features determine the target exactly; noise keeps the best possible $R^2$ below 1.
- MAE and RMSE keep the unit of the target, which makes them the numbers to report: "the typical error is 22 k$".

Report both, next to the score of a `DummyRegressor` on the same splits.

## Scorer names

| Metric | `scoring` |
| --- | --- |
| $R^2$ | `"r2"` |
| MAE | `"neg_mean_absolute_error"` |
| MSE | `"neg_mean_squared_error"` |
| RMSE | `"neg_root_mean_squared_error"` |
| Median absolute error | `"neg_median_absolute_error"` |
| MAPE | `"neg_mean_absolute_percentage_error"` |
| Poisson deviance | `"neg_mean_poisson_deviance"` |

Errors are negated so that higher is better: negate them back before reporting.

## Residual plots

```python
import matplotlib.pyplot as plt
from sklearn.metrics import PredictionErrorDisplay

fig, axes = plt.subplots(ncols=2, figsize=(12, 5))
PredictionErrorDisplay.from_predictions(y_test, y_pred, kind="actual_vs_predicted", ax=axes[0])
PredictionErrorDisplay.from_predictions(y_test, y_pred, kind="residual_vs_predicted", ax=axes[1])
plt.show()
```

- Actual against predicted: the points should follow the diagonal.
- Residuals against predicted: centered on 0, constant spread, no shape.
- A curve (a "banana" shape) means a missing nonlinearity; a funnel means errors proportional to the target, often fixed by a log transformation of the target.

## Transform the target

`TransformedTargetRegressor` fits on a transformed target and inverts the predictions, so the metrics stay in the original unit:

```python
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import QuantileTransformer

log_model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
quantile_model = TransformedTargetRegressor(
    regressor=model,
    transformer=QuantileTransformer(n_quantiles=300, output_distribution="normal"),
)
```

`n_quantiles` must not exceed the number of training samples.

## Counts and positive skewed targets

| Target | Model | Metric |
| --- | --- | --- |
| Counts | `PoissonRegressor` | `mean_poisson_deviance` |
| Positive, right-skewed | `GammaRegressor` | `mean_gamma_deviance` |
| Zeros and positive amounts | `TweedieRegressor(power=...)` | `mean_tweedie_deviance` |

`HistGradientBoostingRegressor` also accepts `loss="poisson"` and `loss="gamma"`.

## Which metric

| Situation | Metric |
| --- | --- |
| Error in the unit of the target | MAE, or RMSE when large errors are costly |
| Large errors much worse than small ones | RMSE, MSE |
| Outliers in the target | MAE, median absolute error |
| Relative errors over a wide target range | MAPE, or MAE on a log target |
| Comparison of models on one dataset | $R^2$ |
| Counts, positive skewed targets | Poisson, gamma or Tweedie deviance |
