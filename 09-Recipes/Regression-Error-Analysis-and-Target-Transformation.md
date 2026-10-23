# Regression Error Analysis and Target Transformation

Evaluate a linear regression on house prices with several metrics, read its residual plots, and improve it by transforming the target.

Dataset: `house_prices.csv` (Ames housing), target `SalePrice` converted to thousands of dollars.

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ames_housing = pd.read_csv("../datasets/house_prices.csv")
data = ames_housing.drop(columns="SalePrice").select_dtypes(np.number)
target = ames_housing["SalePrice"] / 1000

data_train, data_test, target_train, target_test = train_test_split(
    data, target, shuffle=True, random_state=0
)
```

Missing values are written `"?"` in this file. Read without `na_values="?"`, the incomplete columns are parsed as text, so `select_dtypes(np.number)` keeps the complete numerical columns only. To use them all, read with `na_values="?"` and add a `SimpleImputer` to the pipeline.

## 1. Baseline and linear model

```python
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

regressor = LinearRegression().fit(data_train, target_train)
dummy = DummyRegressor(strategy="mean").fit(data_train, target_train)

print(f"R2 linear regression: {regressor.score(data_test, target_test):.3f}")
print(f"R2 dummy: {dummy.score(data_test, target_test):.3f}")
```

## 2. Errors in k$

```python
from sklearn.metrics import (
    mean_absolute_error, mean_absolute_percentage_error, median_absolute_error,
)


def report_errors(y_true, y_pred):
    print(f"MAE: {mean_absolute_error(y_true, y_pred):.1f} k$")
    print(f"Median absolute error: {median_absolute_error(y_true, y_pred):.1f} k$")
    print(f"MAPE: {mean_absolute_percentage_error(y_true, y_pred):.1%}")


target_predicted = regressor.predict(data_test)
report_errors(target_test, target_predicted)
```

The MAE is the average error, the median absolute error the typical one, the MAPE the relative one.

## 3. Residual plots

```python
import matplotlib.pyplot as plt
from sklearn.metrics import PredictionErrorDisplay


def plot_errors(y_true, y_pred, title):
    fig, axes = plt.subplots(ncols=2, figsize=(13, 5))
    for ax, kind in zip(axes, ["actual_vs_predicted", "residual_vs_predicted"]):
        PredictionErrorDisplay.from_predictions(
            y_true, y_pred, kind=kind, scatter_kwargs={"alpha": 0.5}, ax=ax
        )
    fig.suptitle(title)
    plt.show()


plot_errors(target_test, target_predicted, "Without target transformation")
```

The residuals are not centered on 0 over the whole range (a "banana" shape) and their spread grows with the price: the model can be improved, here by transforming the right-skewed target.

## 4. Transform the target

```python
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import QuantileTransformer

transformed_model = TransformedTargetRegressor(
    regressor=LinearRegression(),
    transformer=QuantileTransformer(n_quantiles=900, output_distribution="normal"),
)
transformed_model.fit(data_train, target_train)
target_predicted = transformed_model.predict(data_test)

report_errors(target_test, target_predicted)
plot_errors(target_test, target_predicted, "With a quantile transformation of the target")
```

The regressor is fitted on a normally distributed version of the target, and the predictions are transformed back, so the errors stay in k$. `n_quantiles` must not exceed the number of training samples.

## Results

| Metric | Without transformation | With transformation |
| --- | ---: | ---: |
| MAE | 22.6 k$ | 17.4 k$ |
| Median absolute error | 14.1 k$ | 10.3 k$ |
| MAPE | 13.6% | 9.9% |

Every error drops and the residuals are better balanced around zero.

## Variant: a model for positive skewed targets

```python
from sklearn.linear_model import TweedieRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

glm = make_pipeline(
    StandardScaler(),
    TweedieRegressor(power=2, link="log", alpha=1e-4, max_iter=1000),   # gamma distribution
)
glm.fit(data_train, target_train)
report_errors(target_test, glm.predict(data_test))
```

A generalized linear model with a log link fits the skewed target directly. The penalized solver needs scaled features and a small `alpha`.
