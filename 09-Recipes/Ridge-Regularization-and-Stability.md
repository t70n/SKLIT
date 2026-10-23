# Ridge Regularization and Coefficient Stability

Polynomial features on house prices with Ridge: choose `alpha` with `RidgeCV`, then check how stable the coefficients are over the folds.

Dataset: `ames_housing_no_missing.csv`, numerical columns only, target `SalePrice`.

```python
import numpy as np
import pandas as pd

ames_housing = pd.read_csv("../datasets/ames_housing_no_missing.csv")
target = ames_housing["SalePrice"]
data = ames_housing.drop(columns="SalePrice").select_dtypes(include="number")
```

Ridge minimizes $\lVert y-Xw\rVert_2^2+\alpha\lVert w\rVert_2^2$: a larger `alpha` shrinks the coefficients.

## 1. Polynomial features with a fixed alpha

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures

cv = ShuffleSplit(n_splits=50, test_size=0.2, random_state=0)
ridge = make_pipeline(MinMaxScaler(), PolynomialFeatures(degree=2, include_bias=False), Ridge(alpha=1.0))
results = cross_validate(
    ridge, data, target, cv=cv, scoring="neg_mean_squared_error", return_train_score=True, n_jobs=2
)
print(f"Train MSE: {-results['train_score'].mean():.2e}, test MSE: {-results['test_score'].mean():.2e}")
```

## 2. Choose alpha with RidgeCV

```python
from sklearn.linear_model import RidgeCV

tuned_ridge = make_pipeline(
    MinMaxScaler(),
    PolynomialFeatures(degree=2, include_bias=False),
    RidgeCV(alphas=np.logspace(-7, 5, num=100)),
)
tuned_results = cross_validate(
    tuned_ridge, data, target, cv=cv, scoring="neg_mean_squared_error",
    return_train_score=True, return_estimator=True, n_jobs=2,
)
print(f"Train MSE: {-tuned_results['train_score'].mean():.2e}, test MSE: {-tuned_results['test_score'].mean():.2e}")
best_alphas = [fitted[-1].alpha_ for fitted in tuned_results["estimator"]]
print(f"Median alpha: {np.median(best_alphas):.2e}")
```

`RidgeCV` selects `alpha` inside each training fold, so the outer test folds are never used for the choice.

## 3. Coefficient stability

```python
import matplotlib.pyplot as plt

feature_names = tuned_results["estimator"][0][:-1].get_feature_names_out()
coefficients = pd.DataFrame(
    [fitted[-1].coef_ for fitted in tuned_results["estimator"]], columns=feature_names
)
top = coefficients.abs().median().nlargest(15).index

fig, ax = plt.subplots(figsize=(10, 7))
ax.boxplot(coefficients[top].to_numpy(), orientation="horizontal", tick_labels=top)
ax.set_xscale("symlog")
ax.set_xlabel("Coefficient")
ax.set_title("Ridge coefficients over 50 splits")
fig.tight_layout()
plt.show()
```

`symlog` keeps the sign and shows small and large magnitudes on the same axis; it changes the display, not the coefficients.

## Results

| Pipeline | Train MSE | Test MSE |
| --- | ---: | ---: |
| `Ridge(alpha=1)` | 4.7e8 | 1.2e9 |
| `RidgeCV` | 6.4e8 | 1.6e9 |

- The test error is 2.5 times the train error: the degree-2 expansion overfits.
- `RidgeCV` chooses a stronger penalty (median `alpha` about 15), yet its test error is higher here, on 42 of the 50 splits. The squared error is dominated by a few expensive houses, which makes the validation score used for the choice noisy. A tuned hyperparameter must still be checked on outer folds, as done here.
- A coefficient whose box crosses zero is not a stable effect, however large it looks on one split.
- Choose `alpha` by validation, never by the look of the coefficients.
