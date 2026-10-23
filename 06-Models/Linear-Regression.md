# Linear Regression

Predicts a continuous target as a weighted sum of the features. Fast, interpretable, and the first baseline for regression.

$$
\hat{y} = w_0 + w_1x_1 + \cdots + w_px_p
$$

$w_j$ is the change of the prediction when $x_j$ increases by one unit, the other features being fixed.

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression().fit(X_train, y_train)
model.coef_, model.intercept_
model.score(X_test, y_test)          # R²
```

## How it learns

Ordinary least squares minimizes the sum of squared residuals:

$$
\min_{w}\ \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 = \lVert y - Xw \rVert_2^2
\qquad
w = (X^\top X)^{-1}X^\top y
$$

The closed form exists when $X^\top X$ is invertible; scikit-learn solves it with stable linear algebra rather than an explicit inverse. Squaring makes large errors expensive, so outliers have a strong influence.

## Regularized versions

| Model | Penalty added | Effect |
| --- | --- | --- |
| `Ridge` | $\alpha\lVert w\rVert_2^2$ | Shrinks the coefficients, stabilizes correlated features |
| `Lasso` | $\alpha\lVert w\rVert_1$ | Sets some coefficients exactly to zero |
| `ElasticNet` | Both, mixed by `l1_ratio` | Selection with more stability |

`RidgeCV`, `LassoCV` and `ElasticNetCV` choose `alpha` by internal cross-validation. The penalty depends on the size of the coefficients, so scale the features first. The intercept is not penalized.

```python
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
```

## Curved relations

The model is linear in its coefficients, not necessarily in the features: add transformed features.

```python
from sklearn.preprocessing import PolynomialFeatures

model = make_pipeline(PolynomialFeatures(degree=3, include_bias=False), StandardScaler(), RidgeCV())
```

## Preprocessing

- Encode categorical features with one-hot encoding.
- Scaling does not change the OLS predictions, but regularized models and coefficient comparisons need it.
- Put imputation, encoding, scaling and the model in one pipeline.

## Reading the coefficients

- A coefficient depends on the unit of its feature: compare them after standardization.
- Correlated features make individual coefficients unstable.
- A coefficient is an association, not a causal effect.

## Assumptions

Prediction works without them; classical statistical inference does not: linear relation, independent observations, constant error variance, approximately normal errors. Check the residuals: a curve means a missing nonlinearity, a funnel means a non-constant variance.

## Parameters

- `fit_intercept=False`: only when the target is zero for zero features.
- `positive=True`: non-negative coefficients.

## Limits

- Misses nonlinear effects and interactions unless they are added as features.
- Sensitive to outliers.
- Extrapolates the trend outside the training range, which is only credible when the trend itself is.
