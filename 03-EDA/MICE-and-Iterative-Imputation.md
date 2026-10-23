# MICE and Iterative Imputation

MICE (Multiple Imputation by Chained Equations) fills each incomplete column with a model that predicts it from the other columns. It keeps the relations between variables, which a mean or a median destroys.

## Algorithm

1. Fill the missing values with a placeholder: mean, median or mode.
2. For each incomplete column $X_j$:
   - fit a model of $X_j$ on the other columns $X_{-j}$, using the rows where $X_j$ is observed;
   - predict, or draw, the missing values of $X_j$;
   - replace the placeholders with these values.
3. Repeat step 2 for several rounds, until the imputed values stabilize.
4. Multiple imputation: run the whole procedure $m$ times with different random draws, which gives $m$ completed datasets.

A single imputed value is a guess. Several draws represent the uncertainty about the missing value.

## IterativeImputer

scikit-learn implements the chained equations. The estimator is still experimental and must be enabled before the import:

```python
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

X = np.array([
    [1.0, 10.0, np.nan],
    [2.0, 11.0, 20.0],
    [3.0, np.nan, 30.0],
    [4.0, 14.0, 40.0],
])
X_imputed = IterativeImputer(max_iter=10, random_state=42).fit_transform(X)
```

| Parameter | Effect |
| --- | --- |
| `estimator` | Model used for each column; `BayesianRidge` by default, `RandomForestRegressor` for nonlinear relations |
| `max_iter` | Maximum number of rounds; `n_iter_` gives the number used |
| `sample_posterior=True` | Draw the values instead of predicting the mean; needed for multiple imputation, requires an estimator with `return_std` |
| `initial_strategy` | Placeholder of step 1: `"mean"`, `"median"`, `"most_frequent"`, `"constant"` |
| `imputation_order` | Order of the columns: `"ascending"`, `"descending"`, `"roman"`, `"arabic"`, `"random"` |
| `min_value`, `max_value` | Bounds on the imputed values |
| `add_indicator=True` | Add missingness indicator columns |

By default `IterativeImputer` returns one completed dataset: it is MICE without the "multiple".

## In a pipeline

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numerical = make_pipeline(IterativeImputer(max_iter=10, random_state=42), StandardScaler())
categorical = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"),
)
model = make_pipeline(
    ColumnTransformer([
        ("num", numerical, numerical_columns),
        ("cat", categorical, categorical_columns),
    ]),
    Ridge(),
)
```

The imputer is refitted in every cross-validation fold. Iterative imputation suits numerical columns; impute categorical columns with the mode or a constant.

## Multiple imputation

```python
from sklearn.base import clone

imputers = [
    IterativeImputer(sample_posterior=True, max_iter=20, random_state=seed)
    for seed in range(5)
]
models = [clone(base_model).fit(imputer.fit_transform(X_train), y_train) for imputer in imputers]
y_pred = np.mean(
    [model.predict(imputer.transform(X_test)) for imputer, model in zip(imputers, models)],
    axis=0,
)
```

Pooling the results:

- **Predictions**: average the predictions of the $m$ models, as above.
- **Parameters** (Rubin's rules): with an estimate $\hat{\theta}_k$ and its variance $U_k$ on each completed dataset,

$$
\bar{\theta}=\frac{1}{m}\sum_{k=1}^{m}\hat{\theta}_k
\qquad
T=\bar{U}+\left(1+\frac{1}{m}\right)B
\qquad
B=\frac{1}{m-1}\sum_{k=1}^{m}\left(\hat{\theta}_k-\bar{\theta}\right)^2
$$

$\bar{U}$ is the mean variance within the datasets and $B$ the variance between them. A single imputation ignores $B$ and underestimates the uncertainty.

## Check the imputation

- Hide some known values, impute them and measure the error (MAE).
- Compare the distributions of observed and imputed values.
- Compare the cross-validation score with a simple median imputer: more complex is not always better.

## Pitfalls

- Fitting the imputer before the train/test split.
- Using integer category codes as continuous values.
- Calling a single `IterativeImputer` run "multiple imputation".
- Assuming MAR without asking why the values are missing.

The R package `mice` is the reference implementation; it can be called from Python with `rpy2`.
