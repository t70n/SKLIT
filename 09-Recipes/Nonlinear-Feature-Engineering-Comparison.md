# Nonlinear Feature Engineering Comparison

A linear Ridge pipeline against a pipeline that adds splines and Nystroem kernel features before Ridge, on the same cross-validation folds.

Dataset: `ames_housing_no_missing.csv`, target `SalePrice` in thousands of dollars.

```python
import numpy as np
import pandas as pd

ames_housing = pd.read_csv("../datasets/ames_housing_no_missing.csv", na_filter=False)
target = ames_housing["SalePrice"] / 1000
data = ames_housing.drop(columns="SalePrice")
numerical_columns = data.select_dtypes(include="number").columns
categorical_columns = data.select_dtypes(exclude="number").columns
```

## Pipelines

```python
from sklearn.compose import ColumnTransformer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

alphas = np.logspace(-3, 3, num=101)
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

linear_pipeline = Pipeline([
    ("preprocessor", ColumnTransformer([
        ("num", StandardScaler(), numerical_columns),
        ("cat", encoder, categorical_columns),
    ])),
    ("ridge", RidgeCV(alphas=alphas)),
])

nonlinear_pipeline = Pipeline([
    ("preprocessor", ColumnTransformer([
        ("num", SplineTransformer(n_knots=5, degree=3), numerical_columns),
        ("cat", encoder, categorical_columns),
    ])),
    ("nystroem", Nystroem(kernel="poly", degree=2, n_components=300, random_state=0)),
    ("ridge", RidgeCV(alphas=alphas)),
])
```

The splines bend each numerical feature separately; the polynomial kernel of Nystroem then adds interactions between all the features.

## Compare on the same folds

```python
from sklearn.model_selection import KFold, cross_validate

cv = KFold(n_splits=10, shuffle=True, random_state=42)
scores = {}
for name, pipeline in [("linear", linear_pipeline), ("nonlinear", nonlinear_pipeline)]:
    results = cross_validate(
        pipeline, data, target, cv=cv, scoring="neg_mean_absolute_error", return_train_score=True, n_jobs=2
    )
    scores[name] = -results["test_score"]
    print(f"{name}: train MAE {-results['train_score'].mean():.1f} k$, test MAE {scores[name].mean():.1f} k$")

print("Nonlinear better on", (scores["nonlinear"] < scores["linear"]).sum(), "of 10 folds")
```

## Results

| Pipeline | Train MAE | Test MAE |
| --- | ---: | ---: |
| Linear | 15.2 k$ | 17.5 k$ |
| Splines and Nystroem | 14.1 k$ | 16.5 k$ |

Both errors drop and the nonlinear pipeline is better on 9 of 10 folds: the new features capture real structure.

## Interpretation

- Train error down and test error up: the nonlinear pipeline overfits.
- Both down: the new representation captures real structure.
- Neither: the extra flexibility is useless or badly tuned. Tune `n_knots`, `degree`, `n_components` and the kernel parameters with the same folds.
- A small mean difference with a large spread over the folds is weak evidence: read the fold-by-fold count.
