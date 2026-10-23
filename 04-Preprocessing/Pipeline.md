# Pipeline

A `Pipeline` chains transformers and a final estimator into one object. `fit` fits each step on the output of the previous one; `predict` and `score` apply the same transformations before the model.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), LogisticRegression())

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression()),
])
```

Every step except the last needs `fit` and `transform`. The pipeline behaves like its last step: it has `predict`, `predict_proba` or `score` when that step has them.

## Why use it

- Preprocessing is fitted on the training data only, so cross-validation has no leakage.
- The same transformations are applied in `fit` and in `predict`.
- Preprocessing and model are tuned together with `GridSearchCV`.
- One object to save and reuse.

## `Pipeline` or `make_pipeline`

| | `Pipeline` | `make_pipeline` |
| --- | --- | --- |
| Step names | Chosen: `"classifier"` | Class name in lowercase: `"logisticregression"` |
| Nested parameter | `classifier__C` | `logisticregression__C` |
| Use | Reused workflows, tuning | Quick prototypes |

```python
model.set_params(classifier__C=0.1)
model.get_params()                  # every parameter, named <step>__<parameter>
```

## Access the steps

```python
model.fit(X_train, y_train)
model.named_steps["classifier"]     # step by name
model[-1].coef_                     # fitted attributes of the last step
model[:-1].transform(X_test)        # data received by the last step
model[:-1].get_feature_names_out()
```

## With feature engineering

```python
from sklearn.preprocessing import PolynomialFeatures

model = Pipeline([
    ("scaler", StandardScaler()),
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("classifier", LogisticRegression(C=0.1, max_iter=1000)),
])
```

With mixed column types, the first step is a `ColumnTransformer`.

## Cross-validation and tuning

Pass the whole pipeline, never only the final model:

```python
from sklearn.model_selection import GridSearchCV, cross_validate

cv_results = cross_validate(model, X, y, cv=5)

param_grid = {
    "poly": [PolynomialFeatures(degree=2, include_bias=False), "passthrough"],  # "passthrough" skips the step
    "classifier__C": [0.01, 0.1, 1.0],
}
search = GridSearchCV(model, param_grid=param_grid, cv=5)
search.fit(X, y)
```

## Cache expensive steps

```python
from tempfile import mkdtemp

model = make_pipeline(StandardScaler(), LogisticRegression(), memory=mkdtemp())
```

Fitted transformers are cached and reused when only later steps change during a search.
