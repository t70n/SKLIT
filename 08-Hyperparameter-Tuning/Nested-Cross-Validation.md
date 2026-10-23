# Nested Cross-Validation

Two levels of cross-validation: the inner loop chooses the hyperparameters, the outer loop estimates the performance of the whole tuning procedure on data it never used.

## Why

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
model = make_pipeline(StandardScaler(), SVC())
param_grid = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1, 1]}

search = GridSearchCV(model, param_grid=param_grid, cv=5).fit(X, y)
search.best_score_
```

`best_score_` is the best of 16 mean scores, computed on the same folds that selected it. It is optimistic, and more so with large grids.

## Nested procedure

```python
from sklearn.model_selection import KFold, cross_val_score

inner_cv = KFold(n_splits=5, shuffle=True, random_state=0)
outer_cv = KFold(n_splits=3, shuffle=True, random_state=0)

search = GridSearchCV(model, param_grid=param_grid, cv=inner_cv)
scores = cross_val_score(search, X, y, cv=outer_cv)
print(f"{scores.mean():.3f} +/- {scores.std():.3f}")
```

For each outer fold, the search runs on the outer training part only, refits the best model on it, and that model is scored on the outer test part.

Over 20 repetitions on this dataset, the non-nested `best_score_` is higher than the nested score in most trials, by about 0.007 on average. The gap grows with the size of the search space.

## Inspect the selected parameters

```python
from sklearn.model_selection import cross_validate

results = cross_validate(search, X, y, cv=outer_cv, return_estimator=True)
for fold, fitted_search in enumerate(results["estimator"], start=1):
    print(fold, fitted_search.best_params_)
```

Parameters that change a lot from one outer fold to another mean an unstable selection.

## Tune the preprocessing too

A pipeline step can be one of the searched parameters:

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, QuantileTransformer

pipeline = Pipeline([("preprocessor", StandardScaler()), ("classifier", KNeighborsClassifier())])
param_grid = {
    "preprocessor": [None, StandardScaler(), MinMaxScaler(), QuantileTransformer(n_quantiles=100), PowerTransformer()],
    "classifier__n_neighbors": [5, 51, 101],
}
search = GridSearchCV(pipeline, param_grid=param_grid, cv=inner_cv, scoring="balanced_accuracy")
scores = cross_val_score(search, X, y, cv=outer_cv, scoring="balanced_accuracy")
```

`None` or `"passthrough"` skips the step. `PowerTransformer(method="box-cox")` needs strictly positive features; the default `"yeo-johnson"` accepts any value.

## What it estimates

Nested cross-validation scores the procedure "search, then refit the best model", not one fixed model: each outer fold can choose different parameters. To get the final model, run the search once on all the training data and use `best_estimator_`; the nested score is the estimate of its performance.

## Cost

Candidates × inner folds × outer folds fits: 16 × 5 × 3 = 240 in the first example. Use `n_jobs` and small grids. With grouped or time-ordered data, both loops need the matching splitter.
