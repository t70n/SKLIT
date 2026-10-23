# Metrics and Scoring

How scikit-learn computes a score, and how to choose and pass a metric.

## Three ways to score

Default metric of the estimator: accuracy for a classifier, $R^2$ for a regressor.

```python
model.score(X_test, y_test)
```

Metric functions, called as `metric(y_true, y_pred)`:

```python
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

y_pred = model.predict(X_test)
balanced_accuracy_score(y_test, y_pred)
roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])   # needs scores, not labels
```

The `scoring` parameter of the model-selection tools (`cross_validate`, `GridSearchCV`, `RandomizedSearchCV`, `learning_curve`, `validation_curve`):

```python
from sklearn.model_selection import cross_val_score

cross_val_score(model, X, y, cv=5, scoring="balanced_accuracy")
```

`sklearn.metrics.get_scorer_names()` lists every scorer name.

## Higher is better

Model selection always maximizes the score, so errors are negated and get a `neg_` prefix:

| Scorer | Returns |
| --- | --- |
| `"neg_mean_absolute_error"` | $-\text{MAE}$ |
| `"neg_mean_squared_error"` | $-\text{MSE}$ |
| `"neg_root_mean_squared_error"` | $-\text{RMSE}$ |
| `"neg_log_loss"` | $-\text{log loss}$ |

```python
from sklearn.model_selection import cross_validate

mae = -cross_validate(model, X, y, cv=5, scoring="neg_mean_absolute_error")["test_score"]
print(f"MAE: {mae.mean():.2f} +/- {mae.std():.2f}")
```

If every `neg_mean_squared_error` score of model A is lower than those of model B, then B is better: A has larger errors.

## Several metrics

```python
results = cross_validate(model, X, y, cv=5, scoring=["accuracy", "balanced_accuracy", "roc_auc"])
results["test_accuracy"], results["test_balanced_accuracy"], results["test_roc_auc"]
```

With several metrics, `GridSearchCV` needs `refit="<metric>"` to know which one selects the best model.

## Custom scorer

```python
from sklearn.metrics import fbeta_score, make_scorer, mean_absolute_error, precision_score

precision_donated = make_scorer(precision_score, pos_label="donated")   # string positive label
f2 = make_scorer(fbeta_score, beta=2)                                   # extra argument
mae_scorer = make_scorer(mean_absolute_error, greater_is_better=False)  # error, negated
```

Add `response_method="predict_proba"` or `"decision_function"` for metrics that need scores.

The scorers `"precision"`, `"recall"` and `"f1"` take `1` as the positive label. With string labels, they fail with `pos_label=1 is not a valid label`: build the scorer with `make_scorer` and `pos_label`.

## Good practice

- Choose the metric from the cost of the errors, before comparing models.
- Compare with a dummy baseline on the same splits, with the same metric.
- Report the mean and the standard deviation over the folds.
- Never choose a model or a threshold on the test set.
