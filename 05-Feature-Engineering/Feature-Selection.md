# Feature Selection

Keeps a subset of the existing columns. Unlike PCA, the selected features keep their meaning. The benefits are faster models, less noise and easier interpretation; the risk is removing a useful feature.

| Family | Principle | Tools |
| --- | --- | --- |
| Filter | Statistic computed before the model | `VarianceThreshold`, `SelectKBest` with `f_classif` or `mutual_info_classif` |
| Wrapper | Fit models on subsets of features | `RFE`, `RFECV`, `SequentialFeatureSelector` |
| Embedded | The model selects while fitting | L1 regularization, tree importances, with `SelectFromModel` |

## Filter

```python
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif

constant_filter = VarianceThreshold(threshold=0.0)     # remove constant features
best_20 = SelectKBest(f_classif, k=20)                 # 20 best univariate scores
```

Fast, but blind to interactions.

## Wrapper

```python
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

selector = RFE(LogisticRegression(max_iter=1000), n_features_to_select=10)
selector.fit(StandardScaler().fit_transform(X_train), y_train)
selector.support_              # True for the selected features
selector.ranking_              # 1 for the selected features
```

`RFECV` chooses the number of features by cross-validation. Expensive.

## Embedded

```python
from sklearn.feature_selection import SelectFromModel

model = make_pipeline(
    StandardScaler(),
    SelectFromModel(LogisticRegression(l1_ratio=1.0, solver="saga", C=0.1, max_iter=5000)),
    LogisticRegression(max_iter=1000),
)
```

The L1 penalty sets coefficients to zero; a smaller `C` keeps fewer features. Since scikit-learn 1.8, L1 is chosen with `l1_ratio=1.0`; the `penalty` argument is deprecated.

## Permutation importance

Drop of the score when one feature is shuffled, measured on validation data:

```python
from sklearn.inspection import permutation_importance

model.fit(X_train, y_train)
result = permutation_importance(model, X_valid, y_valid, n_repeats=10, random_state=42)
result.importances_mean
```

Correlated features share their importance: shuffling one leaves the other, so both can look unimportant.

## Leakage

A selection that uses `y` is fitted inside the cross-validation, as a pipeline step:

```python
model = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
```

Selecting on the full dataset before cross-validating gives an optimistic score, even on pure noise.
