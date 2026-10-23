# Nested Cross-Validation with SVC

Tune `C` and `gamma` of an RBF support vector classifier, then compare two estimates of its performance over 20 repetitions: the `best_score_` of the search (not nested) and the nested cross-validation score.

Dataset: `load_breast_cancer`, shipped with scikit-learn: 569 tumors, 30 numerical features, binary target (63% in the majority class).

```python
from sklearn.datasets import load_breast_cancer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

data, target = load_breast_cancer(return_X_y=True)
model = make_pipeline(StandardScaler(), SVC())
param_grid = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1, 1]}
```

The scaler matters: without it, a grid with `gamma` in `[0.01, 0.1]` only reaches 0.63, the score of a dummy classifier. The unscaled distances are so large that the RBF kernel is almost 0 between any two samples.

## Twenty repetitions

```python
import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score

not_nested, nested = [], []
for trial in range(20):
    inner_cv = KFold(n_splits=5, shuffle=True, random_state=trial)
    outer_cv = KFold(n_splits=3, shuffle=True, random_state=trial)

    search = GridSearchCV(model, param_grid=param_grid, cv=inner_cv, n_jobs=2)
    search.fit(data, target)
    not_nested.append(search.best_score_)
    nested.append(cross_val_score(search, data, target, cv=outer_cv, n_jobs=2).mean())

scores = pd.DataFrame({"Not nested": not_nested, "Nested": nested})
print(scores.describe().round(4))
print("Not nested higher in", (scores["Not nested"] > scores["Nested"]).sum(), "of 20 trials")
```

```python
import matplotlib.pyplot as plt

scores.plot.box(color={"whiskers": "black", "medians": "black", "caps": "black"})
plt.ylabel("Accuracy")
plt.title("Accuracy with and without nested cross-validation")
plt.show()
```

Each trial runs 16 candidates × 5 inner folds, 3 times for the outer folds, plus the non-nested search.

## Results

| Estimate | Mean accuracy over 20 trials | Standard deviation |
| --- | ---: | ---: |
| Not nested (`best_score_`) | 0.978 | 0.004 |
| Nested | 0.971 | 0.005 |

The non-nested estimate is higher in 17 of the 20 trials. The gap is small because the grid is small and the problem easy, but it is systematic: `best_score_` includes the optimism of the selection, and the gap grows with the size of the search space.

Report the nested score. For the model to deploy, fit the search once on all the data and use `best_estimator_`.
