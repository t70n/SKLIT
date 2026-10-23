# Data Leakage

Leakage happens when the model is trained with information that will not be available at prediction time. The validation score looks good, then the model fails on new data.

## Common sources

| Source | Example |
| --- | --- |
| Preprocessing fitted on all the data | Scaler, imputer or feature selection fitted before the split |
| Feature computed from the target | Mean target per group computed on the full dataset |
| Feature recorded after the event | "Account closed" used to predict churn |
| Future information | Rolling mean that includes later rows, random split of a time series |
| Same entity in training and test | Several rows of one patient on both sides of the split |
| Duplicates | The same row in the training set and in the test set |
| Meaningful identifier | Row ID sorted by date or by class |

## Avoid it

- Split first, then learn anything from the data.
- Put every learned step (imputation, scaling, encoding, feature selection) in a `Pipeline` and pass the whole pipeline to cross-validation: each fold refits it on its own training part.
- For each feature, check that its value is known at prediction time.
- Use `GroupKFold` when entities repeat and `TimeSeriesSplit` for time series.
- Tune with cross-validation on the training set; use the test set once.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Wrong: the scaler is fitted on every row, test folds included
X_scaled = StandardScaler().fit_transform(X)
cross_val_score(LogisticRegression(), X_scaled, y)

# Right: the scaler is refitted on the training part of each fold
model = make_pipeline(StandardScaler(), LogisticRegression())
cross_val_score(model, X, y)
```

## Warning signs

- A score that is too good for the problem.
- One feature far more important than all the others.
- A large drop between the validation score and the score on new data.
