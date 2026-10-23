# Pipeline Templates

Starting points for a table with numerical and categorical columns, evaluated against a dummy baseline.

## Classification

```python
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numerical_columns = [...]
categorical_columns = [...]

preprocessor = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numerical_columns),
    (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), categorical_columns),
)
model = make_pipeline(preprocessor, LogisticRegression(max_iter=1000))

scoring = ["accuracy", "balanced_accuracy"]
model_scores = cross_validate(model, X, y, cv=5, scoring=scoring)
dummy_scores = cross_validate(DummyClassifier(strategy="most_frequent"), X, y, cv=5, scoring=scoring)
for name in scoring:
    print(f"{name}: model {model_scores[f'test_{name}'].mean():.3f} | dummy {dummy_scores[f'test_{name}'].mean():.3f}")
```

With imbalanced classes, read the balanced accuracy, or the precision and recall of the class of interest.

## Regression

```python
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV

model = make_pipeline(preprocessor, RidgeCV())

scoring = "neg_mean_absolute_error"
model_mae = -cross_validate(model, X, y, cv=5, scoring=scoring)["test_score"]
dummy_mae = -cross_validate(DummyRegressor(strategy="median"), X, y, cv=5, scoring=scoring)["test_score"]
print(f"MAE: model {model_mae.mean():.2f} +/- {model_mae.std():.2f} | dummy {dummy_mae.mean():.2f}")
```

`RidgeCV` chooses its regularization by internal cross-validation; a plain `LinearRegression` is unstable with many one-hot columns. The median is the best constant prediction for the MAE, hence the dummy strategy.

## Stronger nonlinear model

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder

tree_preprocessor = make_column_transformer(
    (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical_columns),
    remainder="passthrough",
)
model = make_pipeline(tree_preprocessor, HistGradientBoostingClassifier(random_state=0))
```

No scaling and no imputation: the trees ignore the scale and handle missing values. Use `HistGradientBoostingRegressor` for regression.
