# Adult Census Classification

Three logistic-regression pipelines on Adult Census, compared fold by fold: numerical features only, all features, then all features with pairwise interactions. The recipe also reads the coefficients.

Dataset: `adult-census.csv`, target `class`. `education-num` is dropped because it duplicates `education`.

```python
import pandas as pd

adult_census = pd.read_csv("../datasets/adult-census.csv")
target = adult_census["class"]
data = adult_census.drop(columns=["class", "education-num"])

numerical_columns = ["age", "capital-gain", "capital-loss", "hours-per-week"]
categorical_columns = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]
```

## 1. Numerical features only

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

numerical_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
numerical_cv = cross_validate(
    numerical_model, data[numerical_columns], target, cv=10, return_estimator=True
)
numerical_scores = numerical_cv["test_score"]
print(f"Accuracy: {numerical_scores.mean():.3f} +/- {numerical_scores.std():.3f}")
```

Coefficients over the 10 folds:

```python
coefficients = pd.DataFrame(
    [fitted[-1].coef_[0] for fitted in numerical_cv["estimator"]],
    columns=numerical_columns,
)
coefficients.abs().boxplot()
```

The features are standardized, so the absolute coefficients are comparable: `capital-gain` dominates. A small spread over the folds means a stable coefficient.

## 2. All features

```python
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder

preprocessor = make_column_transformer(
    (StandardScaler(), numerical_columns),
    (OneHotEncoder(handle_unknown="ignore", min_frequency=0.01), categorical_columns),
)
full_model = make_pipeline(preprocessor, LogisticRegression(max_iter=1000))
full_cv = cross_validate(full_model, data, target, cv=10, return_estimator=True)
full_scores = full_cv["test_score"]
print(f"Accuracy: {full_scores.mean():.3f} +/- {full_scores.std():.3f}")
print("Better on", (full_scores > numerical_scores).sum(), "of 10 folds")
```

Both models use the same folds (`cv=10` without shuffling), so the comparison is paired.

Largest coefficients of one fold, with the names produced by the preprocessing:

```python
fitted = full_cv["estimator"][0]
feature_names = fitted[:-1].get_feature_names_out()
pd.Series(fitted[-1].coef_[0], index=feature_names).abs().sort_values(ascending=False).head(10)
```

With one column per category, the coefficients of a categorical feature are only meaningful relative to each other.

## 3. Pairwise interactions

```python
from sklearn.preprocessing import PolynomialFeatures

interaction_model = make_pipeline(
    preprocessor,
    PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
    LogisticRegression(C=0.01, max_iter=1000),
)
interaction_scores = cross_validate(interaction_model, data, target, cv=10)["test_score"]
print(f"Accuracy: {interaction_scores.mean():.3f} +/- {interaction_scores.std():.3f}")
print("Better on", (interaction_scores > full_scores).sum(), "of 10 folds")
```

The products let the effect of one feature depend on another, but the number of columns explodes: the small `C` regularizes strongly.

## Results

| Model | Accuracy |
| --- | ---: |
| Numerical features | 0.80 |
| All features | 0.85 |
| All features and interactions | 0.85 |

- The categorical features bring a clear gain, on every fold.
- The interactions bring little here for a much larger and slower model.
- The same folds were used repeatedly to choose the pipeline: confirm the final choice on a held-out test set.
