# Ames Housing: Linear Model vs Decision Tree

A linear regression against a decision tree on house prices, fold by fold: default tree, tuned tree with nested cross-validation, stability over random seeds, and the gain from the categorical features.

Dataset: `ames_housing_no_missing.csv`, target `SalePrice` in dollars.

```python
import pandas as pd

ames_housing = pd.read_csv("../datasets/ames_housing_no_missing.csv", na_filter=False)
target = ames_housing["SalePrice"]
data = ames_housing.drop(columns="SalePrice")

numerical_features = [
    "LotFrontage", "LotArea", "MasVnrArea", "BsmtFinSF1", "BsmtFinSF2",
    "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "LowQualFinSF",
    "GrLivArea", "BedroomAbvGr", "KitchenAbvGr", "TotRmsAbvGrd", "Fireplaces",
    "GarageCars", "GarageArea", "WoodDeckSF", "OpenPorchSF", "EnclosedPorch",
    "3SsnPorch", "ScreenPorch", "PoolArea", "MiscVal",
]
data_numerical = data[numerical_features]
```

`na_filter=False` keeps category names such as `"None"` (no masonry veneer) and `"NA"` (no alley access) as categories: since pandas 2.0, `read_csv` reads `"None"` as missing by default.

## 1. Linear model against a default tree

```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

linear_model = make_pipeline(StandardScaler(), LinearRegression())
tree = DecisionTreeRegressor(random_state=0)

scores_linear = cross_validate(linear_model, data_numerical, target, cv=10)["test_score"]
scores_tree = cross_validate(tree, data_numerical, target, cv=10)["test_score"]
print(f"R2 linear: {scores_linear.mean():.3f}, R2 tree: {scores_tree.mean():.3f}")
print("Tree better on", (scores_tree > scores_linear).sum(), "of 10 folds")
```

`cv=10` gives both models the same `KFold(10)` splits, so the comparison is paired. Counting with `(a > b).sum()` also avoids a classic loop mistake: `nb =+ 1` assigns `+1`, the increment is `nb += 1`.

## 2. Tuned tree with nested cross-validation

```python
from sklearn.model_selection import GridSearchCV

tree_search = GridSearchCV(tree, param_grid={"max_depth": range(1, 16)}, cv=10)
scores_tuned = cross_validate(tree_search, data_numerical, target, cv=10)["test_score"]
print(f"R2 tuned tree: {scores_tuned.mean():.3f}")
print("Tuned tree better on", (scores_tuned > scores_linear).sum(), "of 10 folds")
```

The outer `cross_validate` reruns the search in each outer training fold: the outer test folds never choose `max_depth`.

## 3. Stability over random seeds

```python
for seed in range(3):
    search = GridSearchCV(DecisionTreeRegressor(random_state=seed), param_grid={"max_depth": range(1, 16)}, cv=10)
    scores = cross_validate(search, data_numerical, target, cv=10)["test_score"]
    print(f"random_state={seed}: tuned tree better on {(scores > scores_linear).sum()} of 10 folds")
```

The tree breaks ties between equally good splits at random: a conclusion should hold for several seeds.

## 4. Add the categorical features

```python
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OrdinalEncoder

categorical_features = data.select_dtypes(exclude="number").columns
preprocessor = make_column_transformer(
    (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical_features),
    remainder="passthrough",
)
tree_all = make_pipeline(preprocessor, DecisionTreeRegressor(max_depth=7, random_state=0))
tree_numerical = DecisionTreeRegressor(max_depth=7, random_state=0)

scores_all = cross_validate(tree_all, data, target, cv=10)["test_score"]
scores_numerical = cross_validate(tree_numerical, data_numerical, target, cv=10)["test_score"]
print(f"R2 numerical features: {scores_numerical.mean():.3f}, all features: {scores_all.mean():.3f}")
print("All features better on", (scores_all > scores_numerical).sum(), "of 10 folds")
```

Ordinal encoding suits a tree; the linear model would need one-hot encoding. `unknown_value=-1` handles a rare category that only appears in a test fold, and `remainder="passthrough"` keeps every numerical column.

## Results

| Model | Mean R² | Better than the linear model |
| --- | ---: | --- |
| Linear regression | 0.72 | - |
| Default tree | 0.62 | 1 of 10 folds |
| Tuned tree (nested) | 0.70 | 2 of 10 folds, for every seed |
| Tree with depth 7, numerical features | 0.70 | - |
| Tree with depth 7, all features | 0.77 | - |

- The fully grown tree overfits; tuning `max_depth` closes most of the gap, but the linear model still wins on 8 of 10 folds.
- The conclusion holds for three seeds.
- The categorical features improve the tree on 9 of 10 folds, even with a simple ordinal encoding.
