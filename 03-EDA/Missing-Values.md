# Missing Values

## Find them

```python
df.isna().sum().sort_values(ascending=False)    # count per column
df.isna().mean()                                # fraction per column
df[df.isna().any(axis=1)]                       # rows with at least one missing value
```

Missing values can hide behind codes: `"?"`, `"NA"`, `""`, `-999`, `"Unknown"`. Convert them only when the data documentation says they mean missing:

```python
df = pd.read_csv("data.csv", na_values=["?"])
df["income"] = df["income"].replace(-999, np.nan)
```

## Types of missingness

| Type | Meaning | Consequence |
| --- | --- | --- |
| MCAR, missing completely at random | Unrelated to any value | Dropping rows loses data but adds no bias |
| MAR, missing at random | Explained by observed columns | Imputation from the other columns works |
| MNAR, missing not at random | Depends on the missing value itself (high incomes not declared) | The data alone cannot fix it; a missingness indicator helps |

## Drop

```python
df.dropna()                                              # rows with any missing value
df.dropna(subset=["age", "class"])
df.dropna(axis="columns", thresh=int(0.5 * len(df)))     # keep columns at least half filled
```

Dropping rows changes the population: compare the target distribution before and after.

## Fill with pandas

```python
df["age"] = df["age"].fillna(df["age"].median())
df["city"] = df["city"].fillna("Unknown")
df["sensor"] = df["sensor"].ffill()           # ordered measurements only
```

Fine for exploration. For a model, the statistic must come from the training data only: use an imputer in the pipeline.

## Impute in a pipeline

```python
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

numerical_pipeline = make_pipeline(
    SimpleImputer(strategy="median", add_indicator=True),
    StandardScaler(),
)
```

| `strategy` | Fills with | Use |
| --- | --- | --- |
| `"mean"` | Column mean | Symmetric numerical features |
| `"median"` | Column median | Skewed features, outliers |
| `"most_frequent"` | Mode | Categorical or discrete features |
| `"constant"` | `fill_value` | Explicit category such as `"missing"` |

Other imputers:

- `KNNImputer(n_neighbors=5)`: mean of the nearest rows; scale the features first.
- `IterativeImputer`: predicts each column from the others (MICE).

## Missingness indicator

`add_indicator=True` adds one binary column per feature that had missing values during `fit`. The fact that a value is missing can be informative:

```python
df["income_missing"] = df["income"].isna()
```

## Models that accept missing values

`HistGradientBoostingClassifier` and `HistGradientBoostingRegressor` handle missing numerical values natively, as do decision trees (scikit-learn 1.3+) and random forests (1.4+). They need no imputer.
