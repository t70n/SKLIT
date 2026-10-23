# EDA Workflow

Exploratory data analysis: understand the dataset before modeling and find what must be cleaned.

## Steps

1. Define what one row represents and what the target is.
2. Keep the raw data unchanged and work on a copy.
3. Check the shape, dtypes, missing values and duplicates.
4. Identify the numerical, categorical, ordinal, datetime and identifier columns.
5. Look at each variable: distribution, rare categories, impossible values.
6. Look at the relations: features against the target, correlations between features.
7. Check the target: class balance for classification, range and skew for regression.
8. Choose the split: random, stratified, grouped or chronological.
9. Write down every cleaning decision: what, why, and how many rows.

Descriptive statistics can use the full dataset. Everything the model learns from the data (imputation, scaling, encoding, selection) is fitted on the training set only, inside a pipeline.

## First audit

```python
import pandas as pd

raw = pd.read_csv("data.csv")
df = raw.copy()

print(df.shape)
print(df.dtypes)
print(df.isna().sum().sort_values(ascending=False))
print("duplicated rows:", df.duplicated().sum())
df.describe(include="all").T
```

## Summary per column

```python
summary = pd.DataFrame({
    "dtype": df.dtypes,
    "missing": df.isna().mean(),
    "unique": df.nunique(dropna=False),
}).sort_values("missing", ascending=False)
```

One unique value: constant column. Almost one unique value per row: probably an identifier.

## Questions per variable

| Variable | Questions |
| --- | --- |
| Numerical | Continuous or discrete? A category stored as a number? Skewed? Impossible values? |
| Categorical | How many levels? Rare levels? A natural order? An identifier in disguise? |
| Target | Classification or regression? Imbalanced or heavy-tailed? Groups or a time order? |

## Visual checks

```python
import matplotlib.pyplot as plt
import seaborn as sns

for column in df.select_dtypes(include="number"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    sns.histplot(df[column], kde=True, ax=axes[0])
    sns.boxplot(x=df[column], ax=axes[1])
    fig.suptitle(column)
    plt.show()

for column in df.select_dtypes(exclude="number"):
    df[column].value_counts(dropna=False).head(20).plot.barh(title=column)
    plt.show()
```

Histograms show the shape, box plots the extreme values, bar charts the rare categories. `ydata-profiling` generates an automatic first report.

## Before modeling

- `X` and `y` separated, identifiers out of `X`.
- Duplicates and impossible values handled.
- Class balance known.
- No feature computed from the target or from the future.
- Split strategy chosen.
- Imputation, encoding and scaling inside a pipeline.
