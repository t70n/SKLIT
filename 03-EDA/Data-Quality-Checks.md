# Data Quality Checks

Checks to run before modeling: types, names, categories, duplicates, constant or redundant columns, invalid values and identifiers.

## Data types

```python
df.dtypes
df.dtypes.value_counts()
```

| dtype | Meaning |
| --- | --- |
| `int64`, `float64` | Numbers; integer codes can still be categories |
| `str` (pandas 3), `object` (pandas 1 and 2) | Text, usually categorical |
| `category` | Categorical with a fixed set of levels |
| `bool` | Binary indicator |
| `datetime64[ns]` | Dates and times |

```python
df["age"] = pd.to_numeric(df["age"], errors="coerce")      # invalid values become NaN
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["zip_code"] = df["zip_code"].astype("category")         # a code, not a quantity
```

After `errors="coerce"`, count the new missing values. A number that encodes a category (postal code, product code, `0 = low, 1 = medium, 2 = high`) must not be used as a quantity: a linear model would see a distance between the codes.

## Column names

```python
df.columns = (
    df.columns.str.strip().str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
)
assert not df.columns.duplicated().any()
```

## Categories

```python
for column in df.select_dtypes(exclude="number"):
    print(df[column].value_counts(dropna=False).head(20))

df["city"] = df["city"].str.strip().str.lower()            # " Oslo" and "oslo" become one level
df["sex"] = df["sex"].replace({"M": "Male", "F": "Female"})
```

- **Nominal** categories (country, occupation) have no order: one-hot encode them.
- **Ordinal** categories (low, medium, high) have an order: encode them with that order stated explicitly.

## Duplicates

```python
df.duplicated().sum()                                    # exact duplicated rows
df[df.duplicated(keep=False)]                            # every copy, to inspect them
df = df.drop_duplicates()
df[df.duplicated(subset=["customer_id"], keep=False)]    # duplicated key
df = df.sort_values("updated_at").drop_duplicates(subset=["customer_id"], keep="last")
df["customer_id"].is_unique
```

Repeated rows are not always errors (two identical purchases): define what one row is before deleting. A row present in both the training and the test set inflates the score.

## Constant and near-constant columns

```python
constant = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
top_share = {c: df[c].value_counts(normalize=True, dropna=False).iloc[0] for c in df.columns}
near_constant = [c for c, share in top_share.items() if share >= 0.99]
```

A constant column carries no information. A rare indicator can still matter (fraud, failures): check before dropping. In a pipeline, `VarianceThreshold(threshold=0.0)` removes constant numerical features.

## Duplicated and highly correlated columns

```python
duplicated_columns = df.columns[df.T.duplicated()].tolist()

corr = df.select_dtypes(include="number").corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
highly_correlated = [c for c in upper.columns if (upper[c] > 0.95).any()]
```

Redundant columns make linear coefficients unstable and the model harder to read; trees handle them better. Remove a column only with a reason, and compare the cross-validation score before and after.

## Invalid values

```python
(~df["age"].between(0, 120)).sum()            # range check
(df["start_date"] > df["end_date"]).sum()     # rule between columns
(df["total"] < df["subtotal"]).sum()

assert df["customer_id"].notna().all()
assert df["age"].dropna().between(0, 120).all()
```

Use domain limits, not only statistics. For an invalid value:

| Action | When |
| --- | --- |
| Correct | A trusted source or a deterministic rule gives the right value |
| Set to missing | The value is wrong but the row is useful; impute later in the pipeline |
| Remove the row | The row is invalid or outside the studied population |
| Keep | The value is extreme but valid |

```python
df.loc[~df["age"].between(0, 120), "age"] = np.nan
```

## Identifier-like columns

```python
id_like = [c for c in df.columns if df[c].nunique() / len(df) > 0.95]
```

IDs and row numbers are not features and can leak the order of the file. Keep them for joins, deduplication and grouped splits.

## After every change

Compare the number of rows, the target distribution and the missing values before and after.
