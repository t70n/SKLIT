# Pandas Basics

pandas handles tabular data. A `DataFrame` is a table; each column is a `Series` with a single dtype.

```python
import numpy as np
import pandas as pd
```

## Create, load and save

```python
df = pd.DataFrame({"age": [25, 32], "city": ["Oslo", "Paris"]})
s = pd.Series([1, 2, 3], name="x")

df = pd.read_csv("data.csv")
df = pd.read_csv("data.csv", sep=";", na_values=["?", "NA"], parse_dates=["date"])
df = pd.read_excel("data.xlsx", sheet_name="Sheet1")
df = pd.read_parquet("data.parquet")

df.to_csv("clean.csv", index=False)
```

Keep the raw data unchanged and work on a copy: `df = raw.copy()`.

## Inspect

```python
df.head(), df.tail(), df.sample(5, random_state=0)
df.shape                                  # (rows, columns)
df.columns, df.dtypes
df.info()                                 # dtypes, non-missing counts, memory
df.describe()                             # count, mean, std, min, quartiles, max
df.describe(include="all").T              # also the categorical columns
df["sex"].value_counts()                  # count per category
df["class"].value_counts(normalize=True)  # proportions
df["city"].unique(), df["city"].nunique()
df.isna().sum()                           # missing values per column
df.duplicated().sum()                     # duplicated rows
```

## Select columns

```python
df["age"]                                 # Series
df[["age"]]                               # DataFrame with one column
df[["age", "hours-per-week"]]
df.select_dtypes(include="number")
df.select_dtypes(exclude="number")
df.filter(like="capital")                 # names containing "capital"
df.filter(regex="^hours")                 # names matching a regular expression
```

Text columns have the `str` dtype in pandas 3 and `object` in pandas 1 and 2: `exclude="number"` works with both.

## Select rows

```python
df.iloc[0], df.iloc[:10], df.iloc[:, :3]       # by position, end excluded
df.loc[5], df.loc[:, ["age", "sex"]]           # by label, end included
df[df["age"] > 40]
df[(df["age"] > 40) & (df["sex"] == "Male")]   # & | ~ with parentheses
df[df["country"].isin(["France", "Norway"])]
df[df["age"].between(18, 67)]
df.query("age > 40 and `hours-per-week` >= 50")  # backticks around special names
df.loc[df["age"] > 40, ["age", "sex"]]         # rows and columns together
```

Combine conditions with `&`, `|` and `~`, never with `and`, `or` and `not`.

## Modify values

```python
df.loc[df["age"] < 0, "age"] = np.nan                       # conditional assignment
df["sex"] = df["sex"].replace({"M": "Male", "F": "Female"})
df["level"] = df["priority"].map({"low": 0, "medium": 1, "high": 2})  # unmapped values become NaN
```

Assign with `.loc`. Chained assignment such as `df[df["age"] < 0]["age"] = 0` changes nothing in pandas 3.

## Add, drop and rename columns

```python
df["bmi"] = df["weight"] / df["height"] ** 2
df = df.assign(log_income=np.log1p(df["income"]))
df = df.drop(columns=["id", "education-num"])
df = df.rename(columns={"hours-per-week": "hours_per_week"})
df.columns = df.columns.str.strip().str.lower()
df = df[["class"] + [c for c in df.columns if c != "class"]]   # move a column first
```

Most methods return a new object: assign the result.

## Add and drop rows

```python
df = pd.concat([df, new_rows], ignore_index=True)   # DataFrame.append no longer exists
df = df.drop(index=[2, 5])
df = df.reset_index(drop=True)                      # renumber after filtering
```

To add many rows, collect them in a list and call `pd.concat` once.

## Sort

```python
df.sort_values("age", ascending=False)
df.sort_values(["country", "income"], ascending=[True, False])
df.sort_index()
df["country"].value_counts().sort_index()   # categories in alphabetical order
```

## Missing values

```python
df.isna().sum(), df.isna().mean()           # count and fraction per column
df.dropna()                                 # rows with any missing value
df.dropna(subset=["age"])
df.dropna(axis="columns", how="all")
df["age"].fillna(df["age"].median())
df.fillna({"age": 0, "city": "Unknown"})
df["sensor"].ffill()                        # ordered data only
```

For a model, impute inside a pipeline (`SimpleImputer`), not on the full dataset.

## Types, strings and dates

```python
df["age"] = pd.to_numeric(df["age"], errors="coerce")       # invalid values become NaN
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["city"] = df["city"].astype("category")
df["city"].str.strip().str.lower()
df["name"].str.contains("ann", case=False, na=False)
df["email"].str.extract(r"@(.+)$")
df["date"].dt.year, df["date"].dt.dayofweek
```

## Apply a function

```python
df["log_income"] = np.log1p(df["income"])     # vectorized: fastest
df["age_group"] = pd.cut(df["age"], bins=[0, 30, 50, np.inf], labels=["young", "adult", "senior"])
df["income"].apply(lambda x: x * 2)          # element by element
df[["a", "b"]].sum(axis=1)                   # row by row, vectorized
```

`apply(axis=1)` runs a Python loop over the rows: use it only when no vectorized method exists.

## Prepare X and y

```python
target = df["class"]
data = df.drop(columns="class")
numerical_columns = data.select_dtypes(include="number").columns
categorical_columns = data.select_dtypes(exclude="number").columns
```

A numerical column can still be a category (codes, postal codes): check what the values mean.
