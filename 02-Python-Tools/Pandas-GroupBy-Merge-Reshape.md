# Pandas GroupBy, Merge and Reshape

## GroupBy

`groupby` splits the rows into groups, computes a result per group and combines the results.

```python
df.groupby("country")["income"].mean()
df.groupby("country").size()                        # rows per group
df.groupby(["country", "sex"])["income"].median()
df.groupby("class")["income"].agg(["count", "mean", "median", "std"])
```

`size()` counts rows; `count()` counts non-missing values.

### Named aggregation

```python
summary = df.groupby("country", as_index=False).agg(
    rows=("income", "size"),
    mean_income=("income", "mean"),
    median_age=("age", "median"),
)
```

`as_index=False`, or `.reset_index()` after the aggregation, keeps the group keys as columns.

### Transform: one value per row

```python
df["country_mean_income"] = df.groupby("country")["income"].transform("mean")
df["income_vs_country"] = df["income"] - df["country_mean_income"]
df["rank_in_country"] = df.groupby("country")["income"].rank(ascending=False)
```

### Filter groups

```python
df.groupby("customer_id").filter(lambda group: len(group) >= 5)
```

### Cross-tabulation

```python
pd.crosstab(df["education"], df["class"])                      # counts
pd.crosstab(df["education"], df["class"], normalize="index")   # proportions per row
```

## Merge on keys

```python
merged = orders.merge(customers, on="customer_id", how="left", validate="many_to_one")
```

| `how` | Keeps |
| --- | --- |
| `"inner"` | Keys present in both tables |
| `"left"` | Every row of the left table |
| `"right"` | Every row of the right table |
| `"outer"` | Every key of both tables |
| `"cross"` | Every combination of rows |

```python
left.merge(right, left_on="customer_id", right_on="id")    # different key names
left.merge(right, on="id", suffixes=("_left", "_right"))   # same non-key column names
merged = left.merge(right, on="id", how="left", indicator=True)
merged["_merge"].value_counts()                             # left_only, right_only, both
```

`validate` (`"one_to_one"`, `"one_to_many"`, `"many_to_one"`) raises an error when a key is duplicated unexpectedly. Check the number of rows after every merge.

## Concat

```python
pd.concat([jan, feb, mar], ignore_index=True)   # stack rows, aligned on column names
pd.concat([features, labels], axis=1)           # stack columns, aligned on the index
```

Collect the DataFrames in a list inside a loop, then call `pd.concat` once.

## Join on the index

```python
df.join(other, how="left")             # other is indexed by the key
df.join(lookup.set_index("id"), on="id")
```

## Reshape

Wide format: one row per entity and one column per measurement. Long format: one row per measurement.

```python
long = wide.melt(id_vars="person", value_vars=["height", "weight"],
                 var_name="measurement", value_name="value")         # wide to long
long.pivot(index="person", columns="measurement", values="value")    # long to wide
df.pivot_table(index="country", columns="class", values="income", aggfunc="median")
stacked = wide.set_index("person").stack()                           # columns to index level
stacked.unstack()                                                    # index level to columns
```

`pivot` fails when an index/column pair appears twice; `pivot_table` aggregates the duplicates.

## Dates and resampling

```python
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["year"] = df["date"].dt.year
df["weekday"] = df["date"].dt.dayofweek
df["is_weekend"] = df["weekday"] >= 5

daily_total = df.set_index("date").sort_index().resample("D")["amount"].sum()
```

## Shift, rolling and cumulative values

```python
df = df.sort_values(["customer_id", "date"])
amounts = df.groupby("customer_id")["amount"]
df["previous_amount"] = amounts.shift(1)
df["cumulative_amount"] = amounts.cumsum()
df["past_7_mean"] = amounts.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
```

`shift(1)` keeps the current row out of its own feature, so no future information is used.

## Pitfalls

- Duplicated keys multiply the rows during a merge: use `validate=`.
- Keys with different types (`int` and `str`) never match.
- `concat(axis=1)` with different indexes creates missing values.
- A target statistic per group computed before the train/test split is leakage.
