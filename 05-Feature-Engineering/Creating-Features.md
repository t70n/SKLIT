# Creating Features

New columns built from the existing ones make the problem easier for the model. Two families:

- **Row-wise**: computed from the values of the same row (log, ratio, difference, interaction).
- **Cross-row**: computed from other rows (group statistics, time windows, neighbors). More powerful, and more exposed to leakage.

## Row-wise transformations

```python
df["log_income"] = np.log1p(df["income"])                              # right-skewed, x >= 0
df["income_sqrt"] = np.sqrt(df["income"].clip(lower=0))
df["age_squared"] = df["age"] ** 2                                     # curvature
df["price_per_unit"] = df["price"] / df["units"].replace(0, np.nan)    # ratio without division by 0
df["margin"] = df["income"] - df["cost"]                               # difference
df["exposure"] = df["dose"] * df["duration"]                           # interaction
df["is_weekend"] = df["day_of_week"].isin([5, 6])                      # indicator
df["age_group"] = pd.cut(
    df["age"], bins=[0, 18, 30, 50, np.inf], labels=["child", "young", "adult", "senior"]
)
```

An interaction lets the effect of one feature depend on another. With $\hat{y}=w_0+w_1x_1+w_2x_2+w_3x_1x_2$, the effect of $x_1$ is $w_1+w_3x_2$. Every product of two features at once: `PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)`.

## Group statistics

```python
amounts = df.groupby("user_id")["amount"]
df["user_mean_amount"] = amounts.transform("mean")
df["user_count"] = amounts.transform("size")
df["amount_vs_user_mean"] = df["amount"] - df["user_mean_amount"]
```

Several statistics merged back with a validated key:

```python
stats = df.groupby(["user_id", "page_id"], as_index=False).agg(
    max_price=("ad_price", "max"),
    mean_price=("ad_price", "mean"),
    n_ads=("ad_price", "size"),
)
df = df.merge(stats, on=["user_id", "page_id"], how="left", validate="many_to_one")
```

## Time windows

Sort by time and shift by one row, so that a row never uses its own value or the future:

```python
df = df.sort_values(["user_id", "timestamp"])
amounts = df.groupby("user_id")["amount"]
df["previous_amount"] = amounts.shift(1)
df["past_7_mean"] = amounts.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
```

## Group statistics of the target

A mean target per group computed on all the data is leakage. Use only the previous rows:

```python
df["past_user_target_mean"] = df.groupby("user_id")["target"].transform(
    lambda s: s.shift(1).expanding().mean()
)
```

or a `TargetEncoder` inside the pipeline, which cross-fits the encoding.

## Neighborhood features

Statistics of the $k$ nearest rows, in space or in feature space: mean target of the neighbors, number of neighbors within a radius, distance to the nearest point. Exclude the row itself and the validation rows when the statistic uses the target.

For non-negative profiles (compositions, abundances), the Bray-Curtis distance compares proportions:

$$
d(u,v)=\frac{\sum_j \lvert u_j-v_j \rvert}{\sum_j \lvert u_j+v_j \rvert}
$$

## Checks

- The feature is known at prediction time.
- Zero denominators, negative values and missing values are handled.
- Unseen groups get a fallback value.
- Merges keep the number of rows.
- The cross-validation score improves over the baseline on the same folds.
