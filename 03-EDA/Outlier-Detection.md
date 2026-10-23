# Outlier Detection

An outlier is far from the rest of the data. It can be an error, an impossible value, a rare but valid case or another sub-population. Detection gives a list to investigate, not rows to delete.

## IQR rule (Tukey)

$Q_1$ and $Q_3$ are the 25th and 75th percentiles and $IQR = Q_3 - Q_1$. A value is flagged when:

$$
x < Q_1 - 1.5\,IQR \quad\text{or}\quad x > Q_3 + 1.5\,IQR
$$

These limits are the whiskers of a box plot. With $3\,IQR$, only extreme values are flagged.

```python
def iqr_outliers(series, k=1.5):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (series < q1 - k * iqr) | (series > q3 + k * iqr)


mask = iqr_outliers(df["income"])
df.loc[mask]            # full rows: the other columns help to explain the value
```

Share of flagged values per numerical column:

```python
shares = {column: iqr_outliers(df[column]).mean() for column in df.select_dtypes(include="number")}
pd.Series(shares).sort_values(ascending=False)
```

A constant column has $IQR = 0$: every other value would be flagged, so handle it separately.

## Z-score

$$
z_i = \frac{x_i - \bar{x}}{s}
$$

Flag $\lvert z_i \rvert > 3$. Only for roughly symmetric data: the mean and the standard deviation are themselves pulled by the outliers.

```python
z = (df["height"] - df["height"].mean()) / df["height"].std()
df.loc[z.abs() > 3]
```

## Robust z-score

Based on the median and the median absolute deviation (MAD):

$$
MAD = \operatorname{median}\left(\lvert x_i - \operatorname{median}(x) \rvert\right)
\qquad
z_i^{robust} = \frac{0.6745\,(x_i - \operatorname{median}(x))}{MAD}
$$

Flag $\lvert z_i^{robust} \rvert > 3.5$.

```python
median = df["income"].median()
mad = (df["income"] - median).abs().median()     # 0 for a column with more than half identical values
robust_z = 0.6745 * (df["income"] - median) / mad
df.loc[robust_z.abs() > 3.5]
```

## Domain rules

Often better than statistics:

```python
df.loc[~df["age"].between(0, 120)]
df.loc[~df["hours-per-week"].between(0, 168)]
```

## Outliers within groups

A value normal in one group can be extreme in another, such as incomes in different countries:

```python
df["income_outlier_in_country"] = df.groupby("country")["income"].transform(iqr_outliers)
```

Small groups give unstable quartiles.

## Multivariate outliers

A row can be unusual only through a combination of normal values. Tools: scatter plots and pair plots, `IsolationForest`, `LocalOutlierFactor`, `EllipticEnvelope` (Mahalanobis distance).

```python
from sklearn.ensemble import IsolationForest

features = df[["age", "income", "hours-per-week"]].dropna()
labels = IsolationForest(contamination="auto", random_state=42).fit_predict(features)
features.loc[labels == -1]          # -1 marks an outlier
```

## What to do with a flagged value

| Action | When |
| --- | --- |
| Investigate | Always first: source, unit, other columns of the row |
| Correct | The right value is known |
| Set to missing | The value is wrong but the row is useful |
| Transform with `np.log1p` | Valid values of a right-skewed variable (income, price, duration) |
| Clip | Limit the influence of extremes: `df["income"].clip(lower, upper)` |
| Flag | Keep the information as a feature: `df["income_outlier"] = mask` |
| Remove | Proven error, duplicate, or row outside the studied population |

Thresholds learned from the data, such as clipping quantiles, are computed on the training set only.
