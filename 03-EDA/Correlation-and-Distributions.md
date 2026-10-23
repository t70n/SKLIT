# Correlation and Distributions

## Common distributions

| Distribution | Values | Mean | Variance | Typical data |
| --- | --- | --- | --- | --- |
| Bernoulli $(p)$ | 0 or 1 | $p$ | $p(1-p)$ | Binary flag, binary target |
| Binomial $(n, p)$ | $0, \ldots, n$ | $np$ | $np(1-p)$ | Successes in $n$ trials |
| Poisson $(\lambda)$ | $0, 1, 2, \ldots$ | $\lambda$ | $\lambda$ | Counts per interval |
| Categorical $(p_1, \ldots, p_K)$ | $K$ categories | - | - | Nominal variable |
| Uniform $(a, b)$ | $[a, b]$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ | Flat histogram |
| Normal $(\mu, \sigma^2)$ | All reals | $\mu$ | $\sigma^2$ | Measurement errors, heights |
| Lognormal ($\log X$ normal) | $x > 0$ | $e^{\mu+\sigma^2/2}$ | $(e^{\sigma^2}-1)e^{2\mu+\sigma^2}$ | Incomes, prices, durations |
| Exponential $(\lambda)$ | $x \geq 0$ | $\frac{1}{\lambda}$ | $\frac{1}{\lambda^2}$ | Waiting times |

Probability laws:

- Binomial: $P(X=k)=\binom{n}{k}p^k(1-p)^{n-k}$
- Poisson: $P(X=k)=\frac{e^{-\lambda}\lambda^k}{k!}$
- Normal: $f(x)=\frac{1}{\sigma\sqrt{2\pi}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$
- Exponential: $f(x)=\lambda e^{-\lambda x}$

A right-skewed positive variable (lognormal, exponential) often becomes more symmetric with `np.log1p`.

## Correlation coefficients

| Coefficient | Measures | Notes |
| --- | --- | --- |
| Pearson $r$ | Linear relation | Sensitive to outliers; $r = 0$ does not mean no relation |
| Spearman $\rho$ | Monotonic relation: Pearson on the ranks | Captures curved monotonic trends |
| Kendall $\tau$ | Agreement of the order of pairs | Small samples, ordinal data |

$$
r = \frac{\sum_i (x_i-\bar{x})(y_i-\bar{y})}{\sqrt{\sum_i (x_i-\bar{x})^2}\sqrt{\sum_i (y_i-\bar{y})^2}} \in [-1, 1]
$$

$\rho = \operatorname{corr}(\operatorname{rank}(x), \operatorname{rank}(y))$ and $\tau = \frac{C - D}{\text{number of pairs}}$, with $C$ concordant and $D$ discordant pairs.

## Which measure

| Variables | Measure |
| --- | --- |
| Two numerical, linear relation | Pearson |
| Two numerical or ordinal, monotonic relation | Spearman, Kendall for small samples |
| Two binary 0/1 | Pearson, called the phi coefficient |
| Numerical and binary | Pearson on the 0/1 coding (point-biserial), or compare the two groups |
| Two nominal | Cramér's $V$, mutual information |
| Numerical and nominal | Box plots per category, ANOVA, mutual information |

Never compute a correlation on arbitrary category codes.

## Correlation matrix

```python
numeric = df.select_dtypes(include="number")
numeric.corr()                                     # Pearson
numeric.corr(method="spearman")                    # or "kendall"
numeric.corr(method="spearman", min_periods=30)    # at least 30 complete pairs per cell
df["income"].corr(df["hours-per-week"])
```

Missing values are excluded pair by pair, so each cell can use a different number of rows.

```python
import matplotlib.pyplot as plt
import seaborn as sns

corr = numeric.corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, center=0)
plt.show()
```

## Strongest pairs

```python
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
pairs = upper.stack().rename("correlation").reset_index()
pairs["strength"] = pairs["correlation"].abs()
pairs.sort_values("strength", ascending=False).head(10)
```

## Correlation with the target

```python
numeric.corr(method="spearman")["target"].drop("target").sort_values(key=abs, ascending=False)
```

Selecting features by their correlation with the target must happen inside cross-validation, otherwise the test target leaks into the selection.

## Cramér's V

For an $r \times k$ contingency table:

$$
V = \sqrt{\frac{\chi^2 / n}{\min(r-1, k-1)}} \in [0, 1]
$$

```python
from scipy.stats import chi2_contingency


def cramers_v(a, b):
    table = pd.crosstab(a, b)
    chi2 = chi2_contingency(table)[0]
    n = table.to_numpy().sum()
    return np.sqrt((chi2 / n) / (min(table.shape) - 1))


cramers_v(df["workclass"], df["education"])
```

## Plot before concluding

A coefficient hides clusters, curves and outliers: look at the scatter plot.

```python
sns.scatterplot(data=df, x="income", y="hours-per-week", alpha=0.4)
sns.regplot(data=df, x="income", y="hours-per-week", scatter=False, color="red")
plt.title(f"Pearson r = {df['income'].corr(df['hours-per-week']):.2f}")
plt.show()
```

## Correlation is not causation

A strong correlation can come from a common cause, reverse causality, selection bias, a shared time trend or leakage. A low Pearson coefficient does not rule out a nonlinear relation.
