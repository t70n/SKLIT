# Seaborn

Seaborn draws statistical plots directly from a DataFrame: pass `data=df`, then column names for `x`, `y` and `hue`. It draws on Matplotlib axes, so titles, labels and `ax=` work as usual.

```python
import matplotlib.pyplot as plt
import seaborn as sns
```

## Which plot for which question

| Question | Plot |
| --- | --- |
| Distribution of a numerical variable | `sns.histplot`, `sns.kdeplot` |
| Frequency of each category | `sns.countplot` |
| Median, quartiles and outliers per group | `sns.boxplot`, `sns.violinplot` |
| Relation between two numerical variables | `sns.scatterplot`, `sns.regplot` |
| Every pairwise relation | `sns.pairplot` |
| Correlation matrix | `sns.heatmap` |
| Mean of a variable per category | `sns.barplot` |

For model diagnostics, scikit-learn has its own `Display` objects: `ConfusionMatrixDisplay`, `RocCurveDisplay`, `PrecisionRecallDisplay`, `LearningCurveDisplay`, `ValidationCurveDisplay`, `PredictionErrorDisplay` and `DecisionBoundaryDisplay`.

## Histogram

```python
sns.histplot(data=df, x="age", bins=30, kde=True)
plt.title("Distribution of age")
plt.show()
```

`kde=True` adds a smoothed density curve. Too few bins hide the shape; too many show noise.

Compare classes of different sizes:

```python
sns.histplot(data=df, x="age", hue="class", stat="density", common_norm=False, element="step")
```

`common_norm=False` normalizes each class separately.

## Count plot

```python
order = df["workclass"].value_counts().index
sns.countplot(data=df, y="workclass", order=order, hue="workclass", legend=False)
```

Since seaborn 0.13, a `palette` needs a `hue`; `legend=False` removes the redundant legend.

## Box plot and violin plot

```python
sns.boxplot(data=df, x="class", y="age")
sns.violinplot(data=df, x="class", y="age")
```

The box shows the median and the quartiles; points beyond 1.5 IQR from the box are drawn one by one.

## Scatter plot

```python
sns.scatterplot(data=df, x="age", y="hours-per-week", hue="class", alpha=0.5)
sns.regplot(data=df, x="age", y="hours-per-week", scatter=False, color="red")   # linear fit
```

`hue`, `size` and `style` encode additional variables.

With thousands of points:

```python
sns.scatterplot(data=df, x="age", y="hours-per-week", alpha=0.2, s=10)          # transparency
sns.scatterplot(data=df.sample(2000, random_state=0), x="age", y="hours-per-week")  # subsample
plt.hexbin(df["age"], df["hours-per-week"], gridsize=40, cmap="viridis")         # 2D histogram
```

## Pair plot

```python
sns.pairplot(data=df, vars=["age", "education-num", "hours-per-week"], hue="class", corner=True)
```

A scatter plot for every pair and the distributions on the diagonal; `corner=True` keeps the lower triangle only. The number of panels grows quadratically: select a few columns.

## Heatmap

```python
import numpy as np

corr = df.select_dtypes(include="number").corr()
mask = np.triu(np.ones_like(corr, dtype=bool))      # hide the duplicated upper triangle
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, center=0)
```

With `vmin=-1` and `vmax=1`, the colors mean the same thing on every plot.

## Several plots

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(data=df, x="age", ax=axes[0])
sns.boxplot(data=df, x="class", y="age", ax=axes[1])
fig.tight_layout()
```

## Good practice

- One question per plot, stated in the title.
- Axis labels with units.
- Same scales and colors on plots that are compared.
