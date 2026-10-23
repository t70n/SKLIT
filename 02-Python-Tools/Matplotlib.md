# Matplotlib

Matplotlib draws the plots in Python; pandas and seaborn plots are built on it. Use the object interface: a `Figure` contains one or several `Axes`, and each `Axes` is a plot.

```python
import matplotlib.pyplot as plt
```

## Basic plot

```python
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x, y_train, label="train", color="tab:blue", linestyle="--", marker="o")
ax.plot(x, y_test, label="test", color="tab:orange")
ax.set(xlabel="max_depth", ylabel="Accuracy", title="Validation curve")
ax.legend()
ax.grid(alpha=0.3)
plt.show()
```

## Plot types

| Plot | Code | Use |
| --- | --- | --- |
| Line | `ax.plot(x, y)` | Curves, trends |
| Scatter | `ax.scatter(x, y, c=labels, s=10, alpha=0.5)` | Relation between two variables |
| Histogram | `ax.hist(x, bins=30)` | Distribution |
| Bar | `ax.bar(names, values)`, `ax.barh(names, values)` | Compare categories |
| Box plot | `ax.boxplot(data, tick_labels=names)` | Median, quartiles, outliers |
| Error bars | `ax.errorbar(x, mean, yerr=std, fmt="o")` | Mean and standard deviation |
| Band | `ax.fill_between(x, low, high, alpha=0.2)` | Spread around a curve |
| Image | `ax.imshow(matrix, cmap="viridis")` | Matrix, image |
| Reference line | `ax.axhline(0)`, `ax.axvline(x0, linestyle="--")` | Threshold, baseline |

## Several plots

```python
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 4), sharey=True)
axes[0].hist(x, bins=30)
axes[1].scatter(x, y_train)
fig.suptitle("Title of the figure")
fig.tight_layout()
```

With several rows and columns, `axes` is 2D: `axes[row, col]`. Loop over every plot with `for ax in axes.ravel():`.

## Axes, scales and ticks

```python
ax.set_xlim(0, 100)
ax.set_xscale("log")                 # "symlog" for signed values over several orders of magnitude
ax.set_xticks([0, 50, 100])
ax.tick_params(axis="x", rotation=45)
ax.set_aspect("equal")
```

## Colors and colorbar

```python
points = ax.scatter(X[:, 0], X[:, 1], c=y, cmap="viridis")
fig.colorbar(points, ax=ax, label="target")
```

Use the same `vmin` and `vmax` on plots that must be compared.

## Annotate

```python
ax.text(x0, y0, "best", ha="center")
ax.annotate("outlier", xy=(x1, y1), xytext=(x1 + 1, y1 + 1), arrowprops={"arrowstyle": "->"})
```

## Save

```python
fig.savefig("figure.png", dpi=200, bbox_inches="tight")
fig.savefig("figure.pdf")             # vector format for reports
```

Save before `plt.show()`: after it, the saved figure can be empty.

## Plot from pandas

```python
df["age"].plot.hist(bins=30)
df.plot.scatter(x="age", y="hours-per-week", alpha=0.3)
df["workclass"].value_counts().plot.barh()
df.hist(figsize=(12, 8))              # one histogram per numerical column
```

Each call returns an `Axes`; pass `ax=ax` to draw into an existing figure.

## Style

```python
plt.style.use("seaborn-v0_8-whitegrid")    # list the styles with plt.style.available
plt.rcParams["figure.figsize"] = (8, 5)
```

## Pitfalls

- `plt.xlabel` acts on the current plot, `ax.set_xlabel` on a given plot: with several plots, use `ax`.
- Overlapping labels: `fig.tight_layout()` or `plt.subplots(layout="constrained")`.
- In a notebook, end the cell with `plt.show()`, or assign the result to `_`, to avoid printing the returned object.
- `boxplot(vert=False)` is deprecated since Matplotlib 3.11: use `orientation="horizontal"`.
