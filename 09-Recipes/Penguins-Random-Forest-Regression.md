# Penguins Random Forest Regression

A random forest of three trees predicts the body mass of a penguin from its flipper length. Plotting each tree next to the forest shows that the forest is their average.

Dataset: `penguins_regression.csv`.

```python
import pandas as pd
from sklearn.model_selection import train_test_split

penguins = pd.read_csv("../datasets/penguins_regression.csv")
feature, target_name = "Flipper Length (mm)", "Body Mass (g)"
data, target = penguins[[feature]], penguins[target_name]
data_train, data_test, target_train, target_test = train_test_split(data, target, random_state=0)
```

## Fit and evaluate

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

forest = RandomForestRegressor(n_estimators=3, random_state=0).fit(data_train, target_train)
print(f"MAE: {mean_absolute_error(target_test, forest.predict(data_test)):.1f} g")
```

`forest.score` returns $R^2$; the MAE needs `mean_absolute_error`.

## Trees against the forest

```python
import matplotlib.pyplot as plt
import numpy as np

grid = pd.DataFrame({feature: np.linspace(170, 230, 100)})
tree_predictions = [tree.predict(grid.to_numpy()) for tree in forest.estimators_]

plt.scatter(data[feature], target, color="black", alpha=0.3)
for index, prediction in enumerate(tree_predictions, start=1):
    plt.plot(grid[feature], prediction, linestyle="--", label=f"tree {index}")
plt.plot(grid[feature], forest.predict(grid), color="tab:orange", linewidth=3, label="forest")
plt.xlabel(feature)
plt.ylabel(target_name)
plt.legend()
plt.show()
```

The trees are fitted on arrays without feature names, so they receive `grid.to_numpy()`; the forest accepts the DataFrame. With three trees the average still wiggles; more trees give a smoother, more stable curve. Compare forests with cross-validation, not on one split.
