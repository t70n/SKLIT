# Decision Tree Interpretation and Tuning

A decision tree from end to end: decision regions, learned rules, leaf probabilities, regression against a linear model, extrapolation, and tuning.

Datasets: `penguins_classification.csv` (culmen length and depth, species) and `penguins_regression.csv` (flipper length, body mass).

```python
import pandas as pd
from sklearn.model_selection import train_test_split

penguins = pd.read_csv("../datasets/penguins_classification.csv")
culmen_columns = ["Culmen Length (mm)", "Culmen Depth (mm)"]
data, target = penguins[culmen_columns], penguins["Species"]
data_train, data_test, target_train, target_test = train_test_split(data, target, random_state=0)
```

## 1. A shallow classification tree

```python
from sklearn.tree import DecisionTreeClassifier

classifier = DecisionTreeClassifier(max_depth=2, random_state=0).fit(data_train, target_train)
print(f"Accuracy: {classifier.score(data_test, target_test):.3f}")
```

## 2. Decision regions

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import DecisionBoundaryDisplay

DecisionBoundaryDisplay.from_estimator(
    classifier, data_train, response_method="predict", multiclass_colors="tab10", alpha=0.5
)
sns.scatterplot(
    data=penguins, x=culmen_columns[0], y=culmen_columns[1],
    hue="Species", hue_order=classifier.classes_, palette="tab10",
)
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.show()
```

Each split tests one feature, so the regions are rectangles. `multiclass_colors` needs scikit-learn 1.7; `hue_order` gives the points the same colors as the regions.

## 3. Learned rules

```python
from sklearn.tree import plot_tree

plt.figure(figsize=(10, 6))
plot_tree(
    classifier, feature_names=culmen_columns, class_names=list(classifier.classes_),
    impurity=False, proportion=True, filled=True,
)
plt.show()
```

## 4. Leaf probabilities

```python
sample = pd.DataFrame({"Culmen Length (mm)": [35.0], "Culmen Depth (mm)": [17.0]})
pd.Series(classifier.predict_proba(sample)[0], index=classifier.classes_)
```

The probability of class $k$ is its share among the training samples of the reached leaf: $P(y=k \mid x) = n_{k,\text{leaf}} / n_{\text{leaf}}$. Small leaves give unstable, overconfident probabilities.

## 5. Regression: tree against linear model

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

penguins_regression = pd.read_csv("../datasets/penguins_regression.csv")
feature = "Flipper Length (mm)"
data_regression = penguins_regression[[feature]]
target_regression = penguins_regression["Body Mass (g)"]

linear = LinearRegression().fit(data_regression, target_regression)
tree = DecisionTreeRegressor(max_depth=3, random_state=0).fit(data_regression, target_regression)

grid = pd.DataFrame({feature: np.linspace(data_regression[feature].min() - 20, data_regression[feature].max() + 20, 300)})
plt.scatter(data_regression[feature], target_regression, color="black", alpha=0.5)
plt.plot(grid[feature], linear.predict(grid), label="linear regression")
plt.plot(grid[feature], tree.predict(grid), label="decision tree")
for limit in (data_regression[feature].min(), data_regression[feature].max()):
    plt.axvline(limit, color="grey", linestyle="--")
plt.legend()
plt.show()
```

The tree is piecewise constant: each leaf predicts the mean of its samples. Outside the training range (dashed lines), it repeats the value of the last leaf, while the linear model extends its trend.

## 6. Tune the complexity

```python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    DecisionTreeClassifier(random_state=0),
    param_grid={"max_depth": np.arange(1, 10), "min_samples_leaf": [1, 5, 10, 30, 60]},
    cv=5,
    return_train_score=True,
)
search.fit(data_train, target_train)
print(search.best_params_, f"{search.best_score_:.3f}")

results = pd.DataFrame(search.cv_results_)
best_leaf = search.best_params_["min_samples_leaf"]
subset = results[results["param_min_samples_leaf"] == best_leaf]
subset.plot(x="param_max_depth", y=["mean_train_score", "mean_test_score"], marker="o")
plt.ylabel("Accuracy")
plt.title(f"min_samples_leaf={best_leaf}")
plt.show()
```

Depth sets the number of successive rules; `min_samples_leaf` sets how many samples support each prediction. The gap between the two curves shows the overfitting of deep trees. For a regression tree, use `DecisionTreeRegressor` with `scoring="neg_mean_absolute_error"`.
