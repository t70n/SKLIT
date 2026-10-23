# Boosting with Sample Weights

The core idea of AdaBoost by hand: find the samples a first tree gets wrong, give them more weight, and fit a second tree that focuses on them.

Dataset: `penguins_classification.csv`, two culmen features, three species.

```python
import pandas as pd

penguins = pd.read_csv("../datasets/penguins_classification.csv")
culmen_columns = ["Culmen Length (mm)", "Culmen Depth (mm)"]
data, target = penguins[culmen_columns], penguins["Species"]
```

## 1. A weak first tree

```python
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.tree import DecisionTreeClassifier

tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(data, target)
misclassified = np.flatnonzero(target != tree.predict(data))

DecisionBoundaryDisplay.from_estimator(tree, data, response_method="predict", alpha=0.5)
sns.scatterplot(data=penguins, x=culmen_columns[0], y=culmen_columns[1], hue="Species")
sns.scatterplot(data=data.iloc[misclassified], x=culmen_columns[0], y=culmen_columns[1],
                marker="+", s=150, color="black", label="misclassified")
plt.show()
```

## 2. Reweight the mistakes

```python
sample_weight = np.zeros(len(target))
sample_weight[misclassified] = 1.0

weighted_tree = DecisionTreeClassifier(max_depth=2, random_state=0)
weighted_tree.fit(data, target, sample_weight=sample_weight)

still_wrong = np.intersect1d(misclassified, np.flatnonzero(target != weighted_tree.predict(data)))
print(f"{len(still_wrong)} of {len(misclassified)} previous mistakes remain")
```

This extreme version gives weight 0 to the correct samples. AdaBoost keeps every sample, increases the weight of the mistakes gradually, and combines the trees with weights that depend on their errors.

## 3. AdaBoost

```python
from sklearn.ensemble import AdaBoostClassifier

adaboost = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=2, random_state=0), n_estimators=3, random_state=0
)
adaboost.fit(data, target)

for round_index, weak_tree in enumerate(adaboost.estimators_):
    DecisionBoundaryDisplay.from_estimator(
        weak_tree, data.to_numpy(), response_method="predict", alpha=0.5,
        xlabel=culmen_columns[0], ylabel=culmen_columns[1],
    )
    sns.scatterplot(data=penguins, x=culmen_columns[0], y=culmen_columns[1], hue="Species")
    plt.title(f"Weak learner of round {round_index}")
    plt.show()
```

The weak trees are fitted without feature names, hence `data.to_numpy()`. Each round focuses on a different region; the weighted vote is stronger than any single tree.

## Bagging versus boosting

- Bagging fits independent learners on bootstrap samples and averages them: it reduces the variance.
- Boosting fits learners one after the other, focused on the previous mistakes: it reduces the bias, and is sensitive to mislabeled samples and outliers.
