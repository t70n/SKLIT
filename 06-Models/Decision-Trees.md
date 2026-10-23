# Decision Trees

A tree splits the data with threshold questions ($x_j \leq t$) until the leaves are pure enough. A classification leaf predicts its majority class; a regression leaf predicts its mean target. The result is a set of axis-aligned rectangular regions.

```python
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

classifier = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_train, y_train)
regressor = DecisionTreeRegressor(max_depth=3, random_state=0)
```

## Splits

The tree grows greedily from the root. At each node, it keeps the split that most reduces the impurity:

$$
\Delta I = I(\text{parent}) - \frac{n_L}{n}I(L) - \frac{n_R}{n}I(R)
$$

| Task | Impurity of a node | `criterion` |
| --- | --- | --- |
| Classification | Gini: $1-\sum_k p_k^2$ | `"gini"` (default) |
| Classification | Entropy: $-\sum_k p_k\log p_k$ | `"entropy"`, `"log_loss"` |
| Regression | Squared error around the leaf mean | `"squared_error"` (default) |
| Regression | Absolute error around the leaf median | `"absolute_error"` |
| Regression | Poisson deviance, for counts | `"poisson"` |

$p_k$ is the share of class $k$ in the node; a pure node has impurity 0.

## Parameters

| Parameter | Effect |
| --- | --- |
| `max_depth` | Maximum number of successive questions |
| `min_samples_leaf` | Minimum samples per leaf: smoother predictions, stabler probabilities |
| `min_samples_split` | Minimum samples to split a node |
| `max_leaf_nodes` | Maximum number of leaves |
| `max_features` | Features tried at each split |
| `ccp_alpha` | Cost-complexity pruning: minimizes $R(T)+\alpha\lvert T\rvert$, where $\lvert T\rvert$ is the number of leaves |
| `class_weight` | Weights for imbalanced classes |

A fully grown tree memorizes the training set (overfitting); a stump of depth 1 underfits. Tune `max_depth` or `min_samples_leaf` with cross-validation.

## Inspect

```python
import matplotlib.pyplot as plt
from sklearn.tree import export_text, plot_tree

plot_tree(classifier, feature_names=list(X_train.columns), filled=True, impurity=False, proportion=True)
plt.show()
print(export_text(classifier, feature_names=list(X_train.columns)))
classifier.feature_importances_
```

`predict_proba` returns the class proportions of the training samples in the reached leaf: small leaves give unstable, overconfident probabilities.

## Preprocessing

- No scaling: a split only compares a value with a threshold.
- Categorical features: `OrdinalEncoder` is enough, since the tree can isolate any category with several splits. One-hot encoding adds many columns and slows training.
- Missing values are handled natively since scikit-learn 1.3: samples with a missing value go to the side that gives the best split.

## Limits

- Unstable: a small change in the data can change the first split and the whole tree. Ensembles fix this.
- Piecewise-constant predictions: a regression tree never predicts outside the range of its leaf values, so it cannot extrapolate.
- A diagonal boundary needs many axis-aligned splits.
- Impurity importances favor continuous and high-cardinality features, and they are not causal.
