# Bootstrap and Bagging by Hand

Draw bootstrap samples of a noisy dataset, fit one tree per sample, and average the trees: bagging written by hand, then with `BaggingRegressor`.

## Data

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
x = rng.uniform(-3, 3, size=30)
y = x**3 - 0.5 * (x + 1) ** 2 + 4.0 * rng.normal(size=30)
y /= y.std()

data_train = pd.DataFrame({"Feature": x})
target_train = pd.Series(y, name="Target")
data_test = pd.DataFrame({"Feature": np.linspace(-3, 3, 300)})

plt.scatter(data_train["Feature"], target_train, color="black")
plt.show()
```

## Bootstrap samples

A bootstrap sample draws $n$ rows with replacement from $n$ rows: some rows repeat, others are left out.

```python
def bootstrap_sample(data, target, seed):
    indices = np.random.default_rng(seed).choice(len(target), size=len(target), replace=True)
    return data.iloc[indices], target.iloc[indices]


data_bootstrap, target_bootstrap = bootstrap_sample(data_train, target_train, seed=0)
plt.scatter(data_train["Feature"], target_train, color="black", label="original")
plt.scatter(data_bootstrap["Feature"], target_bootstrap, facecolors="none", edgecolors="tab:blue", s=120, label="bootstrap")
plt.legend()
plt.show()
```

## One tree per sample, then the average

```python
from sklearn.tree import DecisionTreeRegressor

trees = [
    DecisionTreeRegressor(max_depth=3, random_state=0).fit(*bootstrap_sample(data_train, target_train, seed))
    for seed in range(3)
]
predictions = np.array([tree.predict(data_test) for tree in trees])

plt.scatter(data_train["Feature"], target_train, color="black")
for prediction in predictions:
    plt.plot(data_test["Feature"], prediction, linestyle="--", alpha=0.6)
plt.plot(data_test["Feature"], predictions.mean(axis=0), color="tab:orange", linewidth=3, label="average")
plt.legend()
plt.show()
```

Each tree sees a different sample, so each gives a different piecewise-constant function. Their average is smoother and less sensitive to the particular training set: bagging reduces the variance.

## With BaggingRegressor

```python
from sklearn.ensemble import BaggingRegressor

bagging = BaggingRegressor(DecisionTreeRegressor(max_depth=3), n_estimators=100, random_state=0, n_jobs=-1)
bagging.fit(data_train, target_train)

plt.scatter(data_train["Feature"], target_train, color="black")
plt.plot(data_test["Feature"], bagging.predict(data_test), color="tab:orange", linewidth=3)
plt.show()
```
