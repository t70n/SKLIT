# Dummy Classifier Baselines

How much does a logistic regression really learn on Adult Census? Compare it, on the same cross-validation splits, with classifiers that ignore the features.

Dataset: `adult-census-numeric-all.csv`, the numerical columns of Adult Census with the target `class` (76% of `<=50K`).

```python
import pandas as pd

adult_census = pd.read_csv("../datasets/adult-census-numeric-all.csv")
data = adult_census.drop(columns="class")
target = adult_census["class"]
target.value_counts(normalize=True)
```

## Models on shared splits

```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ShuffleSplit, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cv = ShuffleSplit(n_splits=10, test_size=0.5, random_state=0)
scoring = ["accuracy", "balanced_accuracy"]
minority_class = target.value_counts().idxmin()     # " >50K": the labels start with a space

models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
    "Most frequent": DummyClassifier(strategy="most_frequent"),
    "Stratified": DummyClassifier(strategy="stratified", random_state=0),
    "Uniform": DummyClassifier(strategy="uniform", random_state=0),
    "Constant minority": DummyClassifier(strategy="constant", constant=minority_class),
}
results = {
    name: cross_validate(model, data, target, cv=cv, scoring=scoring, n_jobs=2)
    for name, model in models.items()
}
```

## Scores

```python
accuracy = pd.DataFrame({name: result["test_accuracy"] for name, result in results.items()})
balanced_accuracy = pd.DataFrame({name: result["test_balanced_accuracy"] for name, result in results.items()})

pd.DataFrame({
    "accuracy": accuracy.mean(),
    "accuracy std": accuracy.std(),
    "balanced accuracy": balanced_accuracy.mean(),
}).round(3)
```

```python
import matplotlib.pyplot as plt
import numpy as np

accuracy.plot.hist(bins=np.linspace(0.2, 0.9, 80), alpha=0.6, edgecolor="black")
plt.legend(bbox_to_anchor=(1.05, 0.8), loc="upper left")
plt.xlabel("Accuracy")
plt.title("Distribution of the test accuracy")
plt.show()
```

## Results

| Model | Accuracy | Balanced accuracy |
| --- | ---: | ---: |
| Logistic regression | 0.81 | 0.67 |
| Most frequent | 0.76 | 0.50 |
| Stratified | 0.64 | 0.50 |
| Uniform | 0.50 | 0.50 |
| Constant minority | 0.24 | 0.50 |

- The most-frequent dummy is the accuracy to beat: 0.76 without learning anything.
- The stratified dummy matches its expected accuracy $p^2+(1-p)^2 \approx 0.64$.
- Every dummy has a balanced accuracy of 0.5, whatever its strategy: on imbalanced data, balanced accuracy is easier to read.
- The histogram of the logistic regression is well separated from the most-frequent one, so the model does use the features.
