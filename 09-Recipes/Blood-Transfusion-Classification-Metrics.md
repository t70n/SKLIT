# Blood Transfusion: Imbalanced Classification Metrics

Why accuracy alone is misleading on an imbalanced problem, and which metrics to read instead.

Dataset: `blood_transfusion.csv`. Each row is a donor (`Recency`, `Frequency`, `Monetary`, `Time`); the target `Class` says whether the person gave blood (`"donated"`) or not (`"not donated"`). 76% of the rows are `"not donated"`.

```python
import pandas as pd
from sklearn.model_selection import train_test_split

blood_transfusion = pd.read_csv("../datasets/blood_transfusion.csv")
data = blood_transfusion.drop(columns="Class")
target = blood_transfusion["Class"]

data_train, data_test, target_train, target_test = train_test_split(
    data, target, shuffle=True, random_state=0, test_size=0.5
)
```

## 1. Accuracy against a dummy baseline

```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

classifier = LogisticRegression().fit(data_train, target_train)
target_predicted = classifier.predict(data_test)
dummy = DummyClassifier(strategy="most_frequent").fit(data_train, target_train)

print(f"Logistic regression accuracy: {classifier.score(data_test, target_test):.3f}")
print(f"Dummy accuracy: {dummy.score(data_test, target_test):.3f}")
```

The logistic regression reaches about 0.78, the dummy that always predicts `"not donated"` about 0.76: accuracy hides that the model barely finds the donors.

## 2. Confusion matrix, precision and recall

```python
from sklearn.metrics import ConfusionMatrixDisplay, precision_score, recall_score

ConfusionMatrixDisplay.from_estimator(classifier, data_test, target_test)
print(f"Precision: {precision_score(target_test, target_predicted, pos_label='donated'):.3f}")
print(f"Recall: {recall_score(target_test, target_predicted, pos_label='donated'):.3f}")
```

Labels are sorted alphabetically, so `"donated"` comes first: true positives are in the top-left cell, false negatives top-right, false positives bottom-left. With string labels, `pos_label` tells which class is positive.

Precision is about 0.69 and recall about 0.12: when the model predicts a donor it is often right, but it finds only 12% of the donors.

## 3. Balanced accuracy

```python
from sklearn.metrics import balanced_accuracy_score

print(f"Balanced accuracy: {balanced_accuracy_score(target_test, target_predicted):.3f}")
```

About 0.55, close to the 0.5 of a dummy: the model is biased toward `"not donated"`.

## 4. Precision-recall and ROC curves

```python
import matplotlib.pyplot as plt
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

fig, axes = plt.subplots(ncols=2, figsize=(14, 6))
PrecisionRecallDisplay.from_estimator(
    classifier, data_test, target_test, pos_label="donated", plot_chance_level=True, ax=axes[0]
)
RocCurveDisplay.from_estimator(
    classifier, data_test, target_test, pos_label="donated", plot_chance_level=True, ax=axes[1]
)
fig.suptitle("Precision-recall and ROC curves")
plt.show()
```

- Precision-recall: the chance level is a horizontal line at the share of donors; the legend gives the average precision.
- ROC: the chance level is the diagonal (AUC 0.5), where every dummy classifier lies.

With a rare positive class, the precision-recall curve is the more informative one.

## 5. Cross-validated metrics with string labels

```python
from sklearn.metrics import make_scorer
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.tree import DecisionTreeClassifier

tree = DecisionTreeClassifier(random_state=0)

scores = cross_val_score(tree, data, target, cv=10, scoring="balanced_accuracy")
print(f"Balanced accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")

precision_donated = make_scorer(precision_score, pos_label="donated")
scores = cross_val_score(tree, data, target, cv=10, scoring=precision_donated)
print(f"Precision for 'donated': {scores.mean():.3f} +/- {scores.std():.3f}")
```

`scoring="precision"` would fail with `pos_label=1 is not a valid label`: the scorer has to know the positive class.

```python
cv_results = cross_validate(tree, data, target, cv=5, scoring=["accuracy", "balanced_accuracy"])

plt.boxplot(
    [cv_results["test_accuracy"], cv_results["test_balanced_accuracy"]],
    tick_labels=["Accuracy", "Balanced accuracy"],
)
plt.ylabel("Score")
plt.title("Accuracy and balanced accuracy over the folds")
plt.show()
```

## Interpretation

- A balanced accuracy much lower than the accuracy means a model biased toward the majority class.
- Remedies: `class_weight="balanced"`, a tuned decision threshold, resampling of the training folds, or a metric focused on the class of interest.
- If both metrics are low, the model underfits: try a more flexible model or better features.
