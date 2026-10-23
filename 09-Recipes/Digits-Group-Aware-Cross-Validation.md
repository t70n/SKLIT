# Digits: Group-Aware Cross-Validation

Ignoring the groups of a dataset gives an optimistic score. The digits dataset contains several samples written by the same person: compare K-fold without shuffling, K-fold with shuffling, and `GroupKFold`.

Dataset: `load_digits`, shipped with scikit-learn: 1,797 images of 8x8 pixels, gray levels 0 to 16, written by 13 people (`print(digits.DESCR)`).

```python
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

digits = load_digits()
data, target = digits.data, digits.target
model = make_pipeline(MinMaxScaler(), LogisticRegression(max_iter=1000))
```

`MinMaxScaler` suits pixels bounded between 0 and 16. `StandardScaler` would blow up the border pixels, which are almost always 0 and have a tiny standard deviation.

## 1. K-fold with and without shuffling

```python
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score

scores = pd.DataFrame({
    "KFold without shuffling": cross_val_score(model, data, target, cv=KFold(shuffle=False), n_jobs=2),
    "KFold with shuffling": cross_val_score(model, data, target, cv=KFold(shuffle=True, random_state=0), n_jobs=2),
})
print(scores.mean())
scores.plot.hist(bins=16, edgecolor="black", alpha=0.7)
plt.xlabel("Accuracy")
plt.show()
```

Shuffling raises the accuracy from about 0.93 to 0.97. The shuffled estimate is not the better one: it is the optimistic one.

## 2. Why: samples grouped by writer

The file is ordered by writer. Without shuffling, a writer's samples stay mostly in one fold. With shuffling, the same writer appears in training and test, and the model can recognize the writer's style instead of the digit. For a new writer, that shortcut does not exist.

## 3. Rebuild the groups

The writers are not given, but each new form starts with the digits written in order (0, 1, 2, ...), which shows on a plot of `target` against the row index. The boundaries of the blocks:

```python
import numpy as np

writer_boundaries = [0, 130, 256, 386, 516, 646, 776, 915, 1029, 1157, 1287, 1415, 1545, 1667, 1797]
groups = np.zeros_like(target)
for group_id, (start, end) in enumerate(zip(writer_boundaries[:-1], writer_boundaries[1:])):
    groups[start:end] = group_id
```

14 blocks for 13 writers: an approximation, good enough to keep each writer's samples together.

## 4. Group-aware cross-validation

```python
from sklearn.model_selection import GroupKFold

scores_group = cross_val_score(model, data, target, groups=groups, cv=GroupKFold(), n_jobs=2)
print(f"Accuracy: {scores_group.mean():.3f} +/- {scores_group.std():.3f}")
```

## Results

| Strategy | Mean accuracy | Same writer in training and test |
| --- | ---: | --- |
| KFold without shuffling | 0.93 | Partly, at the fold boundaries |
| KFold with shuffling | 0.97 | Yes |
| GroupKFold | 0.92 | No |

The group-aware estimate is the honest one for new writers. The same problem appears with several measurements per patient, several transactions per customer, or several images per device. Other group splitters: `GroupShuffleSplit`, `LeaveOneGroupOut`, `StratifiedGroupKFold`.
