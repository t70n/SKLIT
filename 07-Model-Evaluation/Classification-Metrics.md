# Classification Metrics

## Confusion matrix

|  | Predicted positive | Predicted negative |
| --- | --- | --- |
| Actually positive | True positive (TP) | False negative (FN) |
| Actually negative | False positive (FP) | True negative (TN) |

```python
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

y_pred = model.predict(X_test)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()     # labels 0 and 1
ConfusionMatrixDisplay.from_estimator(model, X_test, y_test)
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, normalize="true")   # recall per class on the diagonal
```

scikit-learn puts the true labels in rows and the predicted labels in columns, in sorted order. With labels `0` and `1`, the matrix is:

$$
\begin{bmatrix} TN & FP \\ FN & TP \end{bmatrix}
$$

String labels are sorted alphabetically (`"donated"` before `"not donated"`): fix the order with `labels=[...]`.

## Metrics from the confusion matrix

| Metric | Formula | Question |
| --- | --- | --- |
| Accuracy | $\frac{TP+TN}{TP+TN+FP+FN}$ | Share of correct predictions |
| Precision | $\frac{TP}{TP+FP}$ | When the model says positive, how often is it right? |
| Recall (sensitivity, TPR) | $\frac{TP}{TP+FN}$ | Share of the positives found |
| Specificity (TNR) | $\frac{TN}{TN+FP}$ | Share of the negatives correctly rejected |
| False positive rate | $\frac{FP}{FP+TN}$ | Share of the negatives raised as alarms, $1-\text{specificity}$ |
| Balanced accuracy | $\frac{1}{K}\sum_k \text{recall}_k$ | Mean recall over the $K$ classes |
| F1 | $2\frac{PR}{P+R}$ | Harmonic mean of precision $P$ and recall $R$ |
| $F_\beta$ | $(1+\beta^2)\frac{PR}{\beta^2P+R}$ | $\beta>1$ favors recall, $\beta<1$ favors precision |
| MCC | $\frac{TP\cdot TN-FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$ | Correlation between truth and prediction: $-1$ to $1$, 0 at chance |

```python
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    f1_score, matthews_corrcoef, precision_score, recall_score,
)

accuracy_score(y_test, y_pred)
balanced_accuracy_score(y_test, y_pred)
precision_score(y_test, y_pred), recall_score(y_test, y_pred), f1_score(y_test, y_pred)
matthews_corrcoef(y_test, y_pred)
print(classification_report(y_test, y_pred))
```

- **Accuracy** is misleading on imbalanced data: with 95% negatives, always predicting negative gives 0.95.
- **Balanced accuracy** equals the accuracy when the classes are balanced, and every dummy classifier gets $1/K$ whatever the proportions.
- **Precision** matters when false alarms are expensive (blocking a legitimate payment); **recall** when misses are expensive (disease screening).
- Precision is undefined when nothing is predicted positive; `zero_division` sets the value returned.
- Specificity is the recall of the negative class: `recall_score(y_test, y_pred, pos_label=0)`.

## Decision threshold

`predict` returns the positive class when its probability exceeds 0.5. A higher threshold raises the precision and lowers the recall; a lower threshold does the opposite. Choose it from the cost of FP and FN, on validation data:

```python
from sklearn.model_selection import FixedThresholdClassifier, TunedThresholdClassifierCV

fixed = FixedThresholdClassifier(model, threshold=0.3)                     # favors recall
tuned = TunedThresholdClassifierCV(model, scoring="balanced_accuracy").fit(X_train, y_train)
tuned.best_threshold_
```

Both exist since scikit-learn 1.5. The threshold applies to the probability of `classes_[1]`; with string labels, set `pos_label`.

## ROC curve and ROC-AUC

The ROC curve plots the true positive rate against the false positive rate for every threshold. The area under the curve is:

$$
\text{AUC} = P\bigl(s(x^+) > s(x^-)\bigr)
$$

the probability that a random positive gets a higher score than a random negative: 0.5 for a random ranking, 1 for a perfect one. It measures the ranking, not the accuracy at one threshold.

```python
from sklearn.metrics import RocCurveDisplay, roc_auc_score

roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])     # scores, never hard labels
RocCurveDisplay.from_estimator(model, X_test, y_test, plot_chance_level=True)
```

## Precision-recall curve and average precision

Precision against recall for every threshold; true negatives are ignored. The chance level is a horizontal line at the share of positives. The curve is summarized by the average precision:

$$
\text{AP} = \sum_n (R_n - R_{n-1})P_n
$$

```python
from sklearn.metrics import PrecisionRecallDisplay, average_precision_score

average_precision_score(y_test, model.predict_proba(X_test)[:, 1])
PrecisionRecallDisplay.from_estimator(model, X_test, y_test, plot_chance_level=True)
```

| | ROC-AUC | Average precision |
| --- | --- | --- |
| Uses the true negatives | Yes | No |
| Chance level | 0.5 | Share of positives |
| Rare positive class | Can look optimistic | Shows the difficulty |
| Typical use | Balanced classes, overall ranking | Fraud, rare diseases, defects |

## Probabilities

When the probabilities drive the decision, evaluate them directly:

- **Log loss** (`log_loss`, `"neg_log_loss"`): heavily penalizes confident mistakes.
- **Brier score** (`brier_score_loss`, `"neg_brier_score"`): mean squared error of the probabilities.
- **Calibration curve** (`CalibrationDisplay`): predicted probability against observed frequency. Recalibrate with `CalibratedClassifierCV`.

A model can rank well (high AUC) and still give badly calibrated probabilities.

## String labels

Metrics take label `1` as the positive class by default. With other labels, pass `pos_label`:

```python
precision_score(y_true, y_pred_labels, pos_label="donated")
```

In cross-validation, `scoring="precision"` fails with string labels: use `make_scorer(precision_score, pos_label="donated")`. `"accuracy"` and `"balanced_accuracy"` work directly.

## Multiclass

| `average` | Computation |
| --- | --- |
| `"macro"` | Mean over the classes, every class weighs the same |
| `"weighted"` | Mean weighted by the size of each class |
| `"micro"` | Global TP, FP and FN over all the classes |
| `None` | One score per class |

Macro scores reveal a poorly predicted rare class; weighted scores hide it. Scorer names: `"f1_macro"`, `"precision_weighted"`, `"roc_auc_ovr"`, ...

## Class imbalance

| Accuracy | Balanced accuracy | Reading |
| --- | --- | --- |
| High | Low | Biased toward the majority class |
| High | High | Good on both classes |
| Low | Low | Poor model overall |

Remedies:

- Metrics that account for the imbalance: balanced accuracy, precision and recall of the minority class, F1, average precision, MCC.
- Stratified splits: `stratify=y`, `StratifiedKFold`.
- `class_weight="balanced"`.
- A tuned threshold instead of 0.5.
- Resampling of the training folds only, for example with `imbalanced-learn`.

## Which metric

| Situation | Metric |
| --- | --- |
| Balanced classes, equal error costs | Accuracy, with the confusion matrix |
| Imbalanced classes, both classes matter | Balanced accuracy, MCC |
| False positives are expensive | Precision, $F_\beta$ with $\beta<1$ |
| False negatives are expensive | Recall, $F_\beta$ with $\beta>1$ |
| Ranking quality over all thresholds | ROC-AUC |
| Rare positive class | Average precision, plus precision and recall at the chosen threshold |
| Probabilities drive the decision | Log loss, calibration curve |

## Example: reading a metric profile

| Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| 0.827 | 0.864 | 0.689 | 0.767 | 0.902 |

- 86% of the positive predictions are right: few false alarms.
- Only 69% of the positives are found: 31% are missed.
- F1 is pulled down by the recall: $2\times\frac{0.864 \times 0.689}{0.864 + 0.689} = 0.767$.
- A high AUC with a modest recall means a good ranking with a conservative threshold. If misses are costly, choose a lower threshold on validation data.
- These numbers alone do not give the confusion matrix: the class proportions and the sample size are missing.
