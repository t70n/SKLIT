# Learning and Validation Curves

Two diagnostics computed with cross-validation:

| Curve | x-axis | Question |
| --- | --- | --- |
| Validation curve | One hyperparameter | Where does the model start to underfit or overfit? |
| Learning curve | Size of the training set | Would more data help? |

## Validation curve

```python
import numpy as np
from sklearn.model_selection import ValidationCurveDisplay
from sklearn.tree import DecisionTreeRegressor

ValidationCurveDisplay.from_estimator(
    DecisionTreeRegressor(random_state=0), X, y,
    param_name="max_depth",
    param_range=np.arange(1, 16),
    cv=5,
    scoring="neg_mean_absolute_error",
    negate_score=True,              # plot the positive MAE
    std_display_style="errorbar",
)
```

Read from left to right:

- Low complexity: both scores poor, underfitting.
- Good zone: best test score, small gap with the training score.
- High complexity: the training score keeps improving while the test score degrades, overfitting.

For a step of a pipeline, use `<step>__<parameter>`. Explore parameters that span several orders of magnitude (`C`, `gamma`, `alpha`, `learning_rate`) on a log grid:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ValidationCurveDisplay.from_estimator(
    make_pipeline(StandardScaler(), SVR(C=10)), X, y,
    param_name="svr__gamma",
    param_range=np.logspace(-3, 2, 20),
    cv=5,
)
```

The values without the plot:

```python
from sklearn.model_selection import validation_curve

train_scores, test_scores = validation_curve(
    DecisionTreeRegressor(random_state=0), X, y,
    param_name="max_depth", param_range=np.arange(1, 16), cv=5,
)
```

Both arrays have one row per parameter value and one column per split.

## Learning curve

```python
from sklearn.model_selection import LearningCurveDisplay, ShuffleSplit

LearningCurveDisplay.from_estimator(
    DecisionTreeRegressor(max_depth=5, random_state=0), X, y,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=ShuffleSplit(n_splits=30, test_size=0.2, random_state=0),
    score_type="both",
    scoring="neg_mean_absolute_error",
    negate_score=True,
)
```

`train_sizes` given as fractions are relative to the training part of each split. `learning_curve` returns the values without plotting.

| Pattern | Diagnosis | What helps |
| --- | --- | --- |
| Both scores poor and close | Underfitting | More flexible model, better features; more data does not help |
| Large gap that shrinks with more data | Overfitting | More data, regularization, simpler model |
| Both scores good and flat | Good fit | More data brings little |
| Test score still improving at the largest size | Data-limited | More data |

The bands show the spread over the splits. A learning curve fits the model `len(train_sizes) * n_splits` times: use `n_jobs` for slow models.
