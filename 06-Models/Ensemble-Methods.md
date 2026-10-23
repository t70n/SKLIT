# Ensemble Methods

An ensemble combines several models to predict better than any of them alone.

| Method | Base models | Training | Main effect | scikit-learn |
| --- | --- | --- | --- | --- |
| Bagging | Same model on bootstrap samples | Independent, in parallel | Reduces variance | `BaggingClassifier`, `RandomForestClassifier` |
| Boosting | Weak models, each one correcting the previous ones | Sequential | Reduces bias | `AdaBoostClassifier`, `GradientBoostingClassifier`, `HistGradientBoostingClassifier` |
| Voting | Different models | Independent | Averages different errors | `VotingClassifier`, `VotingRegressor` |
| Stacking | Different models, then a final model on their predictions | Base models first, final model on their cross-validated predictions | Learns how to combine them | `StackingClassifier`, `StackingRegressor` |

## Bagging versus boosting

$$
\text{Bagging: } \hat{f}(x) = \frac{1}{B}\sum_{b=1}^{B} f_b(x)
\qquad
\text{Boosting: } F_m(x) = F_{m-1}(x) + \eta\, h_m(x)
$$

| Bagging and random forests | Boosting |
| --- | --- |
| Deep trees, each one overfits | Shallow trees, each one underfits |
| Averaging reduces variance | Adding corrections reduces bias |
| More trees cost time but do not overfit | Too many trees can overfit: use early stopping |
| No learning rate | `learning_rate` sets the size of each correction |
| Easy to parallelize | Sequential |

## Voting and stacking

```python
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

estimators = [
    ("linear", make_pipeline(StandardScaler(), LogisticRegression())),
    ("forest", RandomForestClassifier(random_state=0)),
]
voting = VotingClassifier(estimators, voting="soft")     # average of the probabilities
stacking = StackingClassifier(estimators, final_estimator=LogisticRegression())
```

They help when the base models make different kinds of errors. Evaluate them with the same cross-validation as their components.

## Tuning in short

- **Random forest**: `max_features` (lower decorrelates the trees), `min_samples_leaf`, `max_depth`; `n_estimators` as large as time allows.
- **Boosting**: `learning_rate` together with the number of trees, shallow trees (`max_depth`, `max_leaf_nodes`), `min_samples_leaf`, and early stopping with a large iteration limit.
