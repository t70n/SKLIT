# AdaBoost

Adaptive boosting trains weak learners, usually decision stumps (trees of depth 1), one after the other. After each round, the misclassified samples get more weight, so the next learner focuses on them. The final prediction is a weighted vote.

```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),
    n_estimators=200,
    learning_rate=0.5,
    random_state=42,
)
model.fit(X_train, y_train)
model.score(X_test, y_test)
```

## Algorithm

Labels $y_i \in \lbrace -1, +1 \rbrace$; the sample weights $D_t(i)$ start uniform. At round $t$:

$$
\epsilon_t = \sum_i D_t(i)\,\mathbf{1}[h_t(x_i) \neq y_i]
\qquad
\alpha_t = \frac{1}{2}\ln\frac{1-\epsilon_t}{\epsilon_t}
\qquad
D_{t+1}(i) \propto D_t(i)\,e^{-\alpha_t y_i h_t(x_i)}
$$

A learner better than random ($\epsilon_t < 0.5$) gets a positive weight $\alpha_t$, and each misclassified sample has its weight multiplied by $e^{\alpha_t}$. The ensemble predicts $\operatorname{sign}\bigl(\sum_t \alpha_t h_t(x)\bigr)$, which minimizes the exponential loss $\sum_i e^{-y_iF(x_i)}$.

## Parameters

| Parameter | Effect |
| --- | --- |
| `estimator` | Weak learner, a stump by default |
| `n_estimators` | Number of rounds |
| `learning_rate` | Shrinks the weight of each learner; a smaller value needs more rounds |

Older code uses `base_estimator` (renamed `estimator` in scikit-learn 1.2) and `algorithm="SAMME.R"` (removed: scikit-learn 1.9 always uses SAMME, which also handles multiclass problems).

## Regression

```python
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor

regressor = AdaBoostRegressor(DecisionTreeRegressor(max_depth=3), n_estimators=100, learning_rate=0.05, loss="linear")
```

`loss` is `"linear"`, `"square"` or `"exponential"`.

## Notes

- No scaling needed with trees.
- Sensitive to mislabeled samples and outliers, which keep getting more weight.
- Sequential, so not parallel.
- Gradient boosting is usually more accurate and more robust on noisy tabular data.
