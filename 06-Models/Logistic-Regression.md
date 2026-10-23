# Logistic Regression

Linear classifier: a weighted sum of the features turned into a probability by the sigmoid. Fast, interpretable, and the first baseline for classification.

$$
z = w^\top x + b
\qquad
P(y=1 \mid x) = \sigma(z) = \frac{1}{1+e^{-z}}
$$

The default threshold $0.5$ gives the linear boundary $w^\top x + b = 0$. The log-odds are linear: increasing $x_j$ by one unit adds $w_j$ to $\log\frac{p}{1-p}$.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X_train, y_train)
model.predict_proba(X_test)[:, 1]     # probability of model.classes_[1]
model.score(X_test, y_test)           # accuracy
```

## Loss

The model minimizes the log loss (binary cross-entropy) with an L2 penalty by default:

$$
\min_{w,b}\ \frac{1}{2}\lVert w\rVert_2^2 - C\sum_{i=1}^{n}\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right]
$$

`C` is the inverse of the regularization strength. The intercept is not penalized.

## Parameters

| Parameter | Effect |
| --- | --- |
| `C` | Small: strong regularization, simpler boundary; large: weak regularization |
| `l1_ratio` | `0.0` (default): L2; `1.0`: L1, sparse coefficients; in between: Elastic Net |
| `solver` | `"lbfgs"` (default), `"liblinear"` for small binary problems, `"saga"` for large data and L1 |
| `max_iter` | 100 by default; after a `ConvergenceWarning`, scale the features, then increase it |
| `class_weight="balanced"` | Reweights the classes, raises the recall of the minority class |

`C=np.inf` removes the penalty. Since scikit-learn 1.8, `l1_ratio` replaces the deprecated `penalty` argument: older code writes `penalty="l1"` instead of `l1_ratio=1.0`.

## Scaling

The solver is gradient-based: standardized features converge faster, and the penalty treats every feature the same way. Scaling does not make the boundary nonlinear; polynomial or spline features do.

## Outputs

- `predict_proba`: class probabilities. A good ranking does not guarantee calibrated probabilities.
- `decision_function`: the linear score $z$.
- `coef_` and `intercept_`: shape `(1, n_features)` for a binary problem; `model[-1].coef_.ravel()` to plot them from a pipeline.
- Multiclass problems use the multinomial (softmax) loss. For one-vs-rest, wrap the model in `OneVsRestClassifier`.

## Decision boundary with two features

```python
from sklearn.inspection import DecisionBoundaryDisplay

DecisionBoundaryDisplay.from_estimator(model, X_test, response_method="predict_proba", alpha=0.5)
```

`response_method="predict"` shows the class regions, `"predict_proba"` the probability surface.
