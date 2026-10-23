# Support Vector Machines

SVMs fit maximum-margin models. `SVC` separates the classes with the widest possible margin; `SVR` fits a function inside a tube of width $\epsilon$. Kernels make both nonlinear.

## SVC

For labels $y_i \in \lbrace -1, +1 \rbrace$, the soft-margin SVM solves:

$$
\min_{w,b,\xi}\ \frac{1}{2}\lVert w\rVert^2 + C\sum_i \xi_i
\quad\text{subject to}\quad y_i(w^\top x_i + b) \geq 1 - \xi_i,\quad \xi_i \geq 0
$$

The margin width is $2/\lVert w\rVert$. The slack variables $\xi_i$ allow margin violations, penalized by `C`. The samples on or inside the margin are the support vectors: only they define the boundary.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
model.fit(X_train, y_train)
model.score(X_test, y_test)
```

## SVR

Errors smaller than $\epsilon$ cost nothing (epsilon-insensitive loss):

$$
L_\epsilon(y, f(x)) = \max\bigl(0, \lvert y - f(x)\rvert - \epsilon\bigr)
\qquad
\min_{w,b}\ \frac{1}{2}\lVert w\rVert^2 + C\sum_i L_\epsilon\bigl(y_i, f(x_i)\bigr)
$$

```python
from sklearn.svm import SVR

regressor = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10, epsilon=0.1))
```

The samples outside the tube are the support vectors. A larger `epsilon` ignores more small errors and gives a smoother function. Set it in the unit of the target.

## Kernels

With a kernel, the model is linear in an implicit feature space:

$$
f(x) = \sum_{i \in SV} \alpha_i K(x_i, x) + b
\qquad
K_{rbf}(x, z) = \exp\left(-\gamma \lVert x - z\rVert^2\right)
$$

| `kernel` | Use |
| --- | --- |
| `"rbf"` (default) | Smooth nonlinear boundary |
| `"linear"` | Many features, linear relation (`LinearSVC` and `LinearSVR` are faster) |
| `"poly"` | Polynomial interactions, shaped by `degree` and `coef0` |
| `"sigmoid"` | Rarely used |

## Parameters

| Parameter | Large value | Small value |
| --- | --- | --- |
| `C` | Few violations allowed: complex boundary, overfitting | Wide margin: simpler model, underfitting |
| `gamma` (RBF) | Short-range influence: irregular boundary, overfitting | Long-range influence: smooth boundary, underfitting |
| `epsilon` (SVR) | Wide tube: fewer support vectors, underfitting | Narrow tube: closer fit |

`C` and `gamma` interact: tune them together on logarithmic grids such as `np.logspace(-3, 3, 7)`. `gamma="scale"` uses $1/(n_{features}\cdot\operatorname{Var}(X))$.

## Probabilities

`SVC(probability=True)` is deprecated since scikit-learn 1.9. Calibrate the classifier instead:

```python
from sklearn.calibration import CalibratedClassifierCV

model = make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(), ensemble=False))
model.fit(X_train, y_train)
model.predict_proba(X_test)
```

`decision_function` gives the signed distance to the boundary.

## Notes

- Always scale: kernels depend on distances.
- Encode categorical features first: SVMs have no native support.
- Multiclass `SVC` combines binary classifiers (one-vs-one).
- Training time grows between quadratically and cubically with the number of samples. For large datasets, use `LinearSVC`, `SGDClassifier`, or `Nystroem` followed by a linear model.
