# SplineTransformer

Represents each numerical feature with B-spline basis functions: smooth polynomial pieces joined at knots. A linear model on these columns fits a smooth curve for each feature.

$$
f(x)=\sum_{j=1}^{m} w_j B_j(x)
$$

Each $B_j$ is non-zero on a local interval only, so the curve is flexible locally without a high-degree global polynomial.

```python
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

model = make_pipeline(
    SplineTransformer(n_knots=6, degree=3),
    Ridge(alpha=1.0),
)
```

| Parameter | Effect |
| --- | --- |
| `n_knots` | More knots, more flexibility |
| `degree` | Degree of each piece, usually 3 (cubic) |
| `knots` | `"uniform"`, `"quantile"` (more knots where the data is dense), or an array of positions |
| `extrapolation` | Behavior outside the training range: `"constant"`, `"linear"`, `"continue"`, `"periodic"` |

## Limits

- Splines act on each feature separately: no interactions, so an XOR pattern stays unsolvable. Add `PolynomialFeatures` or `Nystroem` after them, or use trees.
- Too many knots overfit, too few underfit.
- The coefficients of the basis functions are hard to interpret one by one.
