# PolynomialFeatures

Adds powers and products of the features, so that a linear model can fit curves and interactions. The model stays linear in its coefficients.

$$
[x_1, x_2] \xrightarrow{\text{degree } 2} [x_1, x_2, x_1^2, x_1x_2, x_2^2]
$$

```python
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    StandardScaler(),
    Ridge(alpha=1.0),
)
```

| Parameter | Effect |
| --- | --- |
| `degree` | Maximum degree: higher means more flexible and more overfitting |
| `interaction_only=True` | Only products of different features ($x_1x_2$), no powers ($x_1^2$) |
| `include_bias=False` | No column of ones: the linear model already fits an intercept |

## Number of features

With $p$ features and degree $d$, the expansion has $\binom{p+d}{d}$ columns, bias included: 10 features at degree 3 give 286 columns. The generated columns are strongly correlated and have very different scales, so scale them and use regularization (`Ridge`, `RidgeCV`).

## When to use

- A smooth curve or a few interactions are expected.
- The model must stay simple and interpretable.

Splines are better for local flexibility, trees for irregular relations, `Nystroem` when the expansion would be too large. Polynomials can explode outside the training range.
