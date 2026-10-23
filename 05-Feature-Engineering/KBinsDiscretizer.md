# KBinsDiscretizer

Cuts each numerical feature into intervals (bins). With one-hot encoding, a linear model learns one weight per interval: a piecewise-constant effect instead of a single slope.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer

model = make_pipeline(
    KBinsDiscretizer(n_bins=5, encode="onehot", strategy="quantile"),
    LogisticRegression(max_iter=1000),
)
```

| Parameter | Values |
| --- | --- |
| `n_bins` | Number of intervals per feature |
| `encode` | `"onehot"` (sparse), `"onehot-dense"`, `"ordinal"` (one integer per bin) |
| `strategy` | `"quantile"`: same number of samples per bin; `"uniform"`: same width; `"kmeans"`: 1D clusters |

`"ordinal"` creates an artificial distance between the bins: prefer one-hot for linear models.

## Limits

- Predictions jump at the bin edges, and information within a bin is lost.
- Each feature is binned independently: no interaction between features, so an XOR pattern stays unsolvable.
- Too many bins overfit, too few underfit.
