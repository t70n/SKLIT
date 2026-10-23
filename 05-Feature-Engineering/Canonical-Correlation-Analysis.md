# Canonical Correlation Analysis (CCA)

CCA finds linear combinations of two sets of variables measured on the same samples (two views) that are maximally correlated. Examples: text and metadata of articles, images and captions, two sensor systems.

PCA summarizes one matrix; CCA finds what two matrices share.

## Mathematics

For centered views $X \in \mathbb{R}^{n \times p}$ and $Y \in \mathbb{R}^{n \times q}$:

$$
(a_1, b_1)=\arg\max_{a,b}\operatorname{corr}(Xa, Yb)
\quad\text{subject to}\quad a^\top\Sigma_{XX}a=1,\; b^\top\Sigma_{YY}b=1
$$

The next pairs maximize the correlation while staying uncorrelated with the previous ones. The canonical correlations are $\operatorname{corr}(Xa_k, Yb_k)$.

## Usage

```python
import numpy as np
from sklearn.cross_decomposition import CCA

cca = CCA(n_components=1, max_iter=1000)
cca.fit(X, Y)
X_c, Y_c = cca.transform(X, Y)
np.corrcoef(X_c[:, 0], Y_c[:, 0])[0, 1]     # first canonical correlation
```

The rows of `X` and `Y` must describe the same samples in the same order. CCA does not concatenate the views: it learns one projection per view.

| Attribute | Content |
| --- | --- |
| `x_weights_`, `y_weights_` | Combinations of the original variables |
| `x_loadings_`, `y_loadings_` | Relation between the variables and the canonical scores |
| `x_scores_`, `y_scores_` | Projected training samples |

The sign of a pair is arbitrary: flipping both vectors keeps the correlation.

## Notes

- Each view is standardized internally (`scale=True` by default).
- With more features than samples, CCA overfits: reduce each view first (PCA) or use a regularized CCA.
- Choose `n_components` on validation data, not on the training correlation.
