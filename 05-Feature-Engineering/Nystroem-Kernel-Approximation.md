# Nystroem Kernel Approximation

Builds an approximate kernel feature map from a sample of training points, so that a linear model behaves like a kernel model (RBF, polynomial) at a controlled cost.

$$
K(x, z) = \langle \phi(x), \phi(z) \rangle \approx \tilde{\phi}(x)^\top \tilde{\phi}(z)
$$

An exact kernel method needs the $n \times n$ matrix of similarities between all the samples. Nystroem uses `n_components` sampled points to build $\tilde{\phi}$ with `n_components` columns.

```python
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(
    StandardScaler(),
    Nystroem(kernel="rbf", gamma=0.1, n_components=300, random_state=0),
    Ridge(alpha=1.0),
)
```

| Parameter | Effect |
| --- | --- |
| `kernel` | `"rbf"`, `"poly"`, `"sigmoid"`, `"chi2"`, ... |
| `n_components` | Number of features: better approximation, more memory and time |
| `gamma` | Locality of the RBF kernel |
| `degree`, `coef0` | Shape of the polynomial kernel |
| `random_state` | Choice of the sampled points |

## Nystroem or PolynomialFeatures

- `PolynomialFeatures`: explicit and interpretable terms; the size grows combinatorially.
- `Nystroem`: fixed size, depends on the data, not interpretable; works with RBF kernels.

A better approximation does not guarantee a better test score: tune `n_components` and the kernel parameters with cross-validation.
