# Principal Component Analysis (PCA)

PCA builds new features, the principal components: orthogonal directions of maximal variance. The first component captures the most variance, the second the most remaining variance, and so on. It is used for dimensionality reduction, visualization and decorrelating features.

## Mathematics

For centered data $X$, the covariance matrix is $\Sigma=\frac{1}{n-1}X^\top X$. The components are its eigenvectors:

$$
\Sigma w_k=\lambda_k w_k
\qquad
r_k=\frac{\lambda_k}{\sum_j\lambda_j}
$$

$\lambda_k$ is the variance along component $k$ and $r_k$ its explained-variance ratio. The projected data is $Z=XW_k$, where the columns of $W_k$ are the first $k$ components.

## Usage

```python
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(
    StandardScaler(),
    PCA(n_components=0.95),           # keep 95% of the variance
    LogisticRegression(max_iter=1000),
)
```

Scale first: PCA maximizes variance, so a feature in large units would dominate.

## Choose the number of components

```python
import matplotlib.pyplot as plt

pca = PCA().fit(StandardScaler().fit_transform(X_train))
plt.plot(pca.explained_variance_ratio_.cumsum(), marker="o")
plt.xlabel("Number of components")
plt.ylabel("Cumulative explained variance")
plt.show()
```

Use a fixed number, a variance threshold, or the value that gives the best cross-validation score. High variance is not the same as predictive power: PCA ignores the target.

## Attributes

| Attribute | Content |
| --- | --- |
| `components_` | One row per component: the weights (loadings) of the original features |
| `explained_variance_` | Variance of each component |
| `explained_variance_ratio_` | Share of the total variance |
| `inverse_transform(Z)` | Approximate reconstruction $\hat{X}=ZW_k^\top$ |

## Train and test

```python
pca = make_pipeline(StandardScaler(), PCA(n_components=5))
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)
```

Never refit PCA on the test set. Fitting it on the training and test features together (`np.concatenate([X_train, X_test])`) uses the test distribution: acceptable for a visualization, not for an honest evaluation.

## Limits

- Each component mixes all the features, so it is hard to interpret.
- Only linear directions are found.
- Low-variance directions can carry the useful signal.
