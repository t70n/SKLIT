# NumPy

NumPy provides the `ndarray`: a fast n-dimensional array in which every element has the same type. scikit-learn works on NumPy arrays: `X` is 2D, `y` is 1D.

```python
import numpy as np
```

## Create arrays

```python
a = np.array([1, 2, 3])               # 1D, from a list
M = np.array([[1, 2, 3], [4, 5, 6]])  # 2D: 2 rows, 3 columns
np.zeros((2, 3))                      # also np.ones((2, 3)) and np.full((2, 3), 7)
np.eye(3)                             # identity matrix
np.arange(0, 10, 2)                   # [0 2 4 6 8], end excluded
np.linspace(0, 1, 5)                  # 5 evenly spaced values, end included
np.logspace(-3, 2, 6)                 # 0.001 to 100 on a log scale (hyperparameter grids)
```

## Inspect

```python
M.shape            # (2, 3)
M.ndim             # 2
M.size             # 6
M.dtype            # int64
M.astype(float)    # convert the type
```

## Index and slice

```python
a[0], a[-1]        # first and last element
a[1:3]             # elements 1 and 2 (end excluded)
M[0, 2]            # row 0, column 2
M[:, 0]            # first column, 1D
M[:, [0]]          # first column, kept 2D
M[1:, :2]          # rows from 1, first two columns
a[a > 1]           # boolean mask
a[[0, 2]]          # list of positions
```

A slice is a view: modifying it modifies the original array. Use `.copy()` for an independent array.

## Reshape and combine

```python
a.reshape(-1, 1)          # column vector (n, 1): a single feature for scikit-learn
M.reshape(3, 2)
M.ravel()                 # flatten to 1D
M.T                       # transpose
np.concatenate([a, a])    # join 1D arrays
np.vstack([M, M])         # stack rows
np.hstack([M, M])         # stack columns
np.column_stack([a, a])   # 1D arrays as columns
```

## Element-wise operations and broadcasting

Operations apply to every element, without a Python loop:

```python
a + 1, a * 2, a ** 2
a + a, a * a
np.sqrt(a), np.exp(a), np.log(a), np.log1p(a), np.abs(a)
M @ M.T                   # matrix product
```

Broadcasting stretches arrays of compatible shapes. A `(2, 3)` matrix and a `(3,)` vector combine row by row:

```python
M - M.mean(axis=0)                     # center each column
(M - M.mean(axis=0)) / M.std(axis=0)   # standardize each column
```

## Aggregate

```python
a.sum(), a.mean(), a.std(), a.min(), a.max()
M.mean(axis=0)            # one value per column
M.mean(axis=1)            # one value per row
np.median(a), np.percentile(a, [25, 75]), np.quantile(a, 0.9)
a.argmin(), a.argmax()    # position of the minimum and of the maximum
np.cumsum(a)
values, counts = np.unique(np.array([1, 1, 2]), return_counts=True)
```

`axis=0` works down the rows (one result per column); `axis=1` works across the columns (one result per row).

## Conditions

```python
np.where(a > 1, a, 0)     # element-wise if/else
np.clip(a, 0, 2)          # bound the values
np.any(a > 2), np.all(a > 0)
np.flatnonzero(a > 1)     # positions where the condition is true
```

## Missing values

`np.nan` is a float: an integer array cannot contain it, and any operation with `nan` returns `nan`.

```python
x = np.array([1.0, np.nan, 3.0])
np.isnan(x).sum()          # 1
np.mean(x)                 # nan
np.nanmean(x)              # 2.0, also np.nanmedian and np.nanstd
x[~np.isnan(x)]            # drop the missing values
```

`x == np.nan` is always `False`: use `np.isnan`.

## Random numbers

```python
rng = np.random.default_rng(42)            # seeded generator: reproducible results
rng.random(3)                              # uniform in [0, 1)
rng.normal(loc=0, scale=1, size=(100, 2))
rng.integers(0, 10, size=5)                # integers from 0 to 9
rng.choice(a, size=2, replace=False)
rng.permutation(5)                         # shuffled positions
```

## Linear algebra

```python
A = np.array([[2.0, 1.0], [1.0, 3.0]])
v = np.array([1.0, 2.0])
np.linalg.solve(A, v)      # solve A x = v (more stable than computing the inverse)
np.linalg.inv(A), np.linalg.det(A)
eigenvalues, eigenvectors = np.linalg.eig(A)
np.linalg.norm(v)          # Euclidean norm
```

## NumPy and pandas

```python
X = df.to_numpy()                          # DataFrame to array
df = pd.DataFrame(X, columns=["a", "b"])   # array to DataFrame
```

## Pitfalls

- Shape `(n,)` is not `(n, 1)`: scikit-learn expects a 2D `X`, so use `reshape(-1, 1)` for a single feature.
- Compare floats with `np.isclose` or `np.allclose`, not `==`.
- `/` always returns floats; `//` is the integer division.
