# Feature Engineering

| Page | Content |
| --- | --- |
| [Creating Features](Creating-Features.md) | Row-wise transformations, interactions, group and time-window features |
| [PolynomialFeatures](Polynomial-Features.md) | Powers and interactions for linear models |
| [KBinsDiscretizer](KBinsDiscretizer.md) | Binning: piecewise-constant effects |
| [SplineTransformer](SplineTransformer.md) | Smooth local curves |
| [Nystroem](Nystroem-Kernel-Approximation.md) | Approximate kernel features |
| [Feature Selection](Feature-Selection.md) | Filter, wrapper and embedded methods, permutation importance |
| [PCA](Principal-Component-Analysis.md) | Directions of maximal variance |
| [CCA](Canonical-Correlation-Analysis.md) | Shared directions of two data views |

## Nonlinear expansions for linear models

| Transformer | Effect on each feature | Interactions | Shape of the fit |
| --- | --- | --- | --- |
| `PolynomialFeatures` | Powers $x, x^2, \ldots$ | Yes, products | Smooth, global |
| `KBinsDiscretizer` | Interval indicators | No | Piecewise constant |
| `SplineTransformer` | Local polynomial basis | No | Smooth, local |
| `Nystroem` | Approximate kernel map | Yes, through the kernel | Depends on the kernel |

Fit every transformation inside the pipeline, and compare with the raw-feature baseline on the same cross-validation folds.
