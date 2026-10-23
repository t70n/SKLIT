# Preprocessing

| Page | Content |
| --- | --- |
| [Scaling](Scaling.md) | StandardScaler, MinMaxScaler, RobustScaler, when scaling matters |
| [Encoding Categorical Features](Encoding-Categorical-Features.md) | One-hot, ordinal and target encoding, unknown categories |
| [ColumnTransformer](ColumnTransformer.md) | Different preprocessing for each group of columns |
| [Pipeline](Pipeline.md) | Preprocessing and model in one estimator, without leakage |

## Problem and tool

| Problem | Tool |
| --- | --- |
| Features on different scales | `StandardScaler`, `MinMaxScaler`, `RobustScaler` |
| Categorical strings | `OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder` |
| Categories unseen during training | `handle_unknown` of the encoders |
| Missing values | `SimpleImputer`, `KNNImputer`, `IterativeImputer` |
| Different processing per column type | `ColumnTransformer` |
| Preprocessing and model together | `Pipeline`, `make_pipeline` |
| Skewed features | `np.log1p`, `PowerTransformer`, `QuantileTransformer` |
| Skewed target | `TransformedTargetRegressor` |
| Nonlinear relations for a linear model | `PolynomialFeatures`, `SplineTransformer`, `KBinsDiscretizer` |

Every transformer learns its statistics with `fit` on the training data and applies them with `transform`.
