# Encoding Categorical Features

Most models need numbers, so categorical strings are encoded. Fit the encoder on the training set, inside a pipeline.

## OneHotEncoder

One binary column per category, with no order between the categories.

```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoded = encoder.fit_transform(df[["workclass", "education"]])
encoder.get_feature_names_out()      # workclass_Private, workclass_Self-emp, ...
```

| Parameter | Effect |
| --- | --- |
| `handle_unknown="ignore"` | A category unseen during `fit` is encoded as all zeros instead of raising an error |
| `min_frequency=10` or `0.01` | Rarer categories are grouped into one "infrequent" column |
| `max_categories=20` | At most 20 output columns per feature |
| `handle_unknown="infrequent_if_exist"` | Unseen categories go to the infrequent column |
| `drop="if_binary"` | A single column for binary features; `drop="first"` removes one column per feature, for unregularized linear models |
| `sparse_output=False` | Dense array instead of a sparse matrix |

## OrdinalEncoder

One integer per category: compact, but it creates an order.

```python
from sklearn.preprocessing import OrdinalEncoder

encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

education_order = ["Preschool", "HS-grad", "Bachelors", "Masters", "Doctorate"]
ordered_encoder = OrdinalEncoder(categories=[education_order])   # one list per encoded column
```

By default, categories are sorted alphabetically (`encoder.categories_`). `unknown_value` must not be the code of a known category; `np.nan` is also allowed.

A linear model reads the codes as distances: category 2 would have twice the effect of category 1. Trees only use thresholds and can isolate any category with several splits, so ordinal encoding suits them.

## TargetEncoder

Replaces each category with a smoothed mean of the target for that category. Made for high-cardinality features such as postal codes or product IDs.

```python
from sklearn.preprocessing import TargetEncoder

encoder = TargetEncoder(target_type="binary")
```

`fit_transform` uses internal cross-fitting, so a row is never encoded with its own target. Keep it in a pipeline evaluated with cross-validation.

## Which encoder

| Situation | Encoder |
| --- | --- |
| Linear models, SVM, k-NN, nominal categories | `OneHotEncoder(handle_unknown="ignore")` |
| Trees and forests | `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` |
| Ordered categories (low, medium, high) | `OrdinalEncoder(categories=[...])` with the real order |
| Many categories | `TargetEncoder`, or `OneHotEncoder` with `min_frequency` |
| `HistGradientBoosting`, CatBoost | Native categorical support |

## Unknown categories

A category absent from the training data, or from a training fold, raises an error by default (`handle_unknown="error"`). Set `handle_unknown` in every pipeline used on new data, and watch how often unknown categories appear: a sudden increase signals a change in the data source.
