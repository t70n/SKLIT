# ColumnTransformer

Applies a different transformer to each group of columns and concatenates the results side by side.

```python
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

preprocessor = make_column_transformer(
    (StandardScaler(), numerical_columns),
    (OneHotEncoder(handle_unknown="ignore"), categorical_columns),
)
model = make_pipeline(preprocessor, LogisticRegression(max_iter=500))
cv_results = cross_validate(model, X, y, cv=5)
```

## Named version

`make_column_transformer` names the steps after their classes (`standardscaler`, `onehotencoder`). `ColumnTransformer` takes `(name, transformer, columns)` triples:

```python
from sklearn.compose import ColumnTransformer

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical_columns),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
])
```

In a pipeline step named `preprocessor`, a nested parameter is written `preprocessor__cat__min_frequency`.

## Select the columns

- A list of names: `["age", "hours-per-week"]`.
- A selector, evaluated when the transformer is fitted:

```python
from sklearn.compose import make_column_selector

numerical_selector = make_column_selector(dtype_include="number")
categorical_selector = make_column_selector(dtype_exclude="number")
```

- Positions or a boolean mask, for NumPy arrays.

`dtype_include="number"` also selects integer-coded categories: list those explicitly.

## Other columns: `remainder`

Columns that are not listed are dropped (`remainder="drop"`, the default). Keep them unchanged with `remainder="passthrough"`:

```python
from sklearn.preprocessing import OrdinalEncoder

tree_preprocessor = ColumnTransformer(
    [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical_columns)],
    remainder="passthrough",
)
```

This is the usual setup for trees: categorical columns ordinal-encoded, numerical columns unchanged.

## Inspect

```python
preprocessor.fit(X)
preprocessor.get_feature_names_out()        # names such as num__age and cat__workclass_Private
preprocessor.named_transformers_["cat"]     # fitted encoder
```

`verbose_feature_names_out=False` removes the prefixes; `set_output(transform="pandas")` returns a DataFrame when every output is dense.
