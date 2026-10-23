# Parallel Coordinates Plot

Shows many hyperparameter configurations at once: one vertical axis per parameter and one for the score, one line per candidate. Good configurations appear as a bundle of lines with the same color. The plot is made with `plotly` (`pip install plotly`), and the axes can be filtered interactively.

`search` below is a fitted `RandomizedSearchCV` over a `HistGradientBoostingClassifier`.

```python
import numpy as np
import pandas as pd
import plotly.express as px


def shorten_param(name):
    """param_classifier__learning_rate -> learning_rate"""
    return name.rsplit("__", 1)[-1].removeprefix("param_")


cv_results = pd.DataFrame(search.cv_results_).rename(columns=shorten_param)
columns = ["learning_rate", "max_leaf_nodes", "min_samples_leaf", "l2_regularization", "mean_test_score"]

fig = px.parallel_coordinates(
    cv_results[columns].astype(float).apply({
        "learning_rate": np.log10,
        "max_leaf_nodes": np.log2,
        "min_samples_leaf": np.log10,
        "l2_regularization": np.log10,
        "mean_test_score": lambda x: x,
    }),
    color="mean_test_score",
    color_continuous_scale=px.colors.sequential.Viridis,
)
fig.show()
```

- Parameters spanning several orders of magnitude are plotted on a log scale, so a few large values do not flatten the axis.
- Keep only the parameter columns and the score.
- The same code works with `GridSearchCV` results; with a small grid, the plot has few lines.

## Reading

- The best lines gather in one region of an axis: good range for that parameter.
- A parameter whose axis shows every color everywhere has little effect.
- Select a range of the score axis to highlight the best configurations.
