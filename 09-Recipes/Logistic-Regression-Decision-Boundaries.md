# Logistic Regression Decision Boundaries

Effect of the regularization `C` on the probability surface and on the 0.5 decision boundary of a logistic regression, with two features.

Dataset: `penguins_classification.csv`, Adelie against Chinstrap, with the culmen length and depth.

```python
import pandas as pd
from sklearn.model_selection import train_test_split

penguins = pd.read_csv("../datasets/penguins_classification.csv")
penguins = penguins.set_index("Species").loc[["Adelie", "Chinstrap"]].reset_index()
culmen_columns = ["Culmen Length (mm)", "Culmen Depth (mm)"]

penguins_train, penguins_test = train_test_split(penguins, random_state=0)
data_train, target_train = penguins_train[culmen_columns], penguins_train["Species"]
data_test, target_test = penguins_test[culmen_columns], penguins_test["Species"]
```

## Plot the boundary for several values of C

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

for C in [0.01, 0.1, 1, 10]:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C))
    model.fit(data_train, target_train)

    display = DecisionBoundaryDisplay.from_estimator(
        model, data_train, response_method="predict_proba",
        plot_method="pcolormesh", cmap="RdBu_r", alpha=0.8, vmin=0, vmax=1,
    )
    DecisionBoundaryDisplay.from_estimator(
        model, data_train, response_method="predict_proba",
        plot_method="contour", levels=[0.5], colors="black", linestyles="--", ax=display.ax_,
    )
    sns.scatterplot(
        data=penguins_test, x=culmen_columns[0], y=culmen_columns[1],
        hue="Species", palette=["tab:blue", "tab:red"], ax=display.ax_,
    )
    display.ax_.set_title(f"C={C}, test accuracy={model.score(data_test, target_test):.2f}")
    plt.show()
```

The background is the probability of the second class (`Chinstrap`); with `vmin=0` and `vmax=1`, the white zone is 0.5. The dashed line is the decision boundary.

## Interpretation

- Small `C`: strong regularization, small coefficients, wide uncertain zone around the boundary.
- Large `C`: weak regularization, steep probabilities, and the boundary follows the training points more closely.
- The boundary stays a straight line for every `C`: only feature engineering makes it curved.
- The culmen length separates the two species; the depth helps little.

## Choose C by cross-validation

```python
import numpy as np
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    make_pipeline(StandardScaler(), LogisticRegression()),
    param_grid={"logisticregression__C": np.logspace(-3, 2, 11)},
    cv=5,
)
search.fit(data_train, target_train)
print(search.best_params_, f"{search.score(data_test, target_test):.3f}")
```

Never choose `C` from the test set: the test set gives one final estimate.
