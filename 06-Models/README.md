# Models

| Page | Task | Content |
| --- | --- | --- |
| [Dummy Models](Dummy-Models.md) | Both | Baselines that ignore the features |
| [Linear Regression](Linear-Regression.md) | Regression | Least squares, Ridge, Lasso, Elastic Net |
| [Logistic Regression](Logistic-Regression.md) | Classification | Sigmoid of a linear score, regularization `C` |
| [k-Nearest Neighbors](K-Nearest-Neighbors.md) | Both | Vote or mean of the closest samples |
| [Support Vector Machines](Support-Vector-Machines.md) | Both | Maximum margin, kernels, SVC and SVR |
| [Decision Trees](Decision-Trees.md) | Both | Threshold splits, impurity, depth |
| [Ensemble Methods](Ensemble-Methods.md) | Both | Bagging, boosting, voting, stacking |
| [Random Forest](Random-Forest.md) | Both | Bagged trees with random features |
| [AdaBoost](AdaBoost.md) | Both | Reweighting of misclassified samples |
| [Gradient Boosting](Gradient-Boosting.md) | Both | Trees fitted to the residuals |
| [Histogram Gradient Boosting](Histogram-Gradient-Boosting.md) | Both | Fast boosting, native missing values and categories |
| [XGBoost](XGBoost.md) | Both | Regularized second-order boosting |
| [CatBoost](CatBoost.md) | Both | Boosting with native categorical features |

## Which model

| Model | Scaling | Categorical features | Missing values | Interpretability | Typical use |
| --- | --- | --- | --- | --- | --- |
| Dummy | No | - | - | - | Baseline to beat |
| Linear or logistic regression | Yes, with regularization | One-hot | Impute | High | Fast, transparent baseline |
| k-NN | Yes | One-hot | Impute | Medium | Small datasets, local structure |
| SVM | Yes | One-hot | Impute | Low with kernels | Small and medium datasets, nonlinear boundaries |
| Decision tree | No | Ordinal | Native (1.3+) | High when shallow | Readable rules |
| Random forest | No | Ordinal | Native (1.4+) | Medium | Robust tabular baseline |
| Gradient boosting | No | Ordinal | Impute | Medium | Small and medium tabular data |
| Histogram gradient boosting | No | Native | Native | Medium | Default for tabular data |
| XGBoost, CatBoost | No | Native | Native | Medium | High-performance tabular models |

## Approach

1. Dummy baseline.
2. Simple model in a pipeline: linear or logistic regression.
3. Same cross-validation splits for every model.
4. Better features, or trees and boosting.
5. Hyperparameter tuning last.
