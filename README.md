# SKLIT

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange.svg)](https://scikit-learn.org/stable/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

My machine learning wiki, built around scikit-learn: from loading a dataset to tuning a model. One notion per page, short explanations and code that runs.

- Interactive mind map: [t70n.github.io/SKLIT](https://t70n.github.io/SKLIT/)
- On my blogfolio, with the latest updates: [t70n.github.io/blogfolio/machine_learning](https://t70n.github.io/blogfolio/machine_learning/)
- Course I followed and highly recommend: [Machine learning in Python with scikit-learn](https://www.fun-mooc.fr/en/courses/machine-learning-python-scikit-learn/) (Inria MOOC)

## Map

<div class="markmap" markdown="0">

- SKLIT
  - [1. Machine Learning Basics](01-ML-Basics/README.md)
    - [Machine Learning Concepts](01-ML-Basics/Machine-Learning-Concepts.md)
    - [Train/Test Split](01-ML-Basics/Train-Test-Split.md)
    - [Overfitting vs Underfitting](01-ML-Basics/Overfitting-vs-Underfitting.md)
    - [Data Leakage](01-ML-Basics/Data-Leakage.md)
  - [2. Python Tools](02-Python-Tools/README.md)
    - [NumPy](02-Python-Tools/NumPy.md)
    - [Pandas Basics](02-Python-Tools/Pandas-Basics.md)
    - [Pandas GroupBy, Merge, Reshape](02-Python-Tools/Pandas-GroupBy-Merge-Reshape.md)
    - [Matplotlib](02-Python-Tools/Matplotlib.md)
    - [Seaborn](02-Python-Tools/Seaborn.md)
  - [3. Data Cleaning and EDA](03-EDA/README.md)
    - [EDA Workflow](03-EDA/EDA-Workflow.md)
    - [Data Quality Checks](03-EDA/Data-Quality-Checks.md)
    - [Missing Values](03-EDA/Missing-Values.md)
    - [MICE and Iterative Imputation](03-EDA/MICE-and-Iterative-Imputation.md)
    - [Outlier Detection](03-EDA/Outlier-Detection.md)
    - [Correlation and Distributions](03-EDA/Correlation-and-Distributions.md)
  - [4. Preprocessing](04-Preprocessing/README.md)
    - [Scaling](04-Preprocessing/Scaling.md)
    - [Encoding Categorical Features](04-Preprocessing/Encoding-Categorical-Features.md)
    - [ColumnTransformer](04-Preprocessing/ColumnTransformer.md)
    - [Pipeline](04-Preprocessing/Pipeline.md)
  - [5. Feature Engineering](05-Feature-Engineering/README.md)
    - [Creating Features](05-Feature-Engineering/Creating-Features.md)
    - Nonlinear expansions
      - [PolynomialFeatures](05-Feature-Engineering/Polynomial-Features.md)
      - [KBinsDiscretizer](05-Feature-Engineering/KBinsDiscretizer.md)
      - [SplineTransformer](05-Feature-Engineering/SplineTransformer.md)
      - [Nystroem](05-Feature-Engineering/Nystroem-Kernel-Approximation.md)
    - Selection and reduction
      - [Feature Selection](05-Feature-Engineering/Feature-Selection.md)
      - [PCA](05-Feature-Engineering/Principal-Component-Analysis.md)
      - [CCA](05-Feature-Engineering/Canonical-Correlation-Analysis.md)
  - [6. Models](06-Models/README.md)
    - [Dummy Models](06-Models/Dummy-Models.md)
    - Linear models
      - [Linear Regression](06-Models/Linear-Regression.md)
      - [Logistic Regression](06-Models/Logistic-Regression.md)
    - [k-Nearest Neighbors](06-Models/K-Nearest-Neighbors.md)
    - [Support Vector Machines](06-Models/Support-Vector-Machines.md)
    - [Decision Trees](06-Models/Decision-Trees.md)
    - Ensembles
      - [Ensemble Methods](06-Models/Ensemble-Methods.md)
      - [Random Forest](06-Models/Random-Forest.md)
      - [AdaBoost](06-Models/AdaBoost.md)
      - [Gradient Boosting](06-Models/Gradient-Boosting.md)
      - [Histogram Gradient Boosting](06-Models/Histogram-Gradient-Boosting.md)
      - [XGBoost](06-Models/XGBoost.md)
      - [CatBoost](06-Models/CatBoost.md)
  - [7. Model Evaluation](07-Model-Evaluation/README.md)
    - [Metrics and Scoring](07-Model-Evaluation/Metrics-and-Scoring.md)
    - [Classification Metrics](07-Model-Evaluation/Classification-Metrics.md)
    - [Regression Metrics](07-Model-Evaluation/Regression-Metrics.md)
    - [Cross-Validation](07-Model-Evaluation/Cross-Validation.md)
    - [Learning and Validation Curves](07-Model-Evaluation/Learning-and-Validation-Curves.md)
  - [8. Hyperparameter Tuning](08-Hyperparameter-Tuning/README.md)
    - [Grid and Randomized Search](08-Hyperparameter-Tuning/Grid-and-Randomized-Search.md)
    - [Nested Cross-Validation](08-Hyperparameter-Tuning/Nested-Cross-Validation.md)
    - [Boosting Hyperparameters](08-Hyperparameter-Tuning/Boosting-Hyperparameter-Tuning.md)
    - [Parallel Coordinates Plot](08-Hyperparameter-Tuning/Parallel-Coordinates-Visualization.md)
  - [9. Recipes](09-Recipes/README.md)
    - [Pipeline Templates](09-Recipes/Pipeline-Templates.md)
    - Classification
      - [Dummy Classifier Baselines](09-Recipes/Dummy-Classifier-Baselines.md)
      - [Blood Transfusion Metrics](09-Recipes/Blood-Transfusion-Classification-Metrics.md)
      - [Adult Census Classification](09-Recipes/Adult-Census-Classification.md)
      - [Logistic Regression Boundaries](09-Recipes/Logistic-Regression-Decision-Boundaries.md)
    - Regression
      - [Regression Error Analysis](09-Recipes/Regression-Error-Analysis-and-Target-Transformation.md)
      - [Ames Housing: Linear vs Tree](09-Recipes/Ames-Housing-Linear-vs-Tree.md)
      - [Ridge Regularization](09-Recipes/Ridge-Regularization-and-Stability.md)
      - [Nonlinear Feature Engineering](09-Recipes/Nonlinear-Feature-Engineering-Comparison.md)
    - Trees and ensembles
      - [Decision Tree Interpretation](09-Recipes/Decision-Tree-Interpretation-and-Tuning.md)
      - [Bootstrap and Bagging by Hand](09-Recipes/Synthetic-Regression-and-Bootstrap.md)
      - [Penguins Random Forest](09-Recipes/Penguins-Random-Forest-Regression.md)
      - [Boosting with Sample Weights](09-Recipes/Boosting-with-Sample-Weights.md)
      - [California Housing Boosting](09-Recipes/California-Housing-Boosting.md)
    - Validation
      - [Digits Group-Aware CV](09-Recipes/Digits-Group-Aware-Cross-Validation.md)
      - [Nested CV with SVC](09-Recipes/Nested-Cross-Validation-with-SVC.md)
  - [10. Kaggle](10-Kaggle/README.md)
  - [11. Glossary](11-Glossary/README.md)

</div>

## Setup

```bash
pip install scikit-learn pandas numpy scipy matplotlib seaborn
```

Optional: `xgboost`, `catboost` and `plotly`. The code follows scikit-learn 1.9, pandas 3 and Matplotlib 3.11.

## Datasets

| Dataset | Used in | Source |
| --- | --- | --- |
| Adult Census (`adult-census.csv`, `adult-census-numeric-all.csv`) | Classification recipes | Course datasets |
| Ames housing (`house_prices.csv`, `ames_housing_no_missing.csv`) | Regression recipes | Course datasets |
| Blood transfusion (`blood_transfusion.csv`) | Classification metrics | Course datasets |
| Penguins (`penguins_classification.csv`, `penguins_regression.csv`) | Tree and ensemble recipes | Course datasets |
| Digits, breast cancer, diabetes, iris | Examples and recipes | Shipped with scikit-learn |
| California housing | Boosting recipe | Downloaded by `fetch_california_housing` |

The course datasets are in the [`datasets` folder of the MOOC repository](https://github.com/INRIA/scikit-learn-mooc/tree/main/datasets). The code reads them from `../datasets/`, relative to the notebook: adapt the path if needed.

## License

MIT, see [LICENSE](LICENSE). The notes were written while following the Inria MOOC [Machine learning in Python with scikit-learn](https://inria.github.io/scikit-learn-mooc/); some explanations and examples are adapted from its material, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The datasets belong to their authors.
