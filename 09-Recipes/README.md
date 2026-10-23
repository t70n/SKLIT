# Recipes

Complete workflows on real datasets. The course datasets are read from `../datasets/`; the other datasets ship with scikit-learn.

| Recipe | Task | Dataset | Concepts |
| --- | --- | --- | --- |
| [Pipeline Templates](Pipeline-Templates.md) | Both | Any mixed table | ColumnTransformer, imputation, baseline check |
| [Dummy Classifier Baselines](Dummy-Classifier-Baselines.md) | Classification | Adult Census (numerical) | Dummy strategies, accuracy against balanced accuracy |
| [Blood Transfusion Metrics](Blood-Transfusion-Classification-Metrics.md) | Classification | Blood transfusion | Confusion matrix, precision, recall, ROC and PR curves, string labels |
| [Adult Census Classification](Adult-Census-Classification.md) | Classification | Adult Census | Mixed preprocessing, coefficients, interactions |
| [Logistic Regression Boundaries](Logistic-Regression-Decision-Boundaries.md) | Classification | Penguins | Effect of `C` on the probability surface |
| [Regression Error Analysis](Regression-Error-Analysis-and-Target-Transformation.md) | Regression | Ames housing | MAE, MAPE, residual plots, target transformation |
| [Ames Housing: Linear vs Tree](Ames-Housing-Linear-vs-Tree.md) | Regression | Ames housing | Paired comparison, nested tuning, ordinal encoding |
| [Ridge Regularization](Ridge-Regularization-and-Stability.md) | Regression | Ames housing | RidgeCV, polynomial features, coefficient stability |
| [Nonlinear Feature Engineering](Nonlinear-Feature-Engineering-Comparison.md) | Regression | Ames housing | Splines, Nystroem, shared folds |
| [Decision Tree Interpretation](Decision-Tree-Interpretation-and-Tuning.md) | Both | Penguins | Decision regions, tree plot, leaf probabilities, extrapolation, tuning |
| [Bootstrap and Bagging by Hand](Synthetic-Regression-and-Bootstrap.md) | Regression | Synthetic | Bootstrap samples, averaged trees, BaggingRegressor |
| [Penguins Random Forest](Penguins-Random-Forest-Regression.md) | Regression | Penguins | Individual trees against the forest average |
| [Boosting with Sample Weights](Boosting-with-Sample-Weights.md) | Classification | Penguins | Reweighted mistakes, AdaBoost rounds |
| [California Housing Boosting](California-Housing-Boosting.md) | Regression | California housing | Boosting against a forest, early stopping, nested tuning |
| [Digits Group-Aware CV](Digits-Group-Aware-Cross-Validation.md) | Classification | Digits | Shuffling bias, groups, GroupKFold |
| [Nested CV with SVC](Nested-Cross-Validation-with-SVC.md) | Classification | Breast cancer | Optimism of `best_score_`, nested estimate |
