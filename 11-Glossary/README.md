# Glossary

| Term | Definition |
| --- | --- |
| Accuracy | Share of correct predictions. Default score of classifiers; misleading on imbalanced data. |
| Average precision (AP) | Summary of the precision-recall curve; its chance level is the share of positives. |
| Bagging | Models fitted independently on bootstrap samples and averaged; reduces the variance. |
| Balanced accuracy | Mean recall over the classes; $1/K$ for any dummy classifier with $K$ classes. |
| Baseline | Simple reference model, such as a dummy model, that a useful model must beat. |
| Bias | Systematic error of a model too simple for the data; high bias means underfitting. |
| Boosting | Weak models fitted one after the other, each correcting the current ensemble; reduces the bias. |
| Bootstrap sample | Sample of the same size as the data, drawn with replacement. |
| Broadcasting | NumPy rule that stretches arrays of compatible shapes in element-wise operations. |
| Calibration | Agreement between predicted probabilities and observed frequencies. |
| Categorical feature | Feature with a finite set of values: nominal (no order) or ordinal (ordered). |
| Class imbalance | One class much more frequent than the others. |
| Classification | Supervised task with a discrete target. |
| Coefficient of determination ($R^2$) | Share of the target variance explained: 1 is perfect, 0 is as good as the mean. Default score of regressors. |
| ColumnTransformer | Transformer that applies a different transformation to each group of columns. |
| Confusion matrix | Table of true labels against predicted labels: TP, FP, FN, TN for two classes. |
| Cross-validation | Repeated training and testing on different splits, for a more reliable estimate than one split. |
| DataFrame | pandas table: rows with an index, and columns that are Series with one dtype each. |
| Data leakage | Information unavailable at prediction time used during training; makes the evaluation optimistic. |
| Decision threshold | Probability above which a classifier predicts the positive class, 0.5 by default. |
| Dummy model | Model that ignores the features (`DummyClassifier`, `DummyRegressor`); used as a baseline. |
| Early stopping | Stop adding boosting iterations when a validation score stops improving. |
| Encoding | Conversion of categories into numbers: one-hot, ordinal or target encoding. |
| Ensemble | Model combining several models: bagging, boosting, voting, stacking. |
| Estimator | scikit-learn object that learns from data with `fit`. |
| F1-score | Harmonic mean of precision and recall. |
| Feature | Variable describing a sample: a column of `X`. |
| Feature engineering | Creation of new features that make the problem easier for a model. |
| Feature selection | Keeping a subset of the existing features. |
| Generalization | Performance of a model on new data. |
| Grid search | Evaluation of every combination of a set of hyperparameter values. |
| Group | Samples that are not independent (same patient, same writer); they stay on one side of a split. |
| Hyperparameter | Setting chosen before training, such as `C`, `max_depth` or `n_neighbors`. |
| i.i.d. | Independent and identically distributed: the assumption behind standard cross-validation. |
| Imputation | Replacement of missing values by estimated values. |
| Learning curve | Training and test scores against the size of the training set. |
| MAE | Mean absolute error: average absolute difference between predictions and true values. |
| MSE, RMSE | Mean squared error and its square root, in the unit of the target for RMSE. |
| ndarray | NumPy n-dimensional array whose elements all have the same type. |
| Nested cross-validation | Inner loop for tuning, outer loop for an unbiased estimate of the tuned model. |
| One-hot encoding | One binary column per category. |
| Overfitting | Learning the noise of the training set: low training error, high test error. |
| Parameter | Value learned by `fit`, such as a coefficient; fitted attributes end with `_`. |
| Pipeline | Chain of transformers and a final estimator, fitted and used as one estimator. |
| Precision | Share of the predicted positives that are truly positive. |
| Predictor | Estimator with `predict`. |
| Randomized search | Evaluation of a fixed number of hyperparameter combinations drawn from distributions. |
| Recall | Share of the true positives that are found; also called sensitivity or true positive rate. |
| Regression | Supervised task with a continuous target. |
| Regularization | Penalty on the complexity of a model, such as the size of the coefficients, against overfitting. |
| Residual | Difference between the true and the predicted value, $y_i-\hat{y}_i$. |
| ROC curve, ROC-AUC | True positive rate against false positive rate for every threshold, and the area under it; 0.5 is chance. |
| Sample | One row of the dataset. |
| Scaling | Transformation of numerical features to comparable ranges. |
| Scorer | Object or name passed to `scoring`; always maximized, hence the `neg_` prefix for errors. |
| Series | pandas column: one-dimensional array with an index. |
| Specificity | Share of the true negatives correctly rejected; true negative rate. |
| Stratification | Splitting that keeps the class proportions in every part. |
| Target | Quantity to predict: `y`. |
| Test set | Data used once, to evaluate the final model. |
| Training set | Data used to fit the model. |
| Transformer | Estimator with `transform`, used for preprocessing. |
| Underfitting | Model too simple for the data: high training and test errors. |
| Validation curve | Training and test scores against one hyperparameter. |
| Validation set | Data used to compare models and choose hyperparameters, usually replaced by cross-validation. |
| Variance | Sensitivity of a model to the training set; high variance means overfitting. |
| Vectorization | Operation applied to a whole array at once instead of a Python loop. |
