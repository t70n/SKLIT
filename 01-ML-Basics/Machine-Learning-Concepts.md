# Machine Learning Concepts

Machine learning learns a rule from data in order to make predictions on new data.

## Data

- `X`: feature matrix of shape `(n_samples, n_features)`, one row per sample and one column per feature.
- `y`: target, one value per sample.

```python
target = adult_census["class"]
data = adult_census.drop(columns="class")
```

## Types of learning

| Type | Target | Goal | Example |
| --- | --- | --- | --- |
| Classification | Discrete labels | Predict a class | Income above 50K or not |
| Regression | Continuous values | Predict a number | House price |
| Unsupervised | None | Find structure | Clustering, dimensionality reduction, anomaly detection |

## Parameters and hyperparameters

- **Parameters** are learned by `fit`: coefficients of a linear model, split thresholds of a tree. Fitted attributes end with `_` (`coef_`, `classes_`) and only exist after `fit`.
- **Hyperparameters** are set before training: `C`, `max_depth`, `n_neighbors`. Read them with `get_params()`, change them with `set_params()`, choose them with cross-validation.

## Estimator API

| Method | Role | Available on |
| --- | --- | --- |
| `fit(X, y)` | Learn from the training data | All estimators |
| `predict(X)` | Predict labels or values | Classifiers, regressors |
| `predict_proba(X)` | Class probabilities | Most classifiers |
| `decision_function(X)` | Continuous score | Linear models, SVMs |
| `transform(X)` | Change the representation | Transformers (scalers, encoders) |
| `fit_transform(X)` | `fit` then `transform` | Transformers |
| `score(X, y)` | Default metric: accuracy for a classifier, R² for a regressor | Classifiers, regressors |

```python
from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
model.score(X_test, y_test)
```

A `Pipeline` chains transformers and a final model into a single estimator.

## Generalization

The goal is to predict well on new data, not to memorize the training set. Generalization is measured on data that was not used for training: a test set or, more reliably, cross-validation.

## Workflow

1. Load and explore the data.
2. Clean it and separate `X` from `y`.
3. Split into a training set and a test set.
4. Build a pipeline: preprocessing and model.
5. Compare it with a dummy baseline using cross-validation.
6. Tune the hyperparameters.
7. Evaluate the final model once on the test set.

## Check the class balance first

```python
target.value_counts(normalize=True)
```

With 76% of the samples in one class, always predicting that class already gives 76% accuracy. Every model must be compared with a dummy baseline.
