# Hyperparameter Tuning

| Page | Content |
| --- | --- |
| [Grid and Randomized Search](Grid-and-Randomized-Search.md) | Manual loop, GridSearchCV, RandomizedSearchCV, distributions, results |
| [Nested Cross-Validation](Nested-Cross-Validation.md) | Unbiased estimate of a tuned model |
| [Boosting Hyperparameters](Boosting-Hyperparameter-Tuning.md) | Learning rate, number of trees, tree size, early stopping |
| [Parallel Coordinates Plot](Parallel-Coordinates-Visualization.md) | Many search results in one plot |

## Workflow

1. Start with a few hyperparameters you understand.
2. Small space: `GridSearchCV`. Large or continuous space: `RandomizedSearchCV` with log-uniform distributions.
3. Search with cross-validation, on a pipeline (`<step>__<parameter>`).
4. Read `cv_results_`, not only `best_params_`.
5. Estimate the tuned model on an untouched test set or with nested cross-validation.
6. Refit on all the training data and use `best_estimator_`.
