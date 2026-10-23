# Overfitting vs Underfitting

| Situation | Training error | Test error | Typical cause | Remedy |
| --- | --- | --- | --- | --- |
| Underfitting | High | High | Model too simple, missing features, too much regularization | More flexible model, better features, less regularization |
| Good fit | Low | Low, close to the training error | | Keep the model, confirm on held-out data |
| Overfitting | Very low | High | Model too flexible, too few samples, noisy data | Regularization, simpler model, more data |

## Overfitting

The model learns the noise of the training set instead of the general pattern. Example: a very deep decision tree that memorizes every training sample.

## Underfitting

The model is too simple to capture the structure of the data. Example: a linear model on a strongly nonlinear relation, or a tree of depth 1.

## Bias-variance trade-off

- **Bias**: systematic error of a model that is too simple, which leads to underfitting.
- **Variance**: sensitivity to the training set; the model changes a lot when the data changes, which leads to overfitting.

For squared error, the expected error at a point $x$ decomposes as:

$$
\mathbb{E}\left[(y-\hat{f}(x))^2\right]=\operatorname{Bias}\left[\hat{f}(x)\right]^2+\operatorname{Var}\left[\hat{f}(x)\right]+\sigma^2
$$

$\sigma^2$ is the irreducible noise of the target. More flexibility lowers the bias and raises the variance: the best model balances both.

## Diagnose

- **Validation curve**: training and test scores against one hyperparameter (`max_depth`, `C`, `gamma`). A growing gap means overfitting; two low scores mean underfitting.
- **Learning curve**: training and test scores against the training-set size. It shows whether more data would help.

Compare models with cross-validation, not with a single split.
