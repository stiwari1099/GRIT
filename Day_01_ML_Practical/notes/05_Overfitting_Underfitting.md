# 05 — Overfitting and Underfitting

## 1. The Goal of Machine Learning

The objective is to learn patterns from training data and perform well on unseen data.

This ability is called generalization.

A model can fail to generalize because it is too simple or too complex.

## 2. Underfitting

Underfitting happens when a model cannot learn important patterns in the data.

Typical signs:
- High training error.
- High validation or test error.
- Model is too simple.
- Important relationships are not captured.

Example:
Using a straight line to model a strongly curved relationship.

Possible solutions:
- Use a more expressive model.
- Add useful features.
- Reduce excessive regularization.
- Train longer when optimization has not converged.

## 3. Overfitting

Overfitting happens when a model learns training data too specifically, including noise and accidental patterns.

Typical signs:
- Very low training error.
- Significantly higher validation error.
- Model may be excessively complex.

Example:
A deep Decision Tree that memorizes training observations.

Possible solutions:
- Reduce model complexity.
- Collect more representative data.
- Use regularization.
- Apply cross-validation.
- Use pruning or early stopping where appropriate.
- Remove leakage and investigate noisy features.

## 4. Generalization

Generalization is the ability to make reliable predictions on data that was not used for training.

The objective is not to memorize the training dataset.

The objective is to learn useful relationships that remain valid on new data.

## 5. Bias-Variance Trade-off

### Bias

Error from overly simple assumptions.

High bias is commonly associated with underfitting.

### Variance

Sensitivity to the particular training sample.

High variance is commonly associated with overfitting.

### Trade-off

Increasing model complexity can reduce bias but may increase variance.

The goal is to find a model complexity that balances both.

## 6. Regularization

Regularization discourages overly complex models by adding a penalty to the training objective.

### L1 Regularization — Lasso

Objective:

Loss + λ × Σ|w|

Effects:
- Can drive some coefficients to zero.
- Can perform feature selection.
- Useful when a sparse solution is desirable.

### L2 Regularization — Ridge

Objective:

Loss + λ × Σ(w²)

Effects:
- Shrinks coefficients toward zero.
- Usually does not make coefficients exactly zero.
- Helps control large weights.

### Elastic Net

Combines L1 and L2 penalties.

Useful when features are correlated and some sparsity is desirable.

## 7. Regularization Strength

λ controls the penalty strength.

- Larger λ: stronger regularization.
- Smaller λ: weaker regularization.

Excessive regularization can cause underfitting.

Insufficient regularization may leave overfitting unresolved.

## 8. Learning Curves

Learning curves compare training and validation performance as training data size changes.

Common patterns:

### High bias
Training and validation errors are both high and close together.

### High variance
Training error is low, but validation error is much higher.

Learning curves help diagnose whether more training data or a different model may help.

## 9. Decision Tree Example

A Decision Tree with very high depth can memorize training observations.

Controlling complexity:
- max_depth
- min_samples_split
- min_samples_leaf
- max_leaf_nodes
- pruning through ccp_alpha

These settings should be tuned using training data and validation or cross-validation, not by repeatedly optimizing against the final test set.

## 10. Python Practical

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Assume X_train, X_test, y_train and y_test already exist.

for depth in [1, 2, 3, 5, 10, None]:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_accuracy = accuracy_score(y_train, train_pred)
    test_accuracy = accuracy_score(y_test, test_pred)

    print(
        f"Depth={depth}, "
        f"Train={train_accuracy:.3f}, "
        f"Test={test_accuracy:.3f}"
    )
```

Interpretation:
- Both scores low: possible underfitting.
- Training much higher than testing: possible overfitting.
- Both high and reasonably close: potentially good generalization.

Use cross-validation for a more reliable comparison.

## 11. Interview Questions

1. What is overfitting?
2. What is underfitting?
3. Explain the bias-variance trade-off.
4. What is regularization?
5. Explain L1 vs L2.
6. What is Elastic Net?
7. How do you detect overfitting?
8. How can you reduce overfitting?
9. What are learning curves?
10. Why is generalization important?

## Key Takeaway

A model should be complex enough to learn meaningful patterns, but not so complex that it memorizes noise in its training data.
