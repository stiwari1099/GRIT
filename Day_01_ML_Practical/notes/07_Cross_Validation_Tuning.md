# 07 — Cross-Validation and Hyperparameter Tuning

## 1. What is Cross-Validation?

Cross-validation is a model evaluation technique that measures performance across multiple splits of the training data.

It provides a more robust estimate than relying on one train-validation split.

## 2. K-Fold Cross-Validation

In K-Fold Cross-Validation:

1. Divide training data into K folds.
2. Train on K-1 folds.
3. Validate on the remaining fold.
4. Repeat until every fold has been used for validation.
5. Calculate the average performance.

For K = 5:
- Four folds are used for training.
- One fold is used for validation.
- The process repeats five times.

The final score is commonly reported as the mean across folds.

## 3. Stratified K-Fold

Stratified K-Fold attempts to preserve class proportions in each fold.

It is particularly useful for classification problems with imbalanced classes.

Example:
If 70% of observations belong to class 0 and 30% belong to class 1, each fold will approximately preserve that distribution.

## 4. Leave-One-Out Cross-Validation

Each observation is used once as the validation sample, while all remaining observations are used for training.

It can be computationally expensive for large datasets.

## 5. What is Hyperparameter Tuning?

Hyperparameters are settings configured before or during model fitting rather than learned as ordinary model parameters.

Examples:
- Decision Tree max_depth
- Random Forest n_estimators
- KNN n_neighbors
- Logistic Regression C
- Neural network learning rate

Hyperparameter tuning searches for settings that improve validation performance.

## 6. Grid Search

Grid Search evaluates every specified combination of hyperparameters.

Example:

max_depth = [2, 3, 4]
min_samples_leaf = [1, 2]

Total combinations = 3 × 2 = 6.

Advantages:
- Systematic.
- Easy to understand.
- Useful for relatively small search spaces.

Disadvantages:
- Can be expensive for large search spaces.

## 7. Randomized Search

Randomized Search samples a specified number of hyperparameter combinations.

Advantages:
- Often more efficient for large search spaces.
- Can explore broad ranges.

Disadvantages:
- May not evaluate the best possible combination.

## 8. Avoiding Data Leakage During Tuning

The test set should remain separate from model selection.

Recommended workflow:

1. Separate training and test data.
2. Use cross-validation within the training data.
3. Select hyperparameters.
4. Refit the selected model on the training data.
5. Evaluate once on the untouched test data.

For preprocessing, use a Pipeline so transformations are fitted separately within each training fold.

## 9. Python — Cross-Validation

```python
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=2000))
])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="accuracy"
)

print("Fold scores:", scores)
print("Mean accuracy:", scores.mean())
print("Standard deviation:", scores.std())
```

## 10. Python — GridSearchCV

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV

dt = DecisionTreeClassifier(random_state=42)

param_grid = {
    "max_depth": [2, 3, 4, 5, 6, 8, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

grid_search = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best CV Score:", grid_search.best_score_)

best_dt_model = grid_search.best_estimator_

test_predictions = best_dt_model.predict(X_test)

print("Test Accuracy:",
      best_dt_model.score(X_test, y_test))
```

## 11. Understanding Standard Deviation

Suppose cross-validation scores are:

0.95, 0.96, 0.94, 0.95, 0.96

The mean is approximately 0.952.

A small standard deviation indicates that performance is relatively consistent across folds.

A large standard deviation suggests performance varies more across splits.

## 12. Important Distinction

- Model parameters are learned during training.
- Hyperparameters control the learning process or model structure.
- Cross-validation evaluates candidate models.
- Hyperparameter tuning selects settings.
- The test set estimates final performance.

## 13. Interview Questions

1. What is cross-validation?
2. Explain K-Fold Cross-Validation.
3. What is Stratified K-Fold?
4. What is GridSearchCV?
5. Grid Search vs Randomized Search?
6. Why should the test set not be used for tuning?
7. What is data leakage?
8. What does cross-validation standard deviation tell us?
9. Why use a Pipeline?
10. What is the difference between a parameter and a hyperparameter?

## Key Takeaway

Cross-validation helps estimate model performance more reliably, while hyperparameter tuning searches for better model configurations. Keep the final test set untouched until final evaluation.
