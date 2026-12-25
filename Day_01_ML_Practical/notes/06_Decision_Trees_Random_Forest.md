# 06 — Decision Trees and Random Forest

## 1. Decision Tree

A Decision Tree is a supervised learning algorithm used for classification and regression.

It makes predictions by splitting data into smaller groups using feature-based conditions.

Example:

Is age greater than 30?
    Yes → Check income.
    No  → Check employment status.

## 2. Structure of a Decision Tree

- Root node: First split in the tree.
- Internal node: A decision or condition.
- Branch: Outcome of a condition.
- Leaf node: Final prediction.

The model repeatedly selects splits that improve the quality of the resulting groups.

## 3. How Does a Decision Tree Choose a Split?

For classification, common split criteria include:

### Gini Impurity

Gini = 1 - Σ(p_i²)

Where p_i is the proportion of class i in a node.

A pure node has Gini impurity equal to zero.

### Entropy

Entropy = -Σ(p_i × log2(p_i))

Entropy measures uncertainty in a node.

### Information Gain

Information Gain = Parent Entropy - Weighted Child Entropy

A split with greater information gain reduces uncertainty more.

For regression, trees commonly use squared-error or absolute-error based criteria.

## 4. Important Decision Tree Hyperparameters

| Hyperparameter | Purpose |
|---|---|
| max_depth | Maximum tree depth |
| min_samples_split | Minimum samples needed to split a node |
| min_samples_leaf | Minimum samples in a leaf |
| max_leaf_nodes | Maximum number of leaves |
| criterion | Split-quality measure |
| ccp_alpha | Complexity parameter for pruning |

A deeper tree can capture more complex patterns but may overfit.

## 5. Advantages and Disadvantages

### Advantages
- Easy to understand and visualize.
- Can capture nonlinear relationships.
- Handles numerical and categorical features after suitable preprocessing.
- Usually does not require feature scaling.

### Disadvantages
- Individual trees can be unstable.
- Deep trees can overfit.
- Small data changes can lead to different splits.

## 6. Random Forest

Random Forest is an ensemble learning algorithm that combines multiple Decision Trees.

It uses two important ideas:

### Bootstrap Sampling

Each tree is trained on a bootstrap sample drawn from the training data.

### Random Feature Selection

At each split, only a random subset of features is considered.

These mechanisms create diversity between trees.

## 7. How Random Forest Makes Predictions

For classification:
- Each tree predicts a class.
- The forest combines tree predictions through voting.

For regression:
- Predictions from trees are averaged.

Combining multiple diverse trees generally reduces variance compared with relying on a single tree.

## 8. Important Random Forest Hyperparameters

| Hyperparameter | Purpose |
|---|---|
| n_estimators | Number of trees |
| max_depth | Maximum depth per tree |
| max_features | Features considered at each split |
| min_samples_split | Minimum samples to split |
| min_samples_leaf | Minimum samples per leaf |
| bootstrap | Whether bootstrap sampling is used |

More trees can improve stability, but also increase computation.

## 9. Bagging vs Boosting

### Bagging

- Models are trained independently.
- Training samples may be bootstrapped.
- Predictions are combined.
- Often helps reduce variance.

Random Forest is a bagging-based ensemble.

### Boosting

- Models are trained sequentially.
- Each new model focuses on correcting errors or optimizing the objective left by earlier models.
- Can reduce bias and improve predictive performance.
- Requires careful tuning to avoid overfitting.

Examples:
- AdaBoost
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost

## 10. Python Practical

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Decision Tree
dt_model = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

print("Decision Tree Accuracy:",
      accuracy_score(y_test, dt_pred))

print("Random Forest Accuracy:",
      accuracy_score(y_test, rf_pred))

print("\nRandom Forest Report:")
print(classification_report(y_test, rf_pred))
```

## 11. Feature Importance

Tree-based models can estimate how much each feature contributes to reducing impurity across the trees.

```python
import pandas as pd

importance = pd.Series(
    rf_model.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

print(importance.head(10))
```

Feature importance is useful for exploration, but it does not prove causality.

Impurity-based importance can favor certain feature types and can be misleading with correlated features. Consider permutation importance as an additional method.

## 12. Interview Questions

1. Explain how a Decision Tree works.
2. What is Gini impurity?
3. What is entropy?
4. What is information gain?
5. Why can a Decision Tree overfit?
6. What is Random Forest?
7. Explain bootstrap sampling.
8. What is random feature selection?
9. Bagging vs Boosting?
10. Random Forest vs XGBoost?
11. What does n_estimators control?
12. How do you interpret feature importance?

## Key Takeaway

A Decision Tree learns a sequence of feature-based decisions. Random Forest combines many diverse trees to produce more stable predictions.
