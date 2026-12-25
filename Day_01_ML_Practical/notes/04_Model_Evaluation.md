# 04 — Model Evaluation

## 1. Why Do We Evaluate Models?

Model evaluation measures how well a trained model performs on unseen data.

A model should not only perform well on training data. It should generalize to new observations.

Evaluation metrics depend on the problem:
- Regression
- Classification
- Ranking
- Clustering

This chapter focuses on regression and classification.

## 2. Confusion Matrix

A confusion matrix compares actual labels with predicted labels.

For binary classification:

| | Predicted Positive | Predicted Negative |
|---|---|---|
| Actual Positive | True Positive (TP) | False Negative (FN) |
| Actual Negative | False Positive (FP) | True Negative (TN) |

### Meaning

- TP: Correctly predicted positive.
- TN: Correctly predicted negative.
- FP: Predicted positive when actual is negative.
- FN: Predicted negative when actual is positive.

## 3. Accuracy

Accuracy = (TP + TN) / (TP + TN + FP + FN)

It measures the fraction of all predictions that are correct.

Limitation:
Accuracy can be misleading when classes are imbalanced.

Example:
If 95% of transactions are legitimate, a model predicting every transaction as legitimate gets 95% accuracy but detects no fraud.

## 4. Precision

Precision = TP / (TP + FP)

It answers:

Of all observations predicted positive, how many were actually positive?

Useful when false positives are expensive.

Example:
Fraud investigation teams may want to reduce unnecessary alerts.

## 5. Recall

Recall = TP / (TP + FN)

It answers:

Of all actual positive observations, how many did the model identify?

Useful when missing a positive case is expensive.

Example:
In disease screening, missing a possible positive case may be costly.

## 6. F1 Score

F1 = 2 × (Precision × Recall) / (Precision + Recall)

F1 is the harmonic mean of precision and recall.

It is useful when both false positives and false negatives matter.

## 7. ROC Curve and AUC

ROC means Receiver Operating Characteristic.

It plots:
- True Positive Rate (Recall)
- False Positive Rate

FPR = FP / (FP + TN)

AUC means Area Under the ROC Curve.

A higher AUC generally indicates better ranking ability between positive and negative examples.

AUC does not automatically mean that predicted probabilities are well calibrated.

## 8. Choosing the Right Metric

| Situation | Important Metric |
|---|---|
| Balanced classification | Accuracy, F1 |
| Fraud detection | Precision, Recall, PR-AUC |
| Disease screening | Recall |
| Spam filtering | Precision and Recall |
| Regression | MAE, MSE, RMSE, R² |

The correct metric depends on the cost of different prediction errors.

## 9. Regression Metrics

### MAE

Average absolute difference between actual and predicted values.

### MSE

Average squared prediction error.

### RMSE

Square root of MSE. Expressed in the target's unit.

### R-squared (R²)

R² = 1 - (Residual Sum of Squares / Total Sum of Squares)

It measures how much variation in the target is explained by the model relative to a mean-prediction baseline.

R² can be negative on test data when the model performs worse than that baseline.

## 10. Python Practical — Classification Metrics

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

y_actual = [1, 1, 0, 0, 1, 0, 1, 0]
y_pred =   [1, 0, 0, 0, 1, 1, 1, 0]
y_prob =   [0.90, 0.40, 0.20, 0.10, 0.80, 0.60, 0.75, 0.15]

print("Confusion Matrix:")
print(confusion_matrix(y_actual, y_pred))

print("Accuracy:", accuracy_score(y_actual, y_pred))
print("Precision:", precision_score(y_actual, y_pred))
print("Recall:", recall_score(y_actual, y_pred))
print("F1:", f1_score(y_actual, y_pred))
print("ROC AUC:", roc_auc_score(y_actual, y_prob))

print(classification_report(y_actual, y_pred))
```

By default, these binary metrics treat label 1 as the positive class.

## 11. Python Practical — Regression Metrics

```python
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import numpy as np

actual = [100, 200, 300, 400]
predicted = [110, 190, 310, 380]

mae = mean_absolute_error(actual, predicted)
mse = mean_squared_error(actual, predicted)
rmse = np.sqrt(mse)
r2 = r2_score(actual, predicted)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2:", r2)
```

## 12. Important Practical Considerations

- Evaluate on data not used for fitting.
- Check class distribution.
- Do not rely only on accuracy.
- Choose metrics based on business impact.
- Use predicted probabilities for ROC-AUC.
- Consider precision-recall curves for highly imbalanced datasets.
- Check performance across important subgroups.

## 13. Interview Questions

1. Explain the confusion matrix.
2. What is the difference between precision and recall?
3. When would you prioritize recall?
4. Why can accuracy be misleading?
5. Explain F1 score.
6. What is ROC-AUC?
7. What is the difference between MAE and RMSE?
8. Can R² be negative?
9. Why should we evaluate on unseen data?
10. How would you evaluate a fraud detection model?

## Key Takeaway

A good evaluation metric reflects the real-world cost of prediction errors. Always understand what the metric measures before choosing it.
