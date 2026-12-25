# 02 — Regression Algorithms

## 1. What is Regression?

Regression is a supervised machine learning technique used to predict a continuous numerical value.

Examples:
- House price prediction
- Salary prediction
- Sales forecasting
- Temperature prediction
- Demand estimation

Input features are represented by X and the continuous target is represented by y.

## 2. Simple Linear Regression

Linear Regression models the relationship between an input variable and a numerical target.

Formula:

y = mx + c

Where:
- y = predicted output
- x = input feature
- m = slope or coefficient
- c = intercept

The model tries to find the best-fitting line through the training observations.

### Example

Suppose we want to predict salary based on years of experience.

| Experience | Salary |
|---|---|
| 1 year | 3 LPA |
| 2 years | 4 LPA |
| 3 years | 5 LPA |
| 4 years | 6 LPA |

A model can learn a relationship between experience and salary and estimate salary for a new experience value.

## 3. Multiple Linear Regression

When there are multiple input features:

y = b0 + b1x1 + b2x2 + ... + bnxn

Example:

House Price = b0 + b1(Area) + b2(Bedrooms) + b3(Age)

Each coefficient represents the model's estimated relationship between one feature and the target, holding the other features constant.

## 4. How Does Linear Regression Learn?

1. The model initializes coefficients.
2. It calculates predictions.
3. It compares predictions with actual values.
4. A loss function measures prediction error.
5. An optimization algorithm updates coefficients.
6. The process repeats to reduce the loss.

## 5. Loss Functions

### Mean Absolute Error (MAE)

MAE = (1/n) × Σ|y - y_hat|

It calculates the average absolute prediction error.

Advantages:
- Easy to interpret.
- Less sensitive to extreme errors than MSE.

### Mean Squared Error (MSE)

MSE = (1/n) × Σ(y - y_hat)^2

It squares prediction errors, so larger errors receive greater penalties.

### Root Mean Squared Error (RMSE)

RMSE = √MSE

RMSE is expressed in the same unit as the target.

## 6. Logistic Regression

Despite its name, Logistic Regression is primarily used for classification.

It estimates the probability of a class.

### Sigmoid Function

P(y=1|x) = 1 / (1 + e^(-z))

Where:

z = w1x1 + w2x2 + ... + b

The sigmoid function converts the model's raw score into a value between 0 and 1.

### Classification Threshold

A common threshold is 0.5:

- Probability >= 0.5: predict class 1.
- Probability < 0.5: predict class 0.

The threshold can be adjusted depending on business requirements.

## 7. Binary Cross-Entropy Loss

For binary classification:

Loss = -[y log(p) + (1-y) log(1-p)]

Where:
- y = actual label
- p = predicted probability

The loss penalizes incorrect and overconfident predictions.

## 8. Linear Regression vs Logistic Regression

| Property | Linear Regression | Logistic Regression |
|---|---|---|
| Task | Regression | Classification |
| Output | Continuous value | Class probability |
| Function | Linear equation | Sigmoid or other link |
| Common loss | MSE | Log loss |
| Example | House price | Spam detection |

## 9. Python Practical

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

X = np.array([[1], [2], [3], [4], [5], [6]])
y = np.array([3, 4, 5, 6, 7, 8])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Coefficient:", model.coef_)
print("Intercept:", model.intercept_)
print("Predictions:", predictions)
print("Actual:", y_test)
print("MAE:", mean_absolute_error(y_test, predictions))
print("MSE:", mean_squared_error(y_test, predictions))
```

## 10. Interview Questions

1. What is regression?
2. Explain Linear Regression mathematically.
3. What is the difference between simple and multiple regression?
4. Why is Logistic Regression used for classification?
5. What does the sigmoid function do?
6. What is the difference between MAE and MSE?
7. Why does MSE penalize large errors more heavily?
8. What is the role of coefficients and intercept?
9. What is a classification threshold?
10. What is binary cross-entropy?

## Key Takeaway

Linear Regression predicts numerical values. Logistic Regression estimates class probabilities. Both learn relationships from training data by optimizing an objective function.
