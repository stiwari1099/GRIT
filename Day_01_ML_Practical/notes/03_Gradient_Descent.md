# 03 — Gradient Descent and Optimization

## 1. What is Optimization?

Optimization is the process of finding model parameters that minimize or maximize an objective function.

In machine learning, we generally minimize a loss function.

Example:
A model predicts house prices. We want to adjust its parameters so that prediction errors become smaller.

## 2. What is Gradient Descent?

Gradient Descent is an optimization algorithm that updates model parameters in the direction that reduces the loss.

It uses the gradient, which tells us how the loss changes when a parameter changes.

### Update Equation

θ_new = θ_old - α × gradient

Where:
- θ = model parameter
- α = learning rate
- Gradient = derivative of loss with respect to parameter

The minus sign means we move opposite to the gradient because we want to minimize loss.

## 3. Understanding the Learning Rate

The learning rate controls the size of each parameter update.

### Very small learning rate
- Small updates.
- Training can be slow.
- May require many iterations.

### Very large learning rate
- Updates may overshoot the minimum.
- Loss may fluctuate or diverge.
- Training may fail to converge.

### Suitable learning rate
- Makes stable progress toward a lower loss.
- Depends on the model, data and optimizer.

## 4. Numerical Example

Suppose:

L(w) = (w - 5)^2

Derivative:

dL/dw = 2(w - 5)

Initial value:
w = 0

Learning rate:
α = 0.1

Gradient:

2(0 - 5) = -10

Update:

w_new = 0 - 0.1(-10)

w_new = 1

The parameter moves from 0 toward 5, where the loss is zero.

Repeat the update and w gradually approaches 5.

## 5. Types of Gradient Descent

### Batch Gradient Descent

Uses the entire training dataset to calculate one gradient update.

Advantages:
- Stable gradient estimate.

Disadvantages:
- Expensive for very large datasets.
- Each update can be slow.

### Stochastic Gradient Descent (SGD)

Uses one training example per update.

Advantages:
- Frequent updates.
- Can be useful for large datasets.

Disadvantages:
- Noisy updates.
- Loss may fluctuate.

### Mini-Batch Gradient Descent

Uses a small batch of training examples per update.

Advantages:
- Efficient computation.
- Better hardware utilization.
- Common in deep learning.

## 6. Important Optimization Terms

### Epoch
One complete pass through the training dataset.

### Batch Size
Number of examples processed before an update.

### Iteration
One parameter update.

If there are 1,000 samples and batch size is 100:

Iterations per epoch = 1,000 / 100 = 10.

### Convergence
The process of approaching a stable solution or minimum.

## 7. Learning Rate and Loss

During training, we monitor loss.

- Decreasing loss generally indicates learning.
- Stable loss may indicate convergence.
- Increasing loss may indicate unstable training.
- Validation loss increasing while training loss decreases can indicate overfitting.

## 8. Connection to Backpropagation

Backpropagation and Gradient Descent are related but different.

Backpropagation:
- Calculates gradients.
- Uses the chain rule.
- Determines how each parameter contributes to the loss.

Gradient Descent:
- Uses those gradients.
- Updates parameters to reduce the loss.

Training loop:

Forward Pass → Calculate Loss → Backpropagation → Optimizer Update

## 9. Connection to Deep Learning and LLMs

During neural network training:

1. Tokens are converted into embeddings.
2. Embeddings pass through neural network layers.
3. The model predicts the next token.
4. Cross-entropy measures prediction error.
5. Backpropagation calculates gradients.
6. An optimizer updates model parameters.

The process repeats over many training examples.

## 10. Python Demonstration

```python
w = 0.0
learning_rate = 0.1

for step in range(10):
    loss = (w - 5) ** 2
    gradient = 2 * (w - 5)

    w = w - learning_rate * gradient

    print(
        f"Step: {step + 1}, "
        f"Updated w: {w:.4f}, "
        f"Loss before update: {loss:.4f}"
    )
```

Observe how w moves toward 5 and the loss decreases.

## 11. Interview Questions

1. What is Gradient Descent?
2. Why do we need optimization?
3. What is a gradient?
4. What happens if the learning rate is too high?
5. What happens if it is too low?
6. Explain Batch, SGD and Mini-Batch Gradient Descent.
7. What is an epoch?
8. What is an iteration?
9. What is convergence?
10. What is the difference between backpropagation and Gradient Descent?

## Key Takeaway

Backpropagation calculates how parameters should change. An optimizer such as Gradient Descent uses those gradients to update parameters and reduce loss.
