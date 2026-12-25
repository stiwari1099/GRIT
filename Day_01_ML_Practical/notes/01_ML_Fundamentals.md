# 01 — Machine Learning Fundamentals

## 1. What is Machine Learning?

Machine Learning (ML) is a branch of Artificial Intelligence that enables computers to learn patterns from data and make predictions or decisions without explicitly programming every rule.

### Traditional Programming vs Machine Learning

**Traditional Programming:**
Input + Rules → Output

**Machine Learning:**
Input + Expected Output → Learning Algorithm → Trained Model

The model learns relationships from examples and uses them to predict outcomes for unseen data.

### Real-world Applications

- Spam detection
- Fraud detection
- Customer churn prediction
- Medical diagnosis support
- Recommendation systems
- Demand forecasting

---

## 2. Important ML Terminology

| Term | Meaning |
|---|---|
| Dataset | Collection of observations |
| Observation | One individual record or row |
| Feature (X) | Input variable |
| Target (y) | Variable to predict |
| Algorithm | Learning procedure |
| Model | Learned mathematical relationship |
| Parameters | Values learned during training |
| Hyperparameters | Values configured before training |
| Training | Learning patterns from data |
| Prediction | Applying a trained model |

### Example: House Price Prediction

Features:
- Area
- Number of bedrooms
- Location
- Age of property

Target:
- House price

Here, X represents input features and y represents the target.

---

## 3. Types of Machine Learning

### A. Supervised Learning

The model learns from labeled data, where inputs and correct outputs are available.

Two major types:

**Regression:** Predicts continuous numerical values.

Examples:
- House prices
- Temperature
- Revenue

**Classification:** Predicts discrete categories.

Examples:
- Spam or not spam
- Malignant or benign
- Fraud or legitimate

### B. Unsupervised Learning

The model receives data without labeled target values and discovers hidden patterns.

Examples:
- Customer segmentation
- Clustering
- Anomaly detection
- Dimensionality reduction

Common algorithms:
- K-Means
- DBSCAN
- PCA
- Hierarchical Clustering

### C. Reinforcement Learning

An agent learns through interaction with an environment.

Important components:
- Agent
- Environment
- State
- Action
- Reward
- Policy

The objective is to learn a policy that maximizes cumulative reward.

---

## 4. Machine Learning Lifecycle

1. Problem definition
2. Data collection
3. Data understanding
4. Exploratory Data Analysis (EDA)
5. Data preprocessing
6. Feature engineering
7. Train-test split
8. Model selection
9. Model training
10. Model evaluation
11. Hyperparameter tuning
12. Deployment
13. Monitoring and retraining

A model's performance depends on data quality, preprocessing, algorithm selection and evaluation.

---

## 5. Training, Validation and Testing

### Training Dataset
Used to teach the model and learn its parameters.

### Validation Dataset
Used to compare models and tune hyperparameters.

### Test Dataset
Used for final evaluation on unseen data.

A common split:
- Training: 70%
- Validation: 15%
- Testing: 15%

For smaller datasets, cross-validation can help use training data efficiently.

### Data Leakage

Data leakage happens when information that would not legitimately be available at prediction time influences model training or model selection.

Example:

Fitting StandardScaler on the complete dataset before splitting into training and testing sets.

Correct approach:

1. Split the data.
2. Fit the scaler on training data only.
3. Transform training data.
4. Transform test data using the same fitted scaler.

---

## 6. Bias and Variance

### Bias

Error caused by overly simple assumptions in the learning algorithm.

High bias can lead to underfitting.

### Variance

Sensitivity of a model to changes in its training data.

High variance can lead to overfitting.

### Underfitting

The model is too simple to capture important patterns.

Typical signs:
- Poor training performance
- Poor testing performance

### Overfitting

The model learns training data too specifically, including noise.

Typical signs:
- Very high training performance
- Significantly lower testing performance

### Generalization

The ability of a trained model to perform well on unseen data.

The objective is good generalization, not simply high training accuracy.

---

## 7. Important Concepts to Remember

- Features are inputs; targets are outputs.
- Algorithms learn patterns; trained models use those patterns.
- Regression predicts numerical values.
- Classification predicts categories.
- Supervised learning uses labeled data.
- Unsupervised learning discovers patterns without target labels.
- Reinforcement learning uses rewards and interaction.
- Data leakage can produce misleading evaluation results.
- Generalization is the ultimate objective.

---

## 8. Connection to GenAI and LLMs

Modern Large Language Models also use machine learning principles.

During pretraining:

1. Text is converted into tokens.
2. Tokens are converted into numerical representations.
3. A neural network processes these representations.
4. The model predicts the next token.
5. A loss function measures prediction error.
6. Backpropagation calculates gradients.
7. An optimizer updates model parameters.

The training objective is to learn statistical patterns in language from large amounts of text.

### Connection to RAG

Retrieval-Augmented Generation combines a trained language model with external information retrieval.

Typical RAG workflow:

User Query → Embedding → Retrieval → Relevant Context → LLM → Generated Answer

The LLM's existing parameters are generally not updated during ordinary RAG inference.

---

## 9. Interview Questions

1. What is Machine Learning?
2. What is the difference between AI, ML and Deep Learning?
3. What is the difference between supervised and unsupervised learning?
4. Regression vs classification?
5. What is the difference between a parameter and a hyperparameter?
6. What is overfitting?
7. What is underfitting?
8. Explain the bias-variance trade-off.
9. Why do we split data into training and testing datasets?
10. What is data leakage?
11. What is generalization?
12. How are ML fundamentals connected to LLM training?

---

## Key Takeaway

Machine Learning is fundamentally about learning useful patterns from data and generalizing those patterns to unseen examples.
