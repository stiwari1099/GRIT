# 08 — Connecting Machine Learning to GenAI and RAG

## 1. Why ML Fundamentals Matter for GenAI

Generative AI is not separate from Machine Learning.

Modern LLMs are neural networks trained using machine learning principles:
- Data
- Features and numerical representations
- Model parameters
- Loss functions
- Optimization
- Training and evaluation
- Generalization

Understanding classical ML makes the internal mechanisms of LLMs easier to understand.

## 2. Classical ML Pipeline

A typical supervised ML pipeline:

Raw Data
    ↓
Data Cleaning
    ↓
Feature Engineering
    ↓
Train-Test Split
    ↓
Model Training
    ↓
Loss Calculation
    ↓
Optimization
    ↓
Evaluation
    ↓
Prediction

Example:
A model learns from customer information to predict whether a customer will churn.

## 3. Deep Learning Pipeline

Deep learning uses neural networks with multiple layers.

Typical workflow:

Input
    ↓
Numerical Representation
    ↓
Neural Network Layers
    ↓
Prediction
    ↓
Loss Function
    ↓
Backpropagation
    ↓
Optimizer
    ↓
Updated Parameters

Neural networks learn useful representations and relationships from data.

## 4. How an LLM Processes Text

A simplified LLM workflow:

Raw Text
    ↓
Tokenizer
    ↓
Token IDs
    ↓
Token Embeddings
    ↓
Positional Information
    ↓
Transformer Layers
    ↓
Output Logits
    ↓
Probability Distribution
    ↓
Next Token Selection

### Step 1 — Tokenization

Text is divided into tokens.

Example:

"Machine learning is useful"

The tokenizer converts text into token IDs. Token boundaries depend on the tokenizer.

### Step 2 — Embeddings

Token IDs are mapped to dense numerical vectors.

These vectors are learned representations used by the neural network.

### Step 3 — Transformer

Transformer layers process token representations using mechanisms such as self-attention and feed-forward networks.

### Step 4 — Output

The model generates scores called logits for possible next tokens.

These scores can be converted into probabilities using softmax.

### Step 5 — Next Token Prediction

A decoding strategy selects the next token.

The process repeats until generation stops.

## 5. How LLM Training Uses Classical ML Concepts

| ML Concept | LLM Connection |
|---|---|
| Training data | Large text datasets |
| Features | Token and contextual representations |
| Model parameters | Neural network weights |
| Prediction | Next-token prediction |
| Loss | Cross-entropy |
| Optimization | Adam or other optimizers |
| Backpropagation | Gradient calculation |
| Generalization | Performance on unseen text |

## 6. Next-Token Prediction

During causal language model pretraining, the model learns to predict the next token based on preceding context.

Example:

Input: "The capital of France is"

Expected next token: "Paris"

The model produces a probability distribution over the vocabulary.

Training compares its prediction with the actual next token using a loss function.

## 7. What Is RAG?

RAG stands for Retrieval-Augmented Generation.

It combines:
- Information retrieval
- External knowledge sources
- A generative language model

The goal is to provide relevant external context to the LLM when answering a question.

## 8. Typical RAG Architecture

### Indexing Phase

Documents
    ↓
Text Extraction
    ↓
Cleaning
    ↓
Chunking
    ↓
Embedding Model
    ↓
Vector Database

### Query Phase

User Query
    ↓
Query Embedding
    ↓
Retriever
    ↓
Relevant Chunks
    ↓
Prompt Construction
    ↓
LLM
    ↓
Generated Answer

## 9. Where ML Concepts Appear in RAG

### Embeddings

Embedding models convert text into dense vectors.

These vectors represent semantic information in a numerical space.

### Similarity Search

Cosine similarity is commonly used to compare embedding vectors.

cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)

A higher cosine similarity indicates a smaller angular distance between vectors.

### Retrieval Evaluation

Common retrieval metrics:
- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG)

### Generation Evaluation

Common evaluation dimensions:
- Faithfulness
- Answer relevance
- Context relevance
- Correctness
- Completeness

RAG evaluation should consider retrieval quality and answer quality separately.

## 10. Important Difference: Training vs RAG

### LLM Training

Training changes model parameters through optimization.

### Ordinary RAG Inference

RAG retrieves external information and supplies it as context.

The LLM usually generates an answer without changing its underlying model parameters.

RAG is not the same as fine-tuning.

## 11. Fine-Tuning vs RAG

| Aspect | Fine-Tuning | RAG |
|---|---|---|
| Main purpose | Adapt model behavior | Supply external knowledge |
| Model weights | Updated | Usually unchanged |
| External documents | Not required at inference | Retrieved at inference |
| Knowledge updates | May require another training process | Update the knowledge index |
| Typical use | Style, task or behavior adaptation | Domain knowledge and document QA |

Both approaches can be combined in some systems.

## 12. Why Classical ML Still Matters

Classical ML knowledge helps with:
- Dataset quality
- Feature representation
- Evaluation design
- Statistical reasoning
- Overfitting and generalization
- Optimization
- Experiment tracking
- Model selection

These concepts remain relevant when building production GenAI applications.

## 13. Interview Questions

1. How is an LLM related to Machine Learning?
2. What is next-token prediction?
3. What is a token embedding?
4. What happens after tokenization?
5. What is the role of the Transformer?
6. How does backpropagation contribute to LLM training?
7. What is the difference between RAG and fine-tuning?
8. Does ordinary RAG update LLM weights?
9. What is cosine similarity?
10. How do you evaluate a RAG system?
11. Why is retrieval evaluation different from generation evaluation?
12. Explain the complete RAG workflow.

## Key Takeaway

LLMs are trained using machine learning and deep learning principles. RAG extends their capabilities by retrieving relevant external information and supplying it as context during generation.
