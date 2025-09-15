# Coffee Roasting Quality Prediction

## Project Overview

In coffee roasting, consistency is key. This project explores how machine learning can classify roasts into "Successful" or "Unsuccessful" outcomes based on the roast curve (Time vs. Temperature). The goal is to build a decision boundary model that can automatically flag failed roasts.

### The Problem

Finding the perfect coffee roast is tricky—too hot or too long ruins the batch. Manually tracking optimal temperature-duration combinations is tedious and error-prone.

### The Solution

This neural network learns the optimal roasting conditions from 200 historical samples. Given a temperature and duration, it predicts whether the roast will be **good** or **bad**.

## Key Features

- **Simple Architecture**: 2-layer neural network (3 ReLU neurons → 1 Sigmoid output)
- **Feature Normalization**: Standardized inputs for stable gradient descent
- **Manual Implementation**: Includes a from-scratch forward propagation for learning purposes
- **High Accuracy**: Achieves 100% test accuracy on this dataset

## Tech Stack

| Category | Technologies |
|----------|--------------|
| Language | Python 3.x |
| Framework | TensorFlow / Keras |
| Data | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Evaluation | Scikit-Learn |

## Dataset

The dataset contains 200 coffee roasting samples with:

| Feature | Description | Range |
|---------|-------------|-------|
| Temperature | Roasting temperature | 151°C - 285°C |
| Duration | Time of roast | 11.5 - 15.5 minutes |
| Output | Quality label | 0 (Bad) / 1 (Good) |

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd optimized

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Launch Jupyter Notebook
jupyter notebook coffee_roasting_prediction.ipynb
```

Then execute cells sequentially from top to bottom.

### Quick Prediction Example

```python
# After running the notebook, test with custom values
X_sample = np.array([[200, 13.9]])  # Temperature=200°C, Duration=13.9min
X_norm = norm_layer(X_sample)
prediction = model.predict(X_norm)
print("Good roast!" if prediction >= 0.5 else "Bad roast!")
```

## Architecture

```
Input (2 features)
      ↓
Dense Layer 1: 3 neurons, ReLU activation
      ↓
Dense Layer 2: 1 neuron, Sigmoid activation
      ↓
Output: Probability of good roast
```

## Results

| Metric | Score |
|--------|-------|
| Accuracy | 100% |
| Precision | 100% |
| Recall | 100% |
| F1 Score | 100% |

> **Note**: Perfect scores are expected given the clean, synthetic nature of this dataset. Real-world data would require more robust validation.
