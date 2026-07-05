# Data Classification Using AI

A supervised learning project built in Python as part of **Project 2: Data Classification Using AI**, an Industrial Training Kit project by **DecodeLabs**.

## About

This project moves beyond rule-based logic into predictive AI. Using the classic Iris dataset, it builds a full supervised learning pipeline: loading and understanding data, scaling features, splitting into training/testing sets, training a classification model, and rigorously evaluating its performance — not just with accuracy, but with precision, recall, and F1-score.

## Dataset

**Iris dataset** (via `scikit-learn`)
- 150 samples
- 4 features: sepal length, sepal width, petal length, petal width (all in cm)
- 3 target classes: Setosa, Versicolor, Virginica

## Pipeline

1. **Input** — Load the Iris dataset and inspect its structure
2. **Preprocessing** — Scale features using `StandardScaler` (mean = 0, variance = 1) so no feature dominates due to scale
3. **Split** — Shuffle and split data into 80% training / 20% testing sets
4. **Model** — Train a K-Nearest Neighbors (KNN) classifier (k=5)
5. **Evaluation** — Assess performance using accuracy, a confusion matrix, and a full classification report (precision, recall, F1-score)

## Tech Stack

- Python 3
- scikit-learn
- pandas

## Run It

```bash
python classifier.py
```

## Example Output

```
Accuracy: 1.0

Confusion Matrix:
[[10  0  0]
 [ 0  9  0]
 [ 0  0 11]]

Classification Report:
              precision    recall  f1-score   support
      setosa       1.00      1.00      1.00        10
  versicolor       1.00      1.00      1.00         9
   virginica       1.00      1.00      1.00        11
```

## Key Takeaways

- Feature scaling is essential for distance-based algorithms like KNN
- A proper train/test split gives an honest measure of model performance
- Accuracy alone can be misleading; confusion matrices and F1-scores give a fuller picture

## Author

Built as part of the AI Engineering track at **DecodeLabs**.

# -Data-Classification-Using-KNN
