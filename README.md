# Iris Flower Prediction Using Decision Tree

This repository contains a machine learning project for the Day 2 task: Predictive Modeling Using Machine Learning.

The project uses the Iris dataset and a Decision Tree Classifier to predict flower species from sepal and petal measurements.

## Objective

Build a machine learning model that predicts outcomes from a dataset.

## Problem Statement

Predict the Iris flower species based on:

- Sepal length
- Sepal width
- Petal length
- Petal width

Target classes:

- Setosa
- Versicolor
- Virginica

## Dataset

The project uses the built-in Iris dataset from scikit-learn.

- Total records: 150
- Input features: 4
- Output classes: 3
- Missing values: 0

The dataset CSV is included here:

```text
dataset/iris_dataset.csv
```

## Algorithm Used

Decision Tree Classifier

## Model Performance

| Metric | Value |
|---|---:|
| Training records | 120 |
| Testing records | 30 |
| Accuracy | 93.33% |

## Confusion Matrix

![Confusion Matrix](results/confusion_matrix_heatmap.png)

## ROC Curve

![ROC Curve](results/roc_curve.png)

## Project Structure

```text
iris-flower-prediction-github-final/
|-- dataset/
|   |-- iris_dataset.csv
|-- results/
|   |-- confusion_matrix_heatmap.png
|   |-- model_results.txt
|   |-- roc_curve.png
|-- report/
|   |-- report.md
|-- .gitignore
|-- LICENSE
|-- README.md
|-- main.py
|-- requirements.txt
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

After running, the generated dataset and result files will be saved in the `dataset` and `results` folders.

## Output Files

- `dataset/iris_dataset.csv`
- `results/model_results.txt`
- `results/confusion_matrix_heatmap.png`
- `results/roc_curve.png`

## Conclusion

The Decision Tree model achieved 93.33% accuracy on the Iris test dataset. The confusion matrix and ROC curve show that the model performs well for classifying Iris flower species.
