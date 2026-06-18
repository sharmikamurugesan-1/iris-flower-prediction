# Day 2 Task: Predictive Modeling Using Machine Learning

## 1. Introduction

The objective of this project is to build a machine learning model that predicts outcomes from a dataset. The Iris flower dataset was selected because it is clean, balanced, and suitable for beginner-level classification.

This project predicts the species of an Iris flower using sepal length, sepal width, petal length, and petal width.

## 2. Problem Statement

Predict whether an Iris flower belongs to Setosa, Versicolor, or Virginica based on its flower measurements.

## 3. Dataset Description

The Iris dataset contains 150 rows and 5 columns.

| Column | Description |
|---|---|
| sepal length (cm) | Length of the sepal |
| sepal width (cm) | Width of the sepal |
| petal length (cm) | Length of the petal |
| petal width (cm) | Width of the petal |
| species | Target flower species |

The dataset has no missing values.

## 4. Data Preprocessing

The following preprocessing steps were completed:

- Loaded the dataset
- Checked null values
- Selected feature columns
- Encoded species labels
- Split the dataset into training and testing data

The dataset was split into 80% training data and 20% testing data.

## 5. Model Used

The model used in this project is a Decision Tree Classifier.

Decision Tree is a supervised machine learning algorithm used for classification and regression. It is simple to understand and suitable for this type of prediction task.

## 6. Results

The model was tested on 30 records.

| Metric | Value |
|---|---:|
| Training records | 120 |
| Testing records | 30 |
| Accuracy | 93.33% |

Confusion matrix:

```text
[[10  0  0]
 [ 0  9  1]
 [ 0  1  9]]
```

The model correctly classified all Setosa samples. It made only two errors between Versicolor and Virginica.

## 7. Conclusion

The Decision Tree model was successfully trained and tested on the Iris dataset. It achieved 93.33% accuracy, which shows that the model can classify Iris flower species effectively.

This project demonstrates data preprocessing, model training, model evaluation, confusion matrix visualization, and ROC curve visualization.
