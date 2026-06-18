"""
Iris Flower Prediction Using Decision Tree

Day 2 Task: Predictive Modeling Using Machine Learning

This script loads the Iris dataset, trains a Decision Tree classifier,
evaluates the model, and saves result visualizations.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results"
RANDOM_STATE = 42


def load_dataset():
    iris = load_iris()
    data = pd.DataFrame(iris.data, columns=iris.feature_names)
    data["species"] = [iris.target_names[target] for target in iris.target]

    DATASET_DIR.mkdir(exist_ok=True)
    data.to_csv(DATASET_DIR / "iris_dataset.csv", index=False)

    return data, list(iris.target_names)


def save_confusion_matrix(cm, class_names):
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Decision Tree Confusion Matrix")
    plt.xlabel("Predicted Species")
    plt.ylabel("Actual Species")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix_heatmap.png", dpi=200)
    plt.close()


def save_roc_curve(model, x_test, y_test, class_names):
    y_test_binary = label_binarize(y_test, classes=[0, 1, 2])
    y_score = model.predict_proba(x_test)

    plt.figure(figsize=(7, 5))
    for class_index, class_name in enumerate(class_names):
        false_positive_rate, true_positive_rate, _ = roc_curve(
            y_test_binary[:, class_index],
            y_score[:, class_index],
        )
        roc_auc = auc(false_positive_rate, true_positive_rate)
        plt.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{class_name} AUC = {roc_auc:.2f}",
        )

    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    plt.title("Decision Tree ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "roc_curve.png", dpi=200)
    plt.close()


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    data, class_names = load_dataset()

    print("Dataset shape:", data.shape)
    print("\nNull values:")
    print(data.isnull().sum())

    x = data.drop(columns=["species"])
    y = pd.Categorical(data["species"], categories=class_names).codes

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = DecisionTreeClassifier(random_state=RANDOM_STATE)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names)

    results_text = "\n".join(
        [
            "Day 2 Predictive Modeling Results",
            "=================================",
            "",
            "Problem Statement:",
            "Predict the Iris flower species based on sepal and petal measurements.",
            "",
            f"Dataset Shape: {data.shape[0]} rows and {data.shape[1]} columns",
            f"Training Records: {len(x_train)}",
            f"Testing Records: {len(x_test)}",
            "",
            f"Accuracy: {accuracy:.2%}",
            "",
            "Confusion Matrix:",
            str(cm),
            "",
            "Classification Report:",
            report,
        ]
    )

    print("\n" + results_text)
    (RESULTS_DIR / "model_results.txt").write_text(results_text, encoding="utf-8")

    save_confusion_matrix(cm, class_names)
    save_roc_curve(model, x_test, y_test, class_names)


if __name__ == "__main__":
    main()
