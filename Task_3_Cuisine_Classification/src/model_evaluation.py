from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
import pandas as pd

def evaluate_model(model_name, y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred,
        average="weighted",
        zero_division=0
    )

    return {
        "Model": model_name,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1 Score": round(f1, 4)
    }


def compare_models(results):

    comparison_df = pd.DataFrame(results)

    return comparison_df.sort_values(
        by="F1 Score",
        ascending=False
    )


def generate_classification_report(y_true, y_pred):

    report = classification_report(
        y_true,
        y_pred,
        zero_division=0,
        output_dict=True
    )

    return pd.DataFrame(report).transpose()