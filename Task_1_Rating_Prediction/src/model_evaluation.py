import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

def evaluate_model(model, X_test, y_test):

    #generate predictions
    predictions = model.predict(X_test)

    #evaluation metrics
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    metrics = {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2 Score": round(r2, 4)
    }

    return predictions, metrics


def compare_models(linear_metrics, tree_metrics):

    results = pd.DataFrame([
        {
            "Model": "Linear Regression",
            **linear_metrics
        },
        {
            "Model": "Decision Tree",
            **tree_metrics
        }
    ])

    return results


def get_feature_importance(tree_model):

    #transformed feature names
    feature_names = (
        tree_model
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )

    #decision tree feature importance
    importance = (
        tree_model
        .named_steps["regressor"]
        .feature_importances_
    )

    #create DataFrame
    feature_importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    )

    return feature_importance