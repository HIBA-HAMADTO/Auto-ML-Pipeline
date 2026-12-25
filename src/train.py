
import time
import warnings

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

from src.config import config


def calculate_roc_auc(model, X_val, y_val):
    """
    Calculate ROC-AUC for binary or multiclass classification.
    Returns None if the metric cannot be calculated.
    """

    try:
        classes = model.classes_

        if len(classes) < 2:
            return None

        if hasattr(model, "predict_proba"):
            y_scores = model.predict_proba(X_val)

        elif hasattr(model, "decision_function"):
            y_scores = model.decision_function(X_val)

        else:
            return None

        if len(classes) == 2:
            if y_scores.ndim == 2:
                y_scores = y_scores[:, 1]

            return roc_auc_score(y_val, y_scores)

        # Multiclass ROC-AUC requires probability scores.
        if not hasattr(model, "predict_proba"):
            return None

        return roc_auc_score(
            y_val,
            y_scores,
            labels=classes,
            multi_class="ovr",
            average="weighted"
        )

    except (ValueError, TypeError, AttributeError):
        return None


def calculate_cv(model, X_train, y_train, problem_type):
    """
    Perform cross-validation and return mean and standard deviation.
    """

    cv_folds = getattr(config, "CV_FOLDS", 5)
    n_jobs = getattr(config, "N_JOBS", -1)

    # Adjust folds for small datasets.
    cv_folds = min(cv_folds, len(X_train))

    if problem_type == "classification":
        class_counts = pd.Series(y_train).value_counts()

        if len(class_counts) < 2:
            return np.nan, np.nan

        cv_folds = min(cv_folds, class_counts.min())
        scoring = "f1_weighted"

    else:
        scoring = "r2"

    if cv_folds < 2:
        return np.nan, np.nan

    try:
        cv_scores = cross_val_score(
            clone(model),
            X_train,
            y_train,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=n_jobs,
            error_score=np.nan
        )

        valid_scores = cv_scores[np.isfinite(cv_scores)]

        if len(valid_scores) == 0:
            return np.nan, np.nan

        return valid_scores.mean(), valid_scores.std()

    except Exception as error:
        warnings.warn(f"Cross-validation failed: {error}")
        return np.nan, np.nan


def train_and_evaluate_model(
    model,
    X_train,
    X_val,
    y_train,
    y_val,
    problem_type,
    model_name
):
    """
    Train and evaluate a model, then log results to MLflow.

    Returns:
        metrics (dict): Evaluation metrics.
        model: Trained model.
    """

    with mlflow.start_run(run_name=model_name):

        # 1. Model Training
        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        # 2. Predictions
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)

        metrics = {
            "training_time": training_time
        }

        # 3. Regression Evaluation
        if problem_type == "regression":

            metrics.update({
                "train_rmse": np.sqrt(
                    mean_squared_error(y_train, y_train_pred)
                ),
                "val_rmse": np.sqrt(
                    mean_squared_error(y_val, y_val_pred)
                ),
                "train_r2": r2_score(y_train, y_train_pred),
                "val_r2": r2_score(y_val, y_val_pred),
                "train_mae": mean_absolute_error(
                    y_train, y_train_pred
                ),
                "val_mae": mean_absolute_error(
                    y_val, y_val_pred
                ),
            })

            metrics["overfitting_gap"] = (
                metrics["train_r2"] - metrics["val_r2"]
            )

        # 4. Classification Evaluation
        elif problem_type == "classification":

            metrics.update({
                "train_accuracy": accuracy_score(
                    y_train, y_train_pred
                ),
                "val_accuracy": accuracy_score(
                    y_val, y_val_pred
                ),

                "train_precision": precision_score(
                    y_train,
                    y_train_pred,
                    average="weighted",
                    zero_division=0
                ),
                "val_precision": precision_score(
                    y_val,
                    y_val_pred,
                    average="weighted",
                    zero_division=0
                ),

                "train_recall": recall_score(
                    y_train,
                    y_train_pred,
                    average="weighted",
                    zero_division=0
                ),
                "val_recall": recall_score(
                    y_val,
                    y_val_pred,
                    average="weighted",
                    zero_division=0
                ),

                "train_f1": f1_score(
                    y_train,
                    y_train_pred,
                    average="weighted",
                    zero_division=0
                ),
                "val_f1": f1_score(
                    y_val,
                    y_val_pred,
                    average="weighted",
                    zero_division=0
                ),
            })

            metrics["overfitting_gap"] = (
                metrics["train_accuracy"] -
                metrics["val_accuracy"]
            )

            # ROC-AUC
            roc_auc = calculate_roc_auc(
                model, X_val, y_val
            )

            if roc_auc is not None:
                metrics["val_roc_auc"] = roc_auc

        else:
            raise ValueError(
                "problem_type must be 'regression' or 'classification'"
            )

        # 5. Cross-validation
        cv_mean, cv_std = calculate_cv(
            model,
            X_train,
            y_train,
            problem_type
        )

        scoring_name = (
            "r2" if problem_type == "regression"
            else "f1_weighted"
        )

        metrics[f"cv_{scoring_name}_mean"] = cv_mean
        metrics[f"cv_{scoring_name}_std"] = cv_std

        # 6. MLflow Logging

        # Convert model parameters to strings for safe logging.
        params = {
            key: str(value)
            for key, value in model.get_params().items()
        }

        mlflow.log_params(params)

        # MLflow does not accept NaN or infinite metric values.
        valid_metrics = {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float, np.integer, np.floating))
            and np.isfinite(value)
        }

        mlflow.log_metrics(valid_metrics)
        
        TRUSTED_TYPES = [
            "sklearn.tree._tree.Tree",
            "sklearn.utils._bunch.Bunch",
            "sklearn.neighbors._kd_tree.KDTree",
            "sklearn.neighbors._ball_tree.BallTree",
            "sklearn.metrics._dist_metrics.EuclideanDistance64",
            "sklearn.metrics._dist_metrics.ManhattanDistance64",
        ]
        
        # Save trained model
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=TRUSTED_TYPES
        )

    return metrics, model


def train_all_models(
    models,
    X_train,
    X_val,
    y_train,
    y_val,
    problem_type
):
    """
    Train and evaluate all available models.

    A failed model does not stop the remaining models.

    Returns:
        results_df: Comparison dataframe.
        trained_models: Successfully trained models.
    """

    results = {}
    trained_models = {}

    for name, model in models.items():

        try:
            print(f"Training {name}...")

            metrics, trained_model = train_and_evaluate_model(
                model,
                X_train,
                X_val,
                y_train,
                y_val,
                problem_type,
                name
            )

            results[name] = metrics
            trained_models[name] = trained_model

            print(f"{name} completed successfully.")

        except Exception as error:

            print(f"Error training {name}: {error}")

            results[name] = {
                "error": str(error)
            }

    # Create results dataframe
    results_df = pd.DataFrame(results).T

    if problem_type == "regression":
        sort_column = "val_r2"

    else:
        sort_column = "val_f1"

    if sort_column in results_df.columns:
        results_df = results_df.sort_values(
            sort_column,
            ascending=False,
            na_position="last"
        )

    return results_df, trained_models


def plot_model_comparison(results_df, problem_type):
    """
    Visualize model performance and comparison.
    """

    if results_df.empty:
        raise ValueError("No model results available to plot.")

    models_ordered = results_df.index.astype(str)
    x = np.arange(len(models_ordered))
    width = 0.35

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 12)
    )

    def format_axis(ax):
        ax.set_xticks(x)
        ax.set_xticklabels(
            models_ordered,
            rotation=45,
            ha="right"
        )
        ax.grid(True, alpha=0.3, axis="y")

    # =====================================
    # REGRESSION
    # =====================================

    if problem_type == "regression":

        # 1. R2 Comparison
        if {"train_r2", "val_r2"}.issubset(results_df.columns):

            axes[0, 0].bar(
                x - width / 2,
                results_df["train_r2"],
                width,
                label="Train R2"
            )

            axes[0, 0].bar(
                x + width / 2,
                results_df["val_r2"],
                width,
                label="Validation R2"
            )

            axes[0, 0].set_ylabel("R2 Score")
            axes[0, 0].set_title("Training vs Validation R2")
            axes[0, 0].legend()
            format_axis(axes[0, 0])

        # 2. Overfitting Analysis
        if "overfitting_gap" in results_df.columns:

            axes[0, 1].bar(
                x,
                results_df["overfitting_gap"]
            )

            axes[0, 1].axhline(
                y=0.1,
                linestyle="--",
                label="Reference threshold"
            )

            axes[0, 1].set_ylabel("R2 Gap")
            axes[0, 1].set_title("Overfitting Analysis")
            axes[0, 1].legend()
            format_axis(axes[0, 1])

        # 3. Cross-validation
        cv_column = "cv_r2_mean"
        std_column = "cv_r2_std"

        if cv_column in results_df.columns:

            axes[1, 0].bar(
                x,
                results_df[cv_column],
                yerr=results_df.get(
                    std_column,
                    pd.Series(np.nan, index=results_df.index)
                ),
                capsize=5
            )

            axes[1, 0].set_ylabel("CV R2")
            axes[1, 0].set_title("Cross-validation Performance")
            format_axis(axes[1, 0])

        # 4. Training Time
        if "training_time" in results_df.columns:

            axes[1, 1].bar(
                x,
                results_df["training_time"]
            )

            axes[1, 1].set_ylabel("Seconds")
            axes[1, 1].set_title("Training Time")
            format_axis(axes[1, 1])

    # =====================================
    # CLASSIFICATION
    # =====================================

    elif problem_type == "classification":

        # 1. Accuracy Comparison
        if {
            "train_accuracy",
            "val_accuracy"
        }.issubset(results_df.columns):

            axes[0, 0].bar(
                x - width / 2,
                results_df["train_accuracy"],
                width,
                label="Train Accuracy"
            )

            axes[0, 0].bar(
                x + width / 2,
                results_df["val_accuracy"],
                width,
                label="Validation Accuracy"
            )

            axes[0, 0].set_ylabel("Accuracy")
            axes[0, 0].set_title("Training vs Validation Accuracy")
            axes[0, 0].legend()
            format_axis(axes[0, 0])

        # 2. F1 Score
        if "val_f1" in results_df.columns:

            axes[0, 1].bar(
                x,
                results_df["val_f1"]
            )

            axes[0, 1].set_ylabel("F1 Score")
            axes[0, 1].set_title("Validation F1 Comparison")
            format_axis(axes[0, 1])

        # 3. Training Time
        if "training_time" in results_df.columns:

            axes[1, 0].bar(
                x,
                results_df["training_time"]
            )

            axes[1, 0].set_ylabel("Seconds")
            axes[1, 0].set_title("Training Time")
            format_axis(axes[1, 0])

        # 4. ROC-AUC
        if "val_roc_auc" in results_df.columns:

            roc_df = results_df["val_roc_auc"].dropna()

            if not roc_df.empty:

                roc_x = np.arange(len(roc_df))

                axes[1, 1].bar(
                    roc_x,
                    roc_df.values
                )

                axes[1, 1].set_xticks(roc_x)
                axes[1, 1].set_xticklabels(
                    roc_df.index.astype(str),
                    rotation=45,
                    ha="right"
                )

                axes[1, 1].set_ylabel("ROC-AUC")
                axes[1, 1].set_title("ROC-AUC Comparison")
                axes[1, 1].grid(True, alpha=0.3, axis="y")

            else:
                axes[1, 1].axis("off")

        else:
            axes[1, 1].axis("off")

    else:
        raise ValueError(
            "problem_type must be 'regression' or 'classification'"
        )

    plt.tight_layout()

    return fig
