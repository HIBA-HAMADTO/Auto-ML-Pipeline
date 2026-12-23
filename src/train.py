import mlflow
import mlflow.sklearn
import time
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from os import name
from sklearn.model_selection import cross_val_score
from src.config import config

def train_and_evaluate_model(model, X_train, X_val, y_train, y_val, problem_type, model_name):
    """
    Train and evaluate a given model, log metrics and parameters to MLflow.
    Args:
        model: The machine learning model to be trained.
        X_train: Training features.
        X_val: Validation features.
        y_train: Training labels.
        y_val: Validation labels.
        problem_type (str): The type of machine learning problem ('regression' or 'classification').
        model_name (str): Name of the model for logging purposes.
    Returns:
        dict: A dictionary containing evaluation metrics.
    """

    # Start MLflow run for experiment tracking
    with mlflow.start_run(run_name=model_name):
        # Train model with timing
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time

        #Prediction for training and validation sets
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)

        # Model performance evaluation
        if problem_type == 'regression':
            from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
            
            metrics = {
                    'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
                    'val_rmse': np.sqrt(mean_squared_error(y_val, y_val_pred)),
                    'train_r2': r2_score(y_train, y_train_pred),
                    'val_r2': r2_score(y_val, y_val_pred),
                    'train_mae': mean_absolute_error(y_train, y_train_pred),
                    'val_mae': mean_absolute_error(y_val, y_val_pred),
                    'training_time': training_time,
                    'overfitting_gap': r2_score(y_train, y_train_pred) - r2_score(y_val, y_val_pred)
            }
            scoring = 'r2'

        else:
            #for classification problems
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

            metrics = {
                'train_accuracy': accuracy_score(y_train, y_train_pred),
                'val_accuracy': accuracy_score(y_val, y_val_pred),
                'train_precision': precision_score(y_train, y_train_pred,average='weighted', zero_division=0),                        
                'val_precision': precision_score(y_val, y_val_pred,average='weighted', zero_division=0),
                'train_recall': recall_score(y_train, y_train_pred,average='weighted', zero_division=0),
                'val_recall': recall_score(y_val, y_val_pred,average='weighted', zero_division=0),
                'train_f1': f1_score(y_train, y_train_pred,average='weighted', zero_division=0),
                'val_f1': f1_score(y_val, y_val_pred,average='weighted', zero_division=0),
                'training_time': training_time,
                'overfitting_gap': accuracy_score(y_train, y_train_pred) - accuracy_score(y_val, y_val_pred)
            }
            scoring = 'accuracy'

        # Log to mlflow
        mlflow.log_params(model.get_params())
        mlflow.log_metrics({k: v for k, v in metrics.items() if k != 'training_time'})
        mlflow.sklearn.log_model(
            model,
            name = "model",
            skops_trusted_types=[
                "sklearn.tree._tree.Tree",
                "sklearn.utils._bunch.Bunch",
                "sklearn.metrics._dist_metrics.EuclideanDistance64",
                "sklearn.neighbors._kd_tree.KDTree",
            ],  
        )      
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, 
                cv=config.CV_FOLDS, scoring=scoring, 
                n_jobs=config.N_JOBS
        )

        metrics['cv_' + scoring + '_mean'] = cv_scores.mean()
        metrics['cv_' + scoring + '_std'] = cv_scores.std()
        mlflow.log_metrics({
            'cv_' + scoring + '_mean': metrics['cv_' + scoring + '_mean'],
            'cv_' + scoring + '_std': metrics['cv_' + scoring + '_std']
        })
    return metrics, model

def train_all_models(models, X_train, X_val, y_train, y_val, problem_type):
    """
    Train and evaluate all models
    Args:
        models (dict): A dictionary of models to be trained.
        X_train: Training features.
        X_val: Validation features.
        y_train: Training labels.
        y_val: Validation labels.
        problem_type (str): The type of machine learning problem ('regression' or 'classification').
        Returns:
            results_df (pd.DataFrame): A dictionary containing evaluation metrics for all models.
            trained_models (dict): A dictionary containing the trained models.
    """
    results = {}
    trained_models = {}
    for name, model in models.items():
        metrics, trained_model = train_and_evaluate_model(
            model, X_train, X_val, y_train, y_val, problem_type, name
            )
        results[name] = metrics
        trained_models[name] = trained_model

    # Create comprehensive results dataframe
    results_df = pd.DataFrame(results).T
    if problem_type == 'regression':
        sort_column = 'val_r2'
    else:
        sort_column = 'val_accuracy'
    results_df = results_df.sort_values(sort_column, ascending=False)

    return results_df,trained_models

def plot_model_comparison(results_df,problem_type):
    if problem_type == 'regression':
        # Comprehensive visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. R² Comparison
        models_ordered = results_df.index
        val_r2 = results_df['val_r2']
        train_r2 = results_df['train_r2']

        x = np.arange(len(models_ordered))
        width = 0.35

        axes[0, 0].bar(x - width/2, train_r2, width, label='Train R²', alpha=0.7, color='skyblue')
        axes[0, 0].bar(x + width/2, val_r2, width, label='Val R²', alpha=0.7, color='lightcoral')
        axes[0, 0].set_xlabel('Models')
        axes[0, 0].set_ylabel('R² Score')
        axes[0, 0].set_title('Training vs Validation Performance\n(Gap indicates overfitting)')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(models_ordered, rotation=45, ha='right')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)


        # 2. Overfitting Analysis
        overfitting_gaps = results_df['overfitting_gap']
        colors = ['red' if gap > 0.1 else 'green' for gap in overfitting_gaps]
        axes[0, 1].bar(models_ordered, overfitting_gaps, color=colors, alpha=0.7)
        axes[0, 1].axhline(y=0.1, color='red', linestyle='--', alpha=0.8, label='Overfitting Threshold')
        axes[0, 1].set_xlabel('Models')
        axes[0, 1].set_ylabel('Overfitting Gap (Train R² - Val R²)')
        axes[0, 1].set_title('Overfitting Detection\n(Red = potential overfitting)')
        axes[0, 1].set_xticklabels(models_ordered, rotation=45, ha='right')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)


        # 3. Cross-Validation Stability
        cv_means = results_df['cv_r2_mean']
        cv_stds = results_df['cv_r2_std']
        axes[1, 0].bar(models_ordered, cv_means, yerr=cv_stds, capsize=5, alpha=0.7, color='lightgreen')
        axes[1, 0].set_xlabel('Models')
        axes[1, 0].set_ylabel('CV R² Score')
        axes[1, 0].set_title('Cross-Validation Performance\n(Error bars = 1 standard deviation)')
        axes[1, 0].set_xticklabels(models_ordered, rotation=45, ha='right')
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Computational Efficiency
        training_times = results_df['training_time']
        axes[1, 1].bar(models_ordered, training_times, alpha=0.7, color='orange')
        axes[1, 1].set_xlabel('Models')
        axes[1, 1].set_ylabel('Training Time (seconds)')
        axes[1, 1].set_title('Computational Efficiency\n(Important for large datasets)')
        axes[1, 1].set_xticklabels(models_ordered, rotation=45, ha='right')
        axes[1, 1].grid(True, alpha=0.3)
     

    else:

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        models_ordered = results_df.index
        val_acc = results_df['val_accuracy']
        train_acc = results_df['train_accuracy'] 

        x = np.arange(len(models_ordered))
        width = 0.35
        axes[0, 0].bar(x - width/2, train_acc, width, label='Train Accuracy', alpha=0.7, color='skyblue')
        axes[0, 0].bar(x + width/2, val_acc, width, label='Val Accuracy', alpha=0.7, color='lightcoral')
        axes[0, 0].set_xlabel('Models')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Training vs Validation Accuracy\n(Gap indicates overfitting)')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(models_ordered, rotation=45, ha='right')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 2. F1-Score Comparison
        val_f1 = results_df['val_f1']
        axes[0, 1].bar(models_ordered, val_f1, alpha=0.7, color='lightgreen')
        axes[0, 1].set_xlabel('Models')
        axes[0, 1].set_ylabel('F1-Score')
        axes[0, 1].set_title('Validation F1-Score Comparison\n(Higher is better)')
        axes[0, 1].set_xticklabels(models_ordered, rotation=45, ha='right')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Training Time Comparison
        training_times = results_df['training_time']
        axes[1, 0].bar(models_ordered, training_times, alpha=0.7, color='orange')
        axes[1, 0].set_xlabel('Models')
        axes[1, 0].set_ylabel('Training Time (seconds)')
        axes[1, 0].set_title('Computational Efficiency\n(Important for large datasets)')
        axes[1, 0].set_xticklabels(models_ordered, rotation=45, ha='right')
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].axis('off')
        # 4. ROC-AUC Comparison (if available)
        # roc_auc_scores = []
        # model_names_roc = []
        # for model_name in models_ordered:
        #     if 'val_roc_auc' in results[model_name]:
        #         roc_auc_scores.append(results[model_name]['val_roc_auc'])
        #         model_names_roc.append(model_name)
        #     if roc_auc_scores:
        # x_roc = np.arange(len(model_names_roc))
        # axes[1, 1].bar(model_names_roc, roc_auc_scores, alpha=0.7, color='purple')
        # axes[1, 1].set_xlabel('Models')
        # axes[1, 1].set_ylabel('ROC-AUC Score')
        # axes[1, 1].set_title('ROC-AUC Comparison\n(Higher is better)')
        # axes[1, 1].set_xticklabels(model_names_roc, rotation=45, ha='right')
        # axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    return plt.gcf()