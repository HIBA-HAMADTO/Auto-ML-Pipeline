import mlflow
from sklearn.model_selection import RandomizedSearchCV
from src.config import config
import  mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, f1_score

def get_param_grids(problem_type):
    """
    A function that returns the model name and the settings for hyper parameter tuning
    Args:
    problem type: 'regression' or 'classification'
    Returns: 
    param_grid (dict): model -> settings
    """
    if problem_type == 'regression':
        # Define comprehensive hyperparameter grids
        param_grids = {
            'Lasso Regression': {'alpha': [0.001, 0.01, 0.1, 1, 10]},

            'ElasticNet': {'alpha':[0.001, 0.01, 0.1, 1], 
                'l1_ratio': [0.2, 0.5, 0.8]
            },

            'Random Forest': {
                'n_estimators': [50, 100, 200, 300],  # Number of trees
                'max_depth': [None, 10, 20, 30],       # Tree depth
                'min_samples_split': [2, 5, 10],       # Minimum samples to split
                'min_samples_leaf': [1, 2, 4],         # Minimum samples per leaf
                'max_features': [1.0 ,'sqrt', 'log2']  # Features to consider for splits
            },

            'Gradient Boosting': {
                'n_estimators': [50, 100, 200],        # Number of boosting stages
                'learning_rate': [0.01, 0.05, 0.1, 0.2],  # Step size shrinkage
                'max_depth': [3, 4, 5, 6],             # Maximum depth per tree
                'min_samples_split': [2, 5, 10],       # Minimum samples to split
                'subsample': [0.8, 0.9, 1.0]           # Fraction of samples for fitting
            },

            'Ridge Regression': {
                'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],  # Regularization strength
                'solver': ['auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg', 'sag', 'saga']  # Algorithm
            },

            'Voting Ensemble': {
                'ridge__alpha': [0.1, 1.0, 10.0],
                'rf__n_estimators': [50, 100],
                'rf__max_depth': [10, 20],
                'gb__n_estimators': [50, 100],
                'gb__learning_rate': [0.05, 0.1]
            }
        }

    else:
        param_grids = {
        'Random Forest': {
            'n_estimators': [100, 200, 300],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        },
    
        'Gradient Boosting': {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'max_depth': [3, 4, 5, 6],
            'min_samples_split': [2, 5, 10],
            'subsample': [0.8, 0.9, 1.0]
        },
    
        'Logistic Regression': {
            'C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        },

        'Decision Tree': {'max_depth': [3, 5, 10, 20, None],
            'min_samples_split': [2, 5, 10]
        },

        'AdaBoost': {'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 1]
        },

        'K-Nearest Neighbors': {'n_neighbors': [3, 5, 7, 11],
            'weights': ['uniform', 'distance']
        }
    }
    return param_grids

def tune_top_models(results_df, models, X_train_p, y_train, problem_type, top_n=2, n_iter=20):
    """
    tune the best models from comparison table
    Args:
        results_df (pd.DataFrame): comparison table, sorted best first.
        models (dict): model name -> model object.
        X_train_p: processed training features.
        y_train: training target.
        problem_type (str): 'regression' or 'classification'.
        top_n (int): how many models to tune.
        n_iter (int): how many random settings to try per model.
    Returns:
        dict: model name -> best_estimator, best_params, best_score.
    """
    param_grid = get_param_grids(problem_type)

    scoring = 'r2' if problem_type == 'regression' else 'accuracy'
    tuned_results = {}

    for model_name in results_df.index:
        if len(tuned_results) >= top_n:
            break
        if model_name not in param_grid:
            continue
        
        with mlflow.start_run(run_name=f"{model_name}_tuned"):
            search = RandomizedSearchCV(
                        estimator=models[model_name],
                        param_distributions=param_grid[model_name],
                        n_iter=n_iter,
                        cv=config.CV_FOLDS,
                        scoring=scoring,
                        n_jobs=config.N_JOBS,
                        random_state=config.RANDOM_STATE,
                        verbose=1
                        )
            search.fit(X_train_p, y_train)

            mlflow.log_params(search.best_params_)
            mlflow.log_metric(f"best_cv_{scoring}", search.best_score_)

            tuned_results[model_name] = {
                'best_estimator': search.best_estimator_,
                'best_params': search.best_params_,
                'best_score': search.best_score_,
            }

            TRUSTED_TYPES = [
                "sklearn.tree._tree.Tree",
                "sklearn.utils._bunch.Bunch",
                "sklearn.neighbors._kd_tree.KDTree",
                "sklearn.neighbors._ball_tree.BallTree",
                "sklearn.metrics._dist_metrics.EuclideanDistance64",
                "sklearn.metrics._dist_metrics.ManhattanDistance64",
            ]
            
            mlflow.sklearn.log_model(
                search.best_estimator_,
                name="tuned_model",
                skops_trusted_types=TRUSTED_TYPES
            )
    return tuned_results

def compare_tuned_models(tuned_results, results_df, X_val_p, y_val, problem_type):
    """
    Compare tuned models with their untuned versions on the validation set.
    Args:
        tuned_results (dict): output of tune_top_models.
        results_df (pd.DataFrame): the untuned comparison table.
        X_val_p: processed validation features.
        y_val: validation target.
        problem_type (str): 'regression' or 'classification'.
    Returns:
        comparison_df (pd.DataFrame): untuned vs tuned scores, best first.
        best_model_name (str): name of the best tuned model.
    """
    metric = 'val_r2' if problem_type == 'regression' else 'val_accuracy'
    comparison_records = []
    for model_name in tuned_results:
        record = {
        'Model': model_name,
        'Untuned Score': results_df.loc[model_name,metric],
        'Tuned Score': tuned_results[model_name]['best_estimator'].score(X_val_p, y_val)
        }
        comparison_records.append(record)

    comparison_df = pd.DataFrame(comparison_records).set_index('Model')
    comparison_df['Improvement'] = comparison_df['Tuned Score'] - comparison_df['Untuned Score']
    comparison_df = comparison_df.sort_values('Tuned Score', ascending=False)
    best_model_name = comparison_df.index[0]

    return comparison_df, best_model_name