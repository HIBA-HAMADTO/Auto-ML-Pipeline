import os
import json
import joblib
from datetime import datetime
from src.config import config

def save_model_package(best_model, best_model_name, preprocessor,
                       test_metrics, comparison_df,
                       X_train, X_val, X_test, target_col, problem_type):
    """
    Save the final model and everything needed to reuse it in a versioned folder.

    Creates models/v1_<timestamp>/ containing best_model.pkl, preprocessor.pkl,
    model_card.json (scores, data info, hyperparameters) and requirements.json.

    Args:
        best_model: fitted final model.
        best_model_name (str): name of the model, e.g. 'Random Forest'.
        preprocessor: fitted preprocessing pipeline.
        test_metrics (dict): output of evaluate_on_test.
        comparison_df (pd.DataFrame): output of compare_tuned_models.
        X_train, X_val, X_test (pd.DataFrame): original data before preprocessing, used for the model card's feature names and sample counts.
        target_col (str): name of the target column.
        problem_type (str): 'regression' or 'classification'.
    Returns:
        str: path of the folder the model was saved in.
    """
    # === Create model version with timestamp ===
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_version = f"v1_{timestamp}"
    model_save_dir = os.path.join(config.MODEL_DIR, model_version)
    os.makedirs(model_save_dir, exist_ok=True)

    # === Save final model ===
    model_path = os.path.join(model_save_dir, 'best_model.pkl')
    joblib.dump(best_model, model_path)

    # === Save preprocessing pipeline ===
    pipeline_path = os.path.join(model_save_dir, 'preprocessor.pkl')
    joblib.dump(preprocessor, pipeline_path)

    # === Model card ===
    model_card = {
        'model_name': best_model_name,
        'model_version': model_version,
        'timestamp': timestamp,
        'target': target_col,
        'problem_type': problem_type,
        'performance': {
            **{name: float(value) for name, value in test_metrics.items()},
            'val_score': float(comparison_df.loc[best_model_name, 'Tuned Score']),
        },
        'data_info': {
            'total_samples': int(len(X_train) + len(X_val) + len(X_test)),
            'train_samples': int(len(X_train)),
            'val_samples': int(len(X_val)),
            'test_samples': int(len(X_test)),
            'n_features': int(X_train.shape[1]),
            'feature_names': list(X_train.columns),
        },
        'model_config': {
            'model_class': best_model_name,
            'hyperparameters': best_model.get_params(),
        },
        'preprocessing': {
            'steps': [
                'Drop unusable columns',
                'OutlierRemover (IQR method)',
                'Missing value handling and scaling (preprocessor)',
            ],
        },
        'deployment': {
            'status': 'Ready for Production',
            'recommendations': [
                'Monitor prediction errors in production',
                'Retrain periodically with new data',
            ],
        },
    }
    card_path = os.path.join(model_save_dir, 'model_card.json')
    with open(card_path, 'w') as f:
        json.dump(model_card, f, indent=2, default=str)

    # === Deployment requirements ===
    requirements = {
        'python': '3.8+',
        'packages': {
            'scikit-learn': '1.0+',
            'numpy': '1.20+',
            'pandas': '1.3+',
            'joblib': '1.0+',
        },
    }
    req_path = os.path.join(model_save_dir, 'requirements.json')
    with open(req_path, 'w') as f:
        json.dump(requirements, f, indent=2)

    return model_save_dir

