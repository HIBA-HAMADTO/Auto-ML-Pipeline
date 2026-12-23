import numpy as np 
from sklearn.metrics import (
    r2_score, mean_squared_error,mean_absolute_error,
    accuracy_score,precision_score,recall_score,
    f1_score,roc_auc_score)

def evaluate_on_test(best_model, X_test_p,y_test,problem_type):
    """checks the final best_model on the test set,
    Args:
        best_model: the best_model to evaluate
        X_test_p: the processed test set.
        y_test: the true target values.
        problem_type: 'regression' or 'classification'
    Returns:
    dict: test_metrics (r2, rmse, mae for regression; accuracy, precision, recall, f1 ,roc auc for classification).
    """

    y_test_pred = best_model.predict(X_test_p)

    if problem_type == 'regression':
        test_r2 = r2_score(y_test, y_test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        test_mae = mean_absolute_error(y_test, y_test_pred)
        metrics = {'test_r2': test_r2, 'test_rmse': test_rmse, 'test_mae': test_mae}

    else:
        y_test_proba = best_model.predict_proba(X_test_p)[:, 1]
        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred)
        test_recall = recall_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        test_roc_auc = roc_auc_score(y_test, y_test_proba)
        metrics = {
            'test_accuracy': test_accuracy,
            'test_precision': test_precision,
            'test_recall': test_recall,
            'test_f1': test_f1,
            'test_roc_auc': test_roc_auc,
        }

    return metrics


    
