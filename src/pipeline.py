from src.data_handle import data_loader
from src.target import target_validation, target_separation
from src.prep import build_preprocessor, split_data
from src.tracking import initialize_mlflow
from src.models import get_models
from src.train import train_all_models
from src.tuning import tune_top_models, compare_tuned_models, get_param_grids
from src.evaluation import evaluate_on_test
from src.save import save_model_package
import os
import joblib
from sklearn.preprocessing import LabelEncoder

def run_pipeline(file_path,target_column,problem_type,top_n = 2, n_iter=20, selected_models =None):
    """
    it takes a data file, a target column and a problem type,
    and runs the whole pipeline in order, from loading the data to saving the final model.

    """
    df = data_loader(file_path)

    target_validation(df,target_column,problem_type)

    X,y = target_separation(df,target_column)

    label_encoder = None
    if problem_type == "classification":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)

    initialize_mlflow()

    X_train,X_val,X_test,y_train,y_val,y_test = split_data(X,y,problem_type)

    preprocessor = build_preprocessor(X_train)
    X_train_p = preprocessor.fit_transform(X_train)
    X_val_p = preprocessor.transform(X_val)
    X_test_p = preprocessor.transform(X_test)

    models = get_models(problem_type,selected_models)

    grids = get_param_grids(problem_type)

    if not any(name in grids for name in models):
        raise ValueError(f"None of the selected models can be tuned. Select at least one of: {list(grids)}")
    
    results_df, trained_models = train_all_models(models, X_train_p, X_val_p, y_train, y_val, problem_type)

    if not trained_models:
        raise RuntimeError("All models failed during training.")

    tuned_results = tune_top_models(results_df, models, X_train_p, y_train, problem_type, top_n, n_iter)

    
    comparison_df, best_model_name = compare_tuned_models(tuned_results, results_df, X_val_p, y_val, problem_type)
    best_model = tuned_results[best_model_name]['best_estimator']

    test_metrics = evaluate_on_test(best_model, X_test_p, y_test, problem_type)
    
    model_dir = save_model_package(best_model, best_model_name, preprocessor, test_metrics, comparison_df, X_train, X_val, X_test, target_column, problem_type)

    if label_encoder is not None:
        joblib.dump(label_encoder, os.path.join(model_dir, "label_encoder.joblib"))

    return {
        'results_df': results_df,
        'comparison_df': comparison_df,
        'best_model_name': best_model_name,
        'test_metrics': test_metrics,
        'model_dir': model_dir,
        'label_encoder': label_encoder,
    }