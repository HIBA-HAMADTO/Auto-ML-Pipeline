import mlflow
from src.config import config
import os

# Initialize MLflow
def initialize_mlflow():
    os.environ['MLFLOW_ALLOW_FILE_STORE'] = 'true'
    mlflow.set_tracking_uri(f"file://{os.path.abspath(config.EXPERIMENT_DIR)}")
    experiment_name = "automl"
    mlflow.set_experiment(experiment_name)

