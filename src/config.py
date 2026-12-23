import os
from pathlib import Path

project_root = Path(__file__).parent.parent

class Config:
    # Reproducibility - Critical for production!
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    VAL_SIZE = 0.2  #Validation set for tuning
    CV_FOLDS = 3
    N_JOBS = -1  # Use all available cores
    PROBLEM_TYPES = ["regression", "classification"]

    # Model directories - Organized project structure
    MODEL_DIR = "models"
    EXPERIMENT_DIR = "experiments"
    
    # Create directories if they don't exist
    os.makedirs(project_root / MODEL_DIR, exist_ok=True)
    os.makedirs(project_root / EXPERIMENT_DIR, exist_ok=True)

config = Config()

