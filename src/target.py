from src.config import config
import pandas as pd

def target_validation(df, target_column, problem_type) ->None:
    """
    takes a dataframe, target column name and problem type as input
    checks if the problem type is valid
    ,checks for existanse of target column and that it is not empty
    and checks if the target column is numeric for regression problems
    """
    if problem_type not in config.PROBLEM_TYPES:
        raise ValueError(f"You asked for {problem_type} but Problem type must be one of: {', '.join(config.PROBLEM_TYPES)}.")

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in the dataset.\nAvailable columns: {list(df.columns)}")

    if df[target_column].isna().all():
        raise ValueError(f"Target column '{target_column}' contains only NaN values.")
    
    if problem_type == 'regression':
        if not pd.api.types.is_numeric_dtype(df[target_column]) or pd.api.types.is_bool_dtype(df[target_column]):
            raise ValueError(f"Target column '{target_column}' must be numeric and not boolean for regression problems.")
        
    if problem_type == 'classification':
        if df[target_column].nunique() <2:
            raise ValueError(f"Target column '{target_column}' must have at least 2 unique values for classification problems.")


def target_separation(df_original, target_column):
    """
    takes a dataframe and target column name as input
    drops rows with missing values in the target column and
    returns the features (x):dataframe and (y):target series
    """
    df = df_original.copy()
    df = df.dropna(subset=[target_column])
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y

#TO DO: add a problem suggestion function
