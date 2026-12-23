from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from src.outlier import OutlierRemover
from sklearn.model_selection import train_test_split
from src.config import config

def build_preprocessor(X):
    numerical_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()

    # Define the preprocessing steps for numerical and categorical features
    
    numerical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('outlier_handler', OutlierRemover()),
    ('scaler', RobustScaler())
    ])

    categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
    ('num', numerical_pipeline, numerical_features),
    ('cat', categorical_pipeline, categorical_features)
    ])
    return preprocessor

def  split_data(X,y, problem_type):
    """
    fucntion to split data into train, validation and test 
    Takes the examples and target column
    returns:
    X_train, X_val, X_test, y_train, y_val, y_test
    """
    if problem_type == 'regression':
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=config.VAL_SIZE, random_state=config.RANDOM_STATE
        )
        
    elif problem_type == 'classification':
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=config.VAL_SIZE, random_state=config.RANDOM_STATE, stratify=y_temp
        )
    else:
        raise ValueError("Invalid problem type. Choose 'regression' or 'classification'.")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


