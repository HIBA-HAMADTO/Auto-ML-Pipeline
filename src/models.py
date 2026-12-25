
from src.config import config


def get_models(problem_type,selected = None):
    """
    function to return a dictionary of models based on the problem type.
    Args:
        problem_type (str): The type of machine learning problem ('regression' or 'classification').
        selected (list[str] | None): Optional subset of model names to return.
    Returns:
        dict: A dictionary containing model names as keys and model instances as values.
    """
    if problem_type == 'regression':
        from sklearn.linear_model import (
            LinearRegression,
            Ridge,
            Lasso,
            ElasticNet
            )
        from sklearn.ensemble import (
            RandomForestRegressor,
            GradientBoostingRegressor,
            VotingRegressor
            )
        from sklearn.svm import SVR

        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(random_state=config.RANDOM_STATE),
            'Lasso Regression': Lasso(random_state=config.RANDOM_STATE),
            'ElasticNet': ElasticNet(random_state=config.RANDOM_STATE),  # NEW: Combines L1 + L2
            'Random Forest': RandomForestRegressor(random_state=config.RANDOM_STATE, n_jobs=config.N_JOBS),
            'Gradient Boosting': GradientBoostingRegressor(random_state=config.RANDOM_STATE),  # NEW: Sequential learning
            'Support Vector Regression': SVR()
        }
        voting_ensemble = VotingRegressor([
        ('ridge', Ridge(random_state=config.RANDOM_STATE)),
        ('rf', RandomForestRegressor(random_state=config.RANDOM_STATE, n_jobs=config.N_JOBS)),
        ('gb', GradientBoostingRegressor(random_state=config.RANDOM_STATE))
        ])
        models['Voting Ensemble'] = voting_ensemble


    else:
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import (
            RandomForestClassifier,
            GradientBoostingClassifier,
            AdaBoostClassifier,
            VotingClassifier
        )
        from sklearn.svm import SVC
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.neighbors import KNeighborsClassifier
        models = {
            'Logistic Regression': LogisticRegression(
                random_state=config.RANDOM_STATE,
                max_iter=1000,
                C=0.1,
                solver='liblinear'
            ),
            'Decision Tree': DecisionTreeClassifier(random_state=config.RANDOM_STATE),
            'Random Forest': RandomForestClassifier(
                random_state=config.RANDOM_STATE,
                n_jobs=config.N_JOBS,
                n_estimators=200,
                max_depth=15
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                random_state=config.RANDOM_STATE,
                n_estimators=200,
                learning_rate=0.1
            ),
            'AdaBoost': AdaBoostClassifier(random_state=config.RANDOM_STATE),
            'K-Nearest Neighbors': KNeighborsClassifier(n_jobs=config.N_JOBS),
            'Support Vector Machine': SVC(
                random_state=config.RANDOM_STATE,
                probability=True,
                kernel='rbf',
                C=1.0
            )
        }
        voting_ensemble = VotingClassifier([
            ('rf', models['Random Forest']),
            ('gb', models['Gradient Boosting']),
            ('lr', models['Logistic Regression'])
                ], voting='soft')
        
        models['Voting Ensemble'] = voting_ensemble
    if selected is None:
        return models

    # Detects if the user passed a not valid or unknown model
    unknown_models= [name for name in selected if name not in models]
    if unknown_models:
        raise ValueError(f"Unknown models: {unknown_models}. Valid models: {list(models)}")

    return {name: models[name] for name in selected}