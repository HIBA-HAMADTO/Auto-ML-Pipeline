from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np


class OutlierRemover(BaseEstimator, TransformerMixin):
    """
    Handle outliers using IQR method 
    """
    def __init__(self, factor=1.5):
            self.factor = factor
            self.lower_bounds_ = None
            self.upper_bounds_ = None

    def fit(self, X, y=None):
            self.lower_bounds_ = []
            self.upper_bounds_ = []

            for i in range(X.shape[1]):
                        Q1 = np.percentile(X[:, i], 25)  # 25th percentile
                        Q3 = np.percentile(X[:, i], 75)  # 75th percentile
                        IQR = Q3 - Q1  # Interquartile Range
                        if IQR == 0:
                            # If IQR is zero, set bounds to the unique value
                            self.lower_bounds_.append(-np.inf)
                            self.upper_bounds_.append(np.inf)
                        else:
                            self.lower_bounds_.append(Q1 - self.factor * IQR)
                            self.upper_bounds_.append(Q3 + self.factor * IQR)
            
            return self
    
    def transform(self, X):
            X_transformed = X.copy()
            # Clip values to IQR bounds
            for i in range(X.shape[1]):
                lower = self.lower_bounds_[i]
                upper = self.upper_bounds_[i]
                X_transformed[:, i] = np.clip(X_transformed[:, i], lower, upper)

            return X_transformed
    