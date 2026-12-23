
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def data_summary(df):
    """
    function to provide a summary of the data in the DataFrame.
    Args:
        df (pd.DataFrame): The input DataFrame to summarize.
    Returns:
        pd.DataFrame: A summary of the DataFrame including count, mean, std, min, 25%, 50%, 75%, and max for each numeric column.
    """
    return df.describe()


def features_data_types(df):
    """
    function to provide the data types of each feature in the DataFrame.
    Args:
        df (pd.DataFrame): The input DataFrame to analyze.
    Returns:
        pd.Series: A series containing the data types of each column in the DataFrame.
    """
    return df.dtypes

def missing_values(df):
    """
    function to provide the count of missing values for each feature in the DataFrame.
    Args:
        df (pd.DataFrame): The input DataFrame to analyze.
    Returns:
        pd.Series: A series containing the count of missing values for each column in the DataFrame.
    """
    return df.isnull().sum()

def plot_distributions(df):
    """
    function to plot the distributions of numeric values in the data
    Args:
        df (pd.DataFrame): The input DataFrame to analyze.
    Returns:
        a plot showing the distributions of numeric values in the DataFrame.
    """
    df.hist(figsize=(12, 10), bins=30, grid=False)
    plt.tight_layout()
    return plt.gcf()

def plot_correlation(df):
    """
    function to caculate and plot the correlation matrix
    Args:
    df (pd.DataFrame): The input DataFrame to analyze.
    Returns:
        a plot showing the correlation between features
    """
    correlation_matrix = df.corr(numeric_only=True)
    plt.figure(figsize=(12,10))
    sns.heatmap(correlation_matrix,annot=True,fmt='.2f',cmap='coolwarm',
            square=True,linewidths=1,cbar_kws={'shrink':0.8})
    plt.title('Feature correlation heatmap',fontsize=16,fontweight='bold')
    plt.tight_layout()
    return plt.gcf()

def target_distribution(df, target_column):
    """
    function to plot the distribution of the target variable for classification problems
    Args:
    df (pd.DataFrame): The input DataFrame to analyze.
    target_column (str): The name of the target variable in the DataFrame.
    Returns:
        a plot showing the distribution of the classification target variable
    """

    plt.figure(figsize=(8,6))
    sns.countplot(x=target_column, data=df)
    plt.title(f'Distribution of {target_column}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    return plt.gcf()

# To Be added next
# def target_correlations(df,target):
#     """
#     function to caculate and plot the correlation matrix with respect to the target variable
#     Args:
#     df (pd.DataFrame): The input DataFrame to analyze.
#     target (str): The name of the target variable in the DataFrame.
#     Returns:
#         a plot showing the correlation between features and the target variable
#     """
#     correlation_matrix = df.corr()
#     correlations = correlation_matrix[target].drop(target).sort_values(ascending=False)
#     return correlations