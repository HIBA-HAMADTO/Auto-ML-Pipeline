import pandas as pd
from pathlib import Path

def data_loader(file_path: str) -> pd.DataFrame:
    """
    Load data from a CSV / excel file 
    and return a pandas DataFrame
    """
    path= Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File {file_path} does not exist.")
    
    if path.suffix.lower()== '.csv':
        return pd.read_csv(path)
    elif path.suffix.lower() =='.xlsx':
        return pd.read_excel(path)
    else:
        raise ValueError("Unsupported file format. Please provide a CSV or Excel file.")