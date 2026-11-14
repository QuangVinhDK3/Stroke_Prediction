import pandas as pd
import numpy as np

def load_data(filepath):
    """
    Hàm đọc dữ liệu từ file CSV
    """
    return pd.read_csv(filepath)

def clean_data(df):
    """
    Hàm mẫu để xử lý dữ liệu (ví dụ: điền missing values)
    """
    # Thực hiện xử lý dữ liệu ở đây
    return df
