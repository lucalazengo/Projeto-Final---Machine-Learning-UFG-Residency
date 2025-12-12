import pandas as pd

try:
    df = pd.read_csv('data/raw_data/dataset_FINAL.csv')
    print("Columns:", df.columns.tolist())
    print("First 2 rows:")
    print(df.head(2))
except Exception as e:
    print(e)
