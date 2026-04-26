# data_preprocessing.py
import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_split_data(csv_path, test_size=0.2, random_state=42):
    # Detect file extension for CSV/TSV
    if csv_path.endswith('.tsv'):
        df = pd.read_csv(csv_path, sep='\t')
    else:
        df = pd.read_csv(csv_path)

    # Map numeric sentiment to text labels if needed
    if 'Liked' in df.columns:
        df['sentiment'] = df['Liked'].map({1: 'positive', 0: 'negative'})
        df = df.rename(columns={'Review': 'review'})
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state)
    return train_df, test_df

# Add more preprocessing functions as needed
