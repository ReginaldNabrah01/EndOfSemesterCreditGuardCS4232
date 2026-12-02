"""Simple data loading and stratified splitting functions for Track A – Credit Risk."""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Main project folder (one level up from src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Path to the converted UCI Credit Card Default CSV file
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "default_of_credit_card_clients.csv"

# Target column name and customer ID column name
TARGET_COL = "default.payment.next.month"
ID_COL = "ID"

# Fixed random seed so the data split is always reproducible
RANDOM_STATE = 42


def load_raw_dataset(path=RAW_DATA_PATH):
    """Load the CSV dataset into a pandas DataFrame."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Run convert_dataset.py first.")
    return pd.read_csv(path)


def split_features_target(df):
    """Separate input features (X) from target (y) and drop the customer ID column."""
    # Never include the target variable or customer ID inside the input features X
    cols_to_drop = [TARGET_COL]
    if ID_COL in df.columns:
        cols_to_drop.append(ID_COL)

    X = df.drop(columns=cols_to_drop).copy()
    y = df[TARGET_COL].astype(int).copy()
    return X, y


def stratified_train_val_test_split(X, y, random_state=RANDOM_STATE):
    """Split X and y into 70% training, 15% validation, and 15% testing (stratified)."""
    # First split: 70% training, 30% temporary (validation + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=random_state,
    )

    # Second split: divide the 30% temporary set in half -> 15% validation, 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
