"""Beginner-friendly preprocessing and Logistic Regression pipeline for Track A."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# 20 numerical / repayment-status columns that will be scaled with StandardScaler
NUMERICAL_FEATURES = [
    "LIMIT_BAL",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

# 3 categorical columns that will be encoded with OneHotEncoder
CATEGORICAL_FEATURES = [
    "SEX",
    "EDUCATION",
    "MARRIAGE",
]


def clean_undocumented_categories(df):
    """Recode undocumented EDUCATION (0, 5, 6 -> 4) and MARRIAGE (0 -> 3) values.

    I wrote this as a simple function so FunctionTransformer can run it inside
    the scikit-learn Pipeline on training, validation, and test data safely.
    """
    df_clean = df.copy()

    # Recode undocumented EDUCATION values 0, 5, and 6 into 4 ('Others')
    if "EDUCATION" in df_clean.columns:
        df_clean["EDUCATION"] = df_clean["EDUCATION"].replace({0: 4, 5: 4, 6: 4})

    # Recode undocumented MARRIAGE value 0 into 3 ('Others')
    if "MARRIAGE" in df_clean.columns:
        df_clean["MARRIAGE"] = df_clean["MARRIAGE"].replace({0: 3})

    return df_clean


def build_preprocessor():
    """Build the Task 2 preprocessing pipeline (cleaning + scaling + encoding)."""
    # Wrap the cleaning function so scikit-learn can run it as a pipeline step
    cleaner = FunctionTransformer(clean_undocumented_categories)

    # Apply StandardScaler to numerical columns and OneHotEncoder to categorical columns
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    # Chain the cleaner and the column transformer into one Pipeline
    preprocessor = Pipeline(
        steps=[
            ("cleaner", cleaner),
            ("column_transformer", column_transformer),
        ]
    )
    return preprocessor


def build_logistic_regression_pipeline(random_state=42):
    """Build the Task 3(a) Logistic Regression baseline pipeline."""
    # Combine preprocessing and Logistic Regression so scaling/encoding only fit on X_train
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    return model_pipeline


def build_random_forest_pipeline(random_state=42):
    """Build the Task 3(b) Random Forest pipeline using the same preprocessing steps."""
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", RandomForestClassifier(random_state=random_state, n_jobs=-1)),
        ]
    )
    return model_pipeline


def build_gradient_boosting_pipeline(random_state=42):
    """Build the Task 3(b) Gradient Boosting pipeline using the same preprocessing steps."""
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", GradientBoostingClassifier(random_state=random_state)),
        ]
    )
    return model_pipeline
