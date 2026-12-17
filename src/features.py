from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd


def extract_features(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame,
                     max_features: int | None = 50_000) -> tuple[TfidfVectorizer, csr_matrix, csr_matrix, csr_matrix]:
    vectorizer = TfidfVectorizer(stop_words="english", max_features=max_features)

    X_train = vectorizer.fit_transform(train_df["content"])
    X_val = vectorizer.transform(val_df["content"])
    X_test = vectorizer.transform(test_df["content"])

    return vectorizer, X_train, X_val, X_test