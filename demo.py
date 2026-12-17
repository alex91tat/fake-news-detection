import re
import sys
from pathlib import Path

import pandas as pd

from src.data import clean_data, load_data, remove_source_clues, split_data
from src.features import extract_features
from src.models import knn_predict, lr_predict_proba, lr_train

KNN_VOCABULARY = 1_000
KNN_K = 11
LR_VOCABULARY = 10_000


def read_articles(path: str) -> list[tuple[str, str]]:
    text = Path(path).read_text(encoding="utf-8")
    parts = re.split(r"^(FAKE|REAL)$", text, flags=re.MULTILINE)
    return [(article.strip(), label) for label, article in zip(parts[1::2], parts[2::2])]


def main() -> None:
    print("Preparing the models")
    df = clean_data(load_data("data/Fake.csv", "data/True.csv"))
    train_df, val_df, test_df = (remove_source_clues(part) for part in split_data(df))
    y_train = train_df["label"].to_numpy()

    knn_vectorizer, X_train_knn, _, _ = extract_features(train_df, val_df, test_df, max_features=KNN_VOCABULARY)
    lr_vectorizer, X_train_lr, _, _ = extract_features(train_df, val_df, test_df, max_features=LR_VOCABULARY)
    w, b, _ = lr_train(X_train_lr, y_train)

    path = sys.argv[1] if len(sys.argv) > 1 else "sample_input.txt"
    entries = read_articles(path)
    articles = [article for article, _ in entries]
    content = remove_source_clues(pd.DataFrame({"content": articles}))["content"]

    lr_probabilities = lr_predict_proba(lr_vectorizer.transform(content), w, b)
    knn_predictions = knn_predict(X_train_knn, y_train, knn_vectorizer.transform(content), KNN_K)

    for number, ((article, correct), p_real, knn_prediction) in enumerate(
            zip(entries, lr_probabilities, knn_predictions), start=1):
        lr_label = "REAL" if p_real > 0.5 else "FAKE"
        knn_label = "REAL" if knn_prediction == 1 else "FAKE"
        print(f"\nArticle {number}: {article[:80]}...")
        print(f"  Logistic regression: {lr_label} ({max(p_real, 1 - p_real):.0%} sure)")
        print(f"  kNN (k={KNN_K}): {knn_label}")
        print(f"  Correct answer: {correct}")


if __name__ == "__main__":
    main()