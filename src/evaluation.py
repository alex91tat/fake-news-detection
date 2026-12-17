import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tp = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 0) & (y_true == 1)).sum())
    fn = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 1) & (y_true == 1)).sum())
    return tp, fp, fn, tn


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    tp, fp, fn, tn = confusion_counts(y_true, y_pred)
    return np.array([[tp, fn],
                     [fp, tn]])


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp, fp, fn, tn = confusion_counts(y_true, y_pred)

    accuracy = (tp + tn) / (tp + fp + fn + tn)
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def top_words(w: np.ndarray, words: np.ndarray, n: int = 15) -> tuple[pd.Series, pd.Series]:
    weights = pd.Series(w, index=words).sort_values()
    return weights.head(n), weights.tail(n)


def plot_top_words(w: np.ndarray, words: np.ndarray, title: str, n: int = 15) -> None:
    fake_words, real_words = top_words(w, words, n)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    fake_words[::-1].plot.barh(ax=axes[0], color="#d9534f")
    axes[0].set_title("Words that push towards fake")
    real_words.plot.barh(ax=axes[1], color="#5cb85c")
    axes[1].set_title("Words that push towards real")

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()