import numpy as np
from scipy.sparse import csr_matrix


def knn_predict(X_train: csr_matrix, y_train: np.ndarray, X_query: csr_matrix, k: int, batch_size: int = 500,) -> np.ndarray:
    y_train = np.asarray(y_train)
    predictions = []

    for start in range(0, X_query.shape[0], batch_size):
        batch = X_query[start:start + batch_size]
        similarities = batch.dot(X_train.T).toarray()
        neighbours = np.argpartition(-similarities, k, axis=1)[:, :k]
        votes = y_train[neighbours].mean(axis=1)
        predictions.append((votes > 0.5).astype(int))

    return np.concatenate(predictions)


def tune_k(X_train: csr_matrix, y_train: np.ndarray, X_val: csr_matrix, y_val: np.ndarray, k_values: list[int],) -> dict[int, float]:
    y_val = np.asarray(y_val)
    return {k: (knn_predict(X_train, y_train, X_val, k) == y_val).mean() for k in k_values}