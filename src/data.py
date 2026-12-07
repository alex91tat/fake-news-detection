import pandas as pd


def load_data(fake_path: str, true_path: str) -> pd.DataFrame:
    fake = pd.read_csv(fake_path)
    real = pd.read_csv(true_path)

    fake["label"] = 0   # fake
    real["label"] = 1   # real

    df = pd.concat([fake, real], ignore_index=True)
    return df