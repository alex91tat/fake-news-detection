import pandas as pd


def load_data(fake_path: str, true_path: str) -> pd.DataFrame:
    fake = pd.read_csv(fake_path)
    real = pd.read_csv(true_path)

    fake["label"] = 0   # fake
    real["label"] = 1   # real

    df = pd.concat([fake, real], ignore_index=True)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["title", "text"])
    df = df[df["text"].str.strip() != ""]
    df = df.assign(content=df["title"] + " " + df["text"])
    df = df.drop_duplicates(subset="content")
    return df[["content", "label"]].reset_index(drop=True)