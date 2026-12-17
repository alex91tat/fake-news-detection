import pandas as pd
from sklearn.model_selection import train_test_split

SOURCE_CLUES = [
    r"(?i)\(?\breuters\b\)?",
    r"(?i)featured image(\s+via)?",
    r"(?i)pic\.twitter\.com/\S+",
    r"(?i)https?://\S+",
]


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


def split_data(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df, rest_df = train_test_split(df, test_size=0.3, stratify=df["label"], random_state=seed)
    val_df, test_df = train_test_split(rest_df, test_size=0.5, stratify=rest_df["label"], random_state=seed)
    return train_df, val_df, test_df


def remove_source_clues(df: pd.DataFrame) -> pd.DataFrame:
    content = df["content"]
    for pattern in SOURCE_CLUES:
        content = content.str.replace(pattern, " ", regex=True)
    return df.assign(content=content)