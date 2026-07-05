"""Helpers for importing optional Xquik tweet CSV exports."""

from __future__ import annotations

import pandas as pd

TEXT_COLUMN_ALIASES = (
    "Tweet Text",
    "tweet_text",
    "tweet",
    "text",
    "content",
    "body",
)
DATE_COLUMN_ALIASES = (
    "Tweet Created At",
    "tweet_created_at",
    "created_at",
    "tweet_created",
    "date",
)
LABEL_COLUMN_ALIASES = (
    "label",
    "sentiment",
    "airline_sentiment",
    "tweet_sentiment",
)
LABEL_MAP = {
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
    "pos": "Positive",
    "neg": "Negative",
    "neu": "Neutral",
}


def _column_key(column: str) -> str:
    return "".join(char.lower() for char in column if char.isalnum())


def _find_column(df: pd.DataFrame, aliases: tuple[str, ...]) -> str | None:
    columns_by_key = {_column_key(str(column)): str(column) for column in df.columns}
    for alias in aliases:
        column = columns_by_key.get(_column_key(alias))
        if column is not None:
            return column
    return None


def _normalize_labels(series: pd.Series, default_label: str) -> pd.Series:
    labels = series.astype(str).str.strip().str.lower().map(LABEL_MAP)
    return labels.fillna(default_label)


def normalize_xquik_tweet_export(
    df: pd.DataFrame,
    default_label: str = "Neutral",
) -> pd.DataFrame:
    """Return a pipeline-ready DataFrame from a Xquik tweet export.

    The main pipeline expects `text`, `label`, and optional `date` columns.
    Xquik exports use `Tweet Text` and `Tweet Created At`, so this adapter keeps
    the training and dashboard code unchanged while accepting that source shape.
    """
    text_column = _find_column(df, TEXT_COLUMN_ALIASES)
    if text_column is None:
        raise ValueError("CSV must contain a tweet text column such as `Tweet Text` or `text`")

    text = df[text_column].fillna("").astype(str).str.strip()
    working = df.loc[text != ""].copy()
    working["__text"] = text.loc[text != ""]
    working = working.drop_duplicates(subset=["__text"]).reset_index(drop=True)

    normalized = pd.DataFrame({"text": working["__text"]})

    label_column = _find_column(df, LABEL_COLUMN_ALIASES)
    if label_column is None:
        normalized["label"] = default_label
    else:
        normalized["label"] = _normalize_labels(working[label_column], default_label).reset_index(
            drop=True
        )

    date_column = _find_column(df, DATE_COLUMN_ALIASES)
    if date_column is not None:
        normalized["date"] = pd.to_datetime(
            working[date_column],
            errors="coerce",
            utc=True,
        )

    return normalized
