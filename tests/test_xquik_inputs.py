from __future__ import annotations

import unittest

import pandas as pd

from src.xquik_inputs import normalize_xquik_tweet_export


class XquikInputTests(unittest.TestCase):
    def test_normalize_xquik_tweet_export(self) -> None:
        df = pd.DataFrame(
            {
                "Tweet Text": ["Great airline thread", "   ", "Needs faster support"],
                "Tweet Created At": [
                    "2026-07-01T10:00:00Z",
                    "2026-07-01T10:01:00Z",
                    "2026-07-01T10:02:00Z",
                ],
                "sentiment": ["positive", "negative", "NEG"],
            }
        )

        normalized = normalize_xquik_tweet_export(df)

        self.assertEqual(list(normalized["text"]), ["Great airline thread", "Needs faster support"])
        self.assertEqual(list(normalized["label"]), ["Positive", "Negative"])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(normalized["date"]))
        self.assertEqual(str(normalized["date"].dt.tz), "UTC")

    def test_default_label_and_duplicate_filtering(self) -> None:
        df = pd.DataFrame(
            {
                "tweet_text": ["same tweet", "same tweet", "new tweet"],
                "created_at": ["", "", "2026-07-02T11:00:00Z"],
            }
        )

        normalized = normalize_xquik_tweet_export(df)

        self.assertEqual(list(normalized["text"]), ["same tweet", "new tweet"])
        self.assertEqual(list(normalized["label"]), ["Neutral", "Neutral"])

    def test_requires_text_column(self) -> None:
        with self.assertRaisesRegex(ValueError, "Tweet Text"):
            normalize_xquik_tweet_export(pd.DataFrame({"message": ["hello"]}))


if __name__ == "__main__":
    unittest.main()
