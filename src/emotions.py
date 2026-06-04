"""
Emotion detection using the NRC Word Emotion Association Lexicon.
Source: Mohammad & Turney (2013) — publicly available.
"""

import os
import re
import pandas as pd
import numpy as np
import requests
from collections import defaultdict

NRC_URL = (
    "https://raw.githubusercontent.com/dinbav/LeXmo/master/"
    "NRC-Emotion-Lexicon-Wordlevel-v0.92.txt"
)
NRC_CACHE = 'data/raw/nrc_lexicon.txt'

TARGET_EMOTIONS = ['joy', 'anger', 'sadness', 'fear', 'surprise', 'trust']

_LEXICON = None


def load_nrc_lexicon(cache_path=NRC_CACHE):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    if not os.path.exists(cache_path):
        print("Downloading NRC Emotion Lexicon ...")
        r = requests.get(NRC_URL, timeout=30)
        r.raise_for_status()
        with open(cache_path, 'w', encoding='utf-8') as f:
            f.write(r.text)
        print(f"Saved to {cache_path}")

    lexicon = defaultdict(dict)
    with open(cache_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 3:
                word, emotion, flag = parts
                lexicon[word][emotion] = int(flag)
    return dict(lexicon)


def get_lexicon():
    global _LEXICON
    if _LEXICON is None:
        _LEXICON = load_nrc_lexicon()
    return _LEXICON


def detect_emotions_text(text):
    lexicon = get_lexicon()
    tokens  = re.findall(r'\b[a-z]+\b', str(text).lower())
    counts  = {e: 0 for e in TARGET_EMOTIONS}
    for token in tokens:
        if token in lexicon:
            for emotion in TARGET_EMOTIONS:
                counts[emotion] += lexicon[token].get(emotion, 0)
    return counts


def detect_emotions_series(texts):
    rows = [detect_emotions_text(t) for t in texts]
    return pd.DataFrame(rows, columns=TARGET_EMOTIONS)


def aggregate_emotions(emotion_df):
    totals = emotion_df[TARGET_EMOTIONS].sum()
    grand  = totals.sum()
    return pd.DataFrame({
        'emotion':    totals.index,
        'count':      totals.values.astype(int),
        'percentage': (totals.values / grand * 100).round(2) if grand > 0
                      else np.zeros(len(totals)),
    }).sort_values('count', ascending=False).reset_index(drop=True)


def dominant_emotion(text):
    counts = detect_emotions_text(text)
    best   = max(counts, key=counts.get)
    return best if counts[best] > 0 else 'neutral'
