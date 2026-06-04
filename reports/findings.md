# Key Findings — Twitter Airline Sentiment Analysis

All numbers below come from the actual pipeline run (`python run_all.py`).

---

## Dataset

| Field | Value |
|---|---|
| Source | Twitter US Airline Sentiment (Kaggle) |
| Records (raw) | 14,640 |
| After cleaning | 14,427 |
| Negative | 9,178 (62.7%) |
| Neutral | 3,099 (21.2%) |
| Positive | 2,363 (16.1%) |
| Time period | February 2015 |

---

## Sentiment Model Results

| Method | Accuracy | Notes |
|---|---|---|
| VADER | 0.4877 | Rule-based; fails on domain jargon |
| Logistic Regression | 0.7706 | TF-IDF bigrams, balanced class weights |

**LR full metrics:**

| Metric | Score |
|---|---|
| Accuracy | 0.7706 |
| Precision (weighted) | 0.7840 |
| Recall (weighted) | 0.7706 |
| F1 (weighted) | 0.7754 |
| Train size | 11,541 |
| Test size | 2,886 |

**Per-class F1:**

| Class | F1 | Support |
|---|---|---|
| Negative | 0.85 | 1,816 |
| Neutral  | 0.60 | 612 |
| Positive | 0.73 | 458 |

---

## Emotion Detection (NRC Lexicon)

| Emotion | Count | Share |
|---|---|---|
| Trust    | 10,252 | 36.5% |
| Sadness  |  4,792 | 17.1% |
| Fear     |  3,982 | 14.2% |
| Joy      |  3,535 | 12.6% |
| Anger    |  3,177 | 11.3% |
| Surprise |  2,373 |  8.4% |

Note: Trust ranks first because service/help vocabulary is tagged as trust
in the NRC lexicon, even in complaint contexts.

---

## Key Positive Signals

Top words in positive tweets: great, thank, thanks, love, flight, good, amazing,
help, best, service

---

## Key Negative Signals

Top words in negative tweets: flight, united, usairways, delay, cancelled,
hour, wait, americanair, southwestair, bag

---

## Business Finding

Airline sentiment is almost entirely driven by operational reliability.
Cancellations, delays, and baggage are the core complaint categories.
No marketing campaign can compensate for a 62.7% negative sentiment rate
caused by operational failures.
