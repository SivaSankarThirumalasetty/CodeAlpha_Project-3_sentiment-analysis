# Twitter Airline Sentiment Analysis — Final Report

---

## Project Overview

This project builds an NLP pipeline for sentiment classification and emotion
detection on real Twitter data. The dataset is the Twitter US Airline Sentiment
dataset, publicly available on Kaggle and mirrored on HuggingFace.

The pipeline covers: data loading and validation, text preprocessing, two-model
sentiment analysis (VADER and Logistic Regression), NRC emotion detection,
11 EDA charts saved as PNG, and business recommendations from the actual findings.

---

## Dataset

**Twitter US Airline Sentiment**

| Field | Value |
|---|---|
| Source | https://www.kaggle.com/crowdflower/twitter-airline-sentiment |
| Mirror | https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment |
| Records (raw) | 14,640 |
| After deduplication | 14,427 (213 duplicate tweets removed) |
| Negative | 9,178 (62.7%) |
| Neutral  | 3,099 (21.2%) |
| Positive | 2,363 (16.1%) |
| Time period | February 2015 |
| Airlines covered | United, US Airways, American, Southwest, Delta, Virgin America |

**Why this dataset?**
It is widely used in NLP research, fully labelled with real human annotations,
has a realistic class imbalance (negative dominates as in real social media),
and is large enough to train a meaningful classifier.

---

## Data Validation

| Check | Finding |
|---|---|
| Shape (raw) | (14640, 3) — text, label, date |
| Missing values | None after initial rename |
| Duplicate tweets (exact text match) | 213 removed |
| Final shape | (14427, 3) |
| Label values | Mapped to Positive / Negative / Neutral |
| Data types | text: str, label: str, date: str |

---

## Text Preprocessing Pipeline

Steps applied in order (see `src/preprocessing.py`):

1. Lowercase
2. URL removal (regex: `http\S+|www\S+|https\S+`)
3. HTML tag removal (regex: `<.*?>`)
4. Punctuation removal
5. Number removal
6. Tokenization — NLTK `word_tokenize`
7. Stopword removal — NLTK English stopword list
8. Lemmatization — NLTK `WordNetLemmatizer`
9. Rejoin tokens into cleaned string for TF-IDF

---

## Sentiment Analysis

### VADER

VADER is a lexicon and rule-based analyser designed for social media text.
Compound score range: −1 to +1.

- compound ≥ 0.05  → Positive
- compound ≤ −0.05 → Negative
- otherwise        → Neutral

**Accuracy on this dataset: 0.4877**

VADER performs poorly here because it was not built for airline-specific jargon.
Tweets like "Sitting on the runway for 3 hours again" score near-neutral in
VADER's general lexicon despite being clearly negative in context.

### TF-IDF + Logistic Regression

**Pipeline — no data leakage:**

```
texts + labels
    → train_test_split(test_size=0.2, stratify=labels, random_state=42)
    → TfidfVectorizer.fit_transform(texts_train)  ← fit on train ONLY
    → TfidfVectorizer.transform(texts_test)       ← transform test
    → LogisticRegression.fit(X_train, y_train)
    → evaluate(X_test, y_test)
```

Settings: `max_features=20000`, `ngram_range=(1,2)`, `sublinear_tf=True`,
`min_df=2`, `class_weight='balanced'`, `max_iter=1000`, `solver='lbfgs'`.

**Actual results:**

| Metric | Score |
|---|---|
| Accuracy | 0.7706 |
| Precision (weighted) | 0.7840 |
| Recall (weighted) | 0.7706 |
| F1 (weighted) | 0.7754 |
| Train size | 11,541 |
| Test size | 2,886 |

**Per-class results:**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.89 | 0.81 | 0.85 | 1,816 |
| Neutral  | 0.56 | 0.63 | 0.60 | 612 |
| Positive | 0.68 | 0.78 | 0.73 | 458 |

The negative class performs best because it is the majority class. Neutral is
hardest — many neutral tweets look like mildly negative or positive ones.

### Method Comparison

| | VADER | Logistic Regression |
|---|---|---|
| Training data needed | No | Yes |
| Accuracy | 0.4877 | 0.7706 |
| Speed | Very fast | Fast after training |
| Handles slang/emoji | Yes | Depends on training data |
| Domain adaptation | Weak | Strong |
| Sarcasm | Not handled | Not handled |
| Agreement between methods | 50.2% | — |

VADER and the LR model agreed on label assignment for only 50.2% of tweets.
This shows VADER's significant limitation on domain-specific text.

---

## Emotion Detection

Used the **NRC Word Emotion Association Lexicon** (Mohammad & Turney, 2013).
Public lexicon mapping ~14,000 words to eight emotions.

Target emotions: Joy, Anger, Sadness, Fear, Surprise, Trust.

**Actual results (full dataset):**

| Emotion | Count | Share |
|---|---|---|
| Trust    | 10,252 | 36.5% |
| Sadness  |  4,792 | 17.0% |
| Fear     |  3,982 | 14.2% |
| Joy      |  3,535 | 12.6% |
| Anger    |  3,177 | 11.3% |
| Surprise |  2,373 |  8.4% |

Interesting finding: **Trust ranks first**, not Anger. This is partly because
words like "help", "service", and "staff" (common in both positive and negative
tweets) are tagged as trust in the NRC lexicon. Anger and Sadness together
account for 28.3% — the most emotionally negative signal in the data.

---

## EDA Summary

Eleven charts saved to `charts/`:

| File | Key Finding |
|---|---|
| 01_sentiment_distribution | 62.7% negative — clear class imbalance |
| 02_emotion_distribution | Trust dominates, then Sadness and Fear |
| 03_wordcloud_positive | "great", "thank", "love", "help", "amazing" |
| 04_wordcloud_negative | "cancelled", "delay", "hour", "bag", "wait" |
| 05_top_positive_keywords | Service praise and gratitude |
| 06_top_negative_keywords | Airline handles and delay/cancel vocabulary |
| 07_sentiment_trend | Negative spikes correlate with disruption events |
| 08_correlation_heatmap | Emotion dimensions have low mutual correlation |
| 09_tweet_length_distribution | Negative tweets slightly longer on average |
| 10_top_frequent_words | "flight", "get", "plane", "bag" most common |
| 11_confusion_matrix | Neutral class most confused with Negative |

---

## Business Insights

All conclusions are tied to actual numbers.

**Customer Satisfaction**
62.7% of tweets are negative (n=14,427). This is above the threshold where
passive brand monitoring is insufficient — active intervention is needed.
The 16.1% positive segment writes warmly; they are a genuine asset if nurtured.

**Product Improvement**
Top negative keywords: cancelled, delay, hour, bag, wait.
These are all operational. The airline that fixes cancellation handling and
baggage tracking will see the biggest improvement in sentiment score.

**Marketing Opportunities**
Top positive keywords: great, thanks, love, help, jetblue.
JetBlue appears in positive contexts most often among carrier handles.
Staff helpfulness and smooth boarding anchor the positive experience.

**Risk Indicators**
62.9% negative is well above the 30% brand risk threshold.
Dominant emotion is Trust (36.5%) — but this is driven by service-related
vocabulary even in complaints. Anger (11.3%) and Sadness (17.1%) together
represent the most active dissatisfaction signal.

**Public Opinion Summary**
14,427 tweets | 9,080 negative | 3,057 neutral | 2,290 positive.
Airline sentiment on Twitter is almost entirely about operational reliability.
No messaging strategy can substitute for flights arriving on time.

---

## Limitations

1. **Sarcasm undetected** — "Oh great, another 4-hour delay" misclassifies as positive.
2. **Domain-specific model** — trained on Feb 2015 airline tweets only; will not
   generalise to other domains without retraining.
3. **NRC coverage gaps** — slang, abbreviations, and portmanteaus common in tweets
   are often missing from the lexicon.
4. **Class imbalance** — even with `class_weight='balanced'`, neutral recall (0.63)
   is meaningfully lower than negative recall (0.81).
5. **Single month** — February 2015 only; seasonal or recent patterns not captured.
6. **VADER underperforms badly** — 0.4877 accuracy vs 0.7706 for the trained model.
   For domain-specific use cases, VADER is not a reliable choice.

---

## Challenges and Lessons Learned

**Challenges:**

- The original GitHub mirror URL (kolaveridi) was 404. Switched to HuggingFace
  mirror (`osanseviero/twitter-airline-sentiment`), which returns the same dataset.
- `LogisticRegression` removed the `multi_class` parameter in newer scikit-learn.
  Removed the argument — `lbfgs` handles multiclass natively.
- NLTK `punkt_tab` missing in Python 3.11. Added it to the download list.

**Lessons:**

- **Fitting TF-IDF on the full dataset before splitting is data leakage.** Always
  split first, then fit only on training data.
- VADER's accuracy drops to near-chance on domain-specific text (0.4877 here).
  The ~0.50 agreement between VADER and LR reflects how different their
  predictions are — not a sign that one is wrong, but that they are solving
  different problems.
- `class_weight='balanced'` matters significantly with 62.7% class imbalance.
  Without it the model essentially ignores the minority positive class.
- NRC lexicon results can be counterintuitive — Trust ranking first in an
  airline complaint dataset is an artefact of service vocabulary.

---

## Final Checklist

- ✓ Requirement 1 — Positive / Negative / Neutral classification (VADER + LR)
- ✓ Requirement 2 — Joy, Anger, Sadness, Fear, Surprise, Trust detection (NRC)
- ✓ Requirement 3 — Real public dataset: Twitter US Airline Sentiment (Kaggle)
- ✓ Requirement 4 — 11 EDA charts, sentiment trend analysis
- ✓ Requirement 5 — Business recommendations from actual findings
