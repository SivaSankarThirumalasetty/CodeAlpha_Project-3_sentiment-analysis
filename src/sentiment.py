"""
Sentiment analysis: VADER and TF-IDF + Logistic Regression.

Critical correctness rule:
  The TF-IDF vectorizer is fitted ONLY on training data.
  It is then used to transform both train and test sets.
  This prevents data leakage.
"""

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)
import joblib
import os

_analyzer = SentimentIntensityAnalyzer()


# ── VADER ─────────────────────────────────────────────────────────────────────

def vader_score(text):
    if not isinstance(text, str) or not text.strip():
        return 0.0
    return _analyzer.polarity_scores(text)['compound']


def vader_label(compound):
    if compound >= 0.05:
        return 'Positive'
    if compound <= -0.05:
        return 'Negative'
    return 'Neutral'


def apply_vader(texts):
    rows = []
    for t in texts:
        score = vader_score(t)
        rows.append({'text': t, 'compound': score, 'vader_sentiment': vader_label(score)})
    return pd.DataFrame(rows)


# ── TF-IDF + Logistic Regression ─────────────────────────────────────────────

class SentimentClassifier:
    """
    TF-IDF + Logistic Regression classifier.

    The vectorizer is fitted ONLY on X_train to prevent data leakage.
    """

    def __init__(self, max_features=20000, ngram_range=(1, 2), max_iter=1000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            min_df=2,
        )
        self.model = LogisticRegression(
            max_iter=max_iter,
            C=1.0,
            solver='lbfgs',
            random_state=42,
            class_weight='balanced',
        )
        self.is_fitted = False
        self.metrics   = {}
        self.classes_  = []

    def fit(self, texts, labels, test_size=0.2):
        """
        Correct pipeline:
          1. Split texts/labels into train and test sets.
          2. Fit TF-IDF vectorizer on train texts only.
          3. Transform both train and test with the fitted vectorizer.
          4. Fit classifier on train vectors.
          5. Evaluate on test vectors.
        """
        texts  = list(texts)
        labels = list(labels)

        # Step 1 — split BEFORE any vectorizer fitting
        texts_train, texts_test, y_train, y_test = train_test_split(
            texts, labels,
            test_size=test_size,
            random_state=42,
            stratify=labels,
        )

        # Step 2 — fit vectorizer on train only
        X_train = self.vectorizer.fit_transform(texts_train)

        # Step 3 — transform test with already-fitted vectorizer
        X_test = self.vectorizer.transform(texts_test)

        # Step 4 — fit classifier
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        self.classes_  = self.model.classes_.tolist()

        # Step 5 — evaluate
        y_pred = self.model.predict(X_test)

        self.metrics = {
            'accuracy':              round(accuracy_score(y_test, y_pred), 4),
            'precision':             round(precision_score(y_test, y_pred, average='weighted', zero_division=0), 4),
            'recall':                round(recall_score(y_test, y_pred, average='weighted', zero_division=0), 4),
            'f1':                    round(f1_score(y_test, y_pred, average='weighted', zero_division=0), 4),
            'confusion_matrix':      confusion_matrix(y_test, y_pred, labels=self.classes_),
            'classification_report': classification_report(y_test, y_pred, zero_division=0),
            'classes':               self.classes_,
            'y_test':                list(y_test),
            'y_pred':                list(y_pred),
            'train_size':            len(texts_train),
            'test_size':             len(texts_test),
        }
        return self.metrics

    def predict(self, texts):
        if not self.is_fitted:
            raise RuntimeError("Call fit() first.")
        X = self.vectorizer.transform(list(texts))
        return self.model.predict(X).tolist()

    def predict_proba(self, texts):
        if not self.is_fitted:
            raise RuntimeError("Call fit() first.")
        X = self.vectorizer.transform(list(texts))
        return self.model.predict_proba(X)

    def save(self, model_dir='models'):
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(self.vectorizer, os.path.join(model_dir, 'vectorizer.pkl'))
        joblib.dump(self.model,      os.path.join(model_dir, 'lr_model.pkl'))
        joblib.dump(self.classes_,   os.path.join(model_dir, 'classes.pkl'))
        print(f"Model saved to {model_dir}/")

    def load(self, model_dir='models'):
        self.vectorizer = joblib.load(os.path.join(model_dir, 'vectorizer.pkl'))
        self.model      = joblib.load(os.path.join(model_dir, 'lr_model.pkl'))
        self.classes_   = joblib.load(os.path.join(model_dir, 'classes.pkl'))
        self.is_fitted  = True
        print(f"Model loaded from {model_dir}/")


# ── Comparison helper ─────────────────────────────────────────────────────────

def compare_methods(vader_preds, lr_preds, true_labels=None):
    agreement = sum(v == l for v, l in zip(vader_preds, lr_preds))
    total = len(vader_preds)
    print("\n=== VADER vs. Logistic Regression ===")
    print(f"Agreement: {agreement}/{total} ({100*agreement/total:.1f}%)")
    if true_labels is not None:
        vader_acc = accuracy_score(true_labels, vader_preds)
        lr_acc    = accuracy_score(true_labels, lr_preds)
        print(f"VADER accuracy:               {vader_acc:.4f}")
        print(f"Logistic Regression accuracy: {lr_acc:.4f}")
    print("\nVADER:  no training needed; fast; handles emoji/slang.")
    print("        Weaker on domain-specific jargon; rule-based ceiling.")
    print("LR:     learns from labelled data; higher accuracy on same domain.")
    print("        Needs labelled training set; does not handle irony well.")
