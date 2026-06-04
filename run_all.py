"""
run_all.py — Executes the full pipeline end-to-end.

Steps:
  1. Download and validate dataset
  2. Preprocess text
  3. VADER sentiment analysis
  4. Train TF-IDF + Logistic Regression (correct train/test split)
  5. Emotion detection (NRC Lexicon)
  6. Generate and save all 11 charts
  7. Save processed data and model to disk
  8. Print business insights

Run from the project root:
    python run_all.py
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
from collections import Counter

# Allow imports from src/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils         import load_dataset, validate_dataset, generate_business_insights, print_insights
from src.preprocessing import batch_preprocess
from src.sentiment     import apply_vader, SentimentClassifier, compare_methods
from src.emotions      import detect_emotions_series, aggregate_emotions
from src.visualization import (
    plot_sentiment_distribution,
    plot_emotion_distribution,
    plot_wordcloud_positive,
    plot_wordcloud_negative,
    plot_top_keywords,
    plot_sentiment_trend,
    plot_correlation_heatmap,
    plot_length_distribution,
    plot_top_frequent_words,
    plot_confusion_matrix,
)
from sklearn.metrics import accuracy_score


def main():
    os.makedirs('data/raw',       exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('models',         exist_ok=True)
    os.makedirs('charts',         exist_ok=True)

    # ── 1. Load & validate ────────────────────────────────────────────────────
    print("\n[1/8] Loading dataset ...")
    df = load_dataset(cache_dir='data/raw')
    df = validate_dataset(df)
    print(f"Records after cleaning: {len(df):,}")

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    print("\n[2/8] Preprocessing text ...")
    df['clean_text']  = batch_preprocess(df['text'].tolist())
    df['text_length'] = df['text'].astype(str).apply(len)

    # ── 3. VADER ──────────────────────────────────────────────────────────────
    print("\n[3/8] Running VADER ...")
    vader_df = apply_vader(df['text'].tolist())
    df['vader_sentiment'] = vader_df['vader_sentiment'].values
    df['vader_compound']  = vader_df['compound'].values
    vader_acc = accuracy_score(df['label'], df['vader_sentiment'])
    print(f"VADER accuracy vs. true labels: {vader_acc:.4f}")

    # ── 4. TF-IDF + Logistic Regression ──────────────────────────────────────
    print("\n[4/8] Training TF-IDF + Logistic Regression ...")
    print("      (vectorizer fitted on training split only)")
    clf = SentimentClassifier(max_features=20000, ngram_range=(1, 2))
    metrics = clf.fit(df['clean_text'].tolist(), df['label'].tolist(), test_size=0.2)

    print(f"\n  Train size: {metrics['train_size']:,}  |  Test size: {metrics['test_size']:,}")
    print(f"  Accuracy:   {metrics['accuracy']}")
    print(f"  Precision:  {metrics['precision']}")
    print(f"  Recall:     {metrics['recall']}")
    print(f"  F1:         {metrics['f1']}")
    print(f"\n{metrics['classification_report']}")

    lr_preds = clf.predict(df['clean_text'].tolist())
    df['lr_sentiment'] = lr_preds
    compare_methods(df['vader_sentiment'].tolist(), lr_preds, df['label'].tolist())

    # ── 5. Emotions ───────────────────────────────────────────────────────────
    print("\n[5/8] Detecting emotions (NRC Lexicon) ...")
    emo_df  = detect_emotions_series(df['clean_text'].tolist())
    emo_agg = aggregate_emotions(emo_df)
    print(emo_agg.to_string(index=False))

    # ── 6. Charts ─────────────────────────────────────────────────────────────
    print("\n[6/8] Generating charts ...")
    sentiment_counts = df['label'].value_counts().to_dict()
    pos_texts = df[df['label'] == 'Positive']['clean_text'].tolist()
    neg_texts = df[df['label'] == 'Negative']['clean_text'].tolist()
    all_texts = df['clean_text'].tolist()

    plot_sentiment_distribution(sentiment_counts)
    plot_emotion_distribution(emo_agg)
    plot_wordcloud_positive(pos_texts)
    plot_wordcloud_negative(neg_texts)
    plot_top_keywords(pos_texts, neg_texts, n=20)
    plot_sentiment_trend(df, date_col='date', sentiment_col='label')
    df_corr = pd.concat([df[['text_length']], emo_df], axis=1)
    plot_correlation_heatmap(df_corr)
    plot_length_distribution(df, text_col='text', sentiment_col='label')
    plot_top_frequent_words(all_texts, n=30)
    plot_confusion_matrix(metrics['confusion_matrix'], metrics['classes'])

    # ── 7. Save processed data & model ───────────────────────────────────────
    print("\n[7/8] Saving processed data and model ...")
    df.to_csv('data/processed/tweets_clean.csv', index=False)
    emo_agg.to_csv('data/processed/emotion_summary.csv', index=False)

    clf.save('models')

    # Save metrics as JSON so dashboard can load them
    metrics_out = {
        'accuracy':     metrics['accuracy'],
        'precision':    metrics['precision'],
        'recall':       metrics['recall'],
        'f1':           metrics['f1'],
        'classes':      metrics['classes'],
        'train_size':   metrics['train_size'],
        'test_size':    metrics['test_size'],
        'vader_accuracy': round(vader_acc, 4),
        'classification_report': metrics['classification_report'],
        'confusion_matrix':      metrics['confusion_matrix'].tolist(),
    }
    with open('models/metrics.json', 'w') as f:
        json.dump(metrics_out, f, indent=2)
    print("  models/metrics.json saved.")

    # ── 8. Business insights ──────────────────────────────────────────────────
    print("\n[8/8] Business insights ...")
    pos_words = Counter(' '.join(pos_texts).split()).most_common(10)
    neg_words = Counter(' '.join(neg_texts).split()).most_common(10)
    insights  = generate_business_insights(sentiment_counts, emo_agg, pos_words, neg_words)
    print_insights(insights)

    # Save insights
    with open('models/insights.json', 'w') as f:
        json.dump(insights, f, indent=2)

    print("\n" + "=" * 55)
    print("Pipeline complete.")
    print(f"  Charts:    charts/   ({len(os.listdir('charts'))} files)")
    print(f"  Data:      data/processed/")
    print(f"  Model:     models/")
    print("=" * 55)

    return {
        'n_records':   len(df),
        'accuracy':    metrics['accuracy'],
        'f1':          metrics['f1'],
        'vader_acc':   round(vader_acc, 4),
        'dom_emotion': emo_agg.iloc[0]['emotion'],
    }


if __name__ == '__main__':
    results = main()
