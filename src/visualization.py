"""
Chart generation — saves all plots as PNG files to charts/.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter

warnings.filterwarnings('ignore')

CHARTS_DIR = 'charts'
os.makedirs(CHARTS_DIR, exist_ok=True)

PALETTE = {
    'Positive': '#2ecc71',
    'Neutral':  '#3498db',
    'Negative': '#e74c3c',
}
EMO_PALETTE = {
    'joy':      '#f1c40f',
    'anger':    '#e74c3c',
    'sadness':  '#3498db',
    'fear':     '#9b59b6',
    'surprise': '#e67e22',
    'trust':    '#2ecc71',
}


def _save(name):
    path = os.path.join(CHARTS_DIR, f'{name}.png')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Saved: {path}")
    return path


def plot_sentiment_distribution(sentiment_counts):
    labels = list(sentiment_counts.keys())
    values = list(sentiment_counts.values())
    colors = [PALETTE.get(l, '#95a5a6') for l in labels]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Sentiment Distribution — Twitter Airline Dataset', fontsize=13, fontweight='bold')

    axes[0].bar(labels, values, color=colors, edgecolor='white', linewidth=0.8)
    axes[0].set_xlabel('Sentiment'); axes[0].set_ylabel('Count')
    axes[0].set_title('Counts')
    for i, v in enumerate(values):
        axes[0].text(i, v + max(values)*0.01, str(v), ha='center', fontsize=10)

    axes[1].pie(values, labels=labels, colors=colors,
                autopct='%1.1f%%', startangle=140,
                wedgeprops={'edgecolor': 'white', 'linewidth': 1.2})
    axes[1].set_title('Proportions')
    return _save('01_sentiment_distribution')


def plot_emotion_distribution(emotion_agg):
    emotions = emotion_agg['emotion'].tolist()
    counts   = emotion_agg['count'].tolist()
    colors   = [EMO_PALETTE.get(e, '#bdc3c7') for e in emotions]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('Emotion Distribution — NRC Lexicon', fontsize=13, fontweight='bold')

    axes[0].barh(emotions[::-1], counts[::-1], color=colors[::-1], edgecolor='white')
    axes[0].set_xlabel('Word Hits'); axes[0].set_title('Frequencies')

    axes[1].pie(counts, labels=emotions, colors=colors,
                autopct='%1.1f%%', startangle=140,
                wedgeprops={'edgecolor': 'white', 'linewidth': 1.2})
    axes[1].set_title('Proportions')
    return _save('02_emotion_distribution')


def _make_wordcloud(texts, colormap, title, filename):
    combined = ' '.join(str(t) for t in texts if isinstance(t, str) and t.strip())
    if not combined.strip():
        print(f"  Skipping wordcloud '{title}' — no text.")
        return None
    wc = WordCloud(width=900, height=500, background_color='white',
                   colormap=colormap, max_words=150, collocations=False).generate(combined)
    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title(title, fontsize=13, fontweight='bold', pad=12)
    return _save(filename)


def plot_wordcloud_positive(positive_texts):
    return _make_wordcloud(positive_texts, 'Greens', 'Word Cloud — Positive Tweets', '03_wordcloud_positive')


def plot_wordcloud_negative(negative_texts):
    return _make_wordcloud(negative_texts, 'Reds', 'Word Cloud — Negative Tweets', '04_wordcloud_negative')


def plot_top_keywords(positive_texts, negative_texts, n=20):
    pos_kw = Counter(' '.join(str(t) for t in positive_texts).split()).most_common(n)
    neg_kw = Counter(' '.join(str(t) for t in negative_texts).split()).most_common(n)

    for kw, color, filename, label in [
        (pos_kw, '#2ecc71', '05_top_positive_keywords', 'Positive'),
        (neg_kw, '#e74c3c', '06_top_negative_keywords', 'Negative'),
    ]:
        words  = [w for w, _ in kw][::-1]
        counts = [c for _, c in kw][::-1]
        plt.figure(figsize=(10, 7))
        plt.barh(words, counts, color=color, edgecolor='white', linewidth=0.5)
        plt.xlabel('Frequency')
        plt.title(f'Top {n} {label} Keywords', fontsize=13, fontweight='bold')
        _save(filename)


def plot_sentiment_trend(df, date_col='date', sentiment_col='label'):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=[date_col])
    if df.empty:
        print("  No date data — skipping trend chart.")
        return None
    df['month'] = df[date_col].dt.to_period('M')
    trend = (df.groupby(['month', sentiment_col])
               .size().unstack(fill_value=0).reset_index())
    trend['month'] = trend['month'].astype(str)

    plt.figure(figsize=(13, 5))
    for label, color in PALETTE.items():
        if label in trend.columns:
            plt.plot(trend['month'], trend[label], label=label,
                     color=color, linewidth=2, marker='o', markersize=4)
    plt.title('Sentiment Trend Over Time', fontsize=13, fontweight='bold')
    plt.xlabel('Month'); plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.legend()
    return _save('07_sentiment_trend')


def plot_correlation_heatmap(df, numeric_cols=None):
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        print("  Not enough numeric columns for heatmap.")
        return None
    corr = df[numeric_cols].corr()
    plt.figure(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f',
                cmap='coolwarm', center=0, linewidths=0.5,
                cbar_kws={'shrink': 0.8})
    plt.title('Correlation Heatmap', fontsize=13, fontweight='bold')
    return _save('08_correlation_heatmap')


def plot_length_distribution(df, text_col='text', sentiment_col='label'):
    df = df.copy()
    df['length'] = df[text_col].astype(str).apply(len)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('Tweet Length Distribution', fontsize=13, fontweight='bold')

    axes[0].hist(df['length'], bins=60, color='#3498db', edgecolor='white', linewidth=0.4)
    axes[0].set_xlabel('Characters'); axes[0].set_ylabel('Count')
    axes[0].set_title('All Tweets')

    for label, color in PALETTE.items():
        sub = df[df[sentiment_col] == label]['length']
        if not sub.empty:
            axes[1].hist(sub, bins=40, alpha=0.65, label=label,
                         color=color, edgecolor='white', linewidth=0.3)
    axes[1].set_xlabel('Characters'); axes[1].set_title('By Sentiment')
    axes[1].legend()
    return _save('09_tweet_length_distribution')


def plot_top_frequent_words(texts, n=30):
    words  = ' '.join(str(t) for t in texts).split()
    common = Counter(words).most_common(n)
    labels = [w for w, _ in common][::-1]
    values = [c for _, c in common][::-1]

    plt.figure(figsize=(11, 8))
    plt.barh(labels, values,
             color=plt.cm.viridis(np.linspace(0.2, 0.85, len(labels))),
             edgecolor='white', linewidth=0.5)
    plt.xlabel('Frequency')
    plt.title(f'Top {n} Most Frequent Words (after preprocessing)',
              fontsize=13, fontweight='bold')
    return _save('10_top_frequent_words')


def plot_confusion_matrix(cm, classes):
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes, linewidths=0.5)
    plt.title('Confusion Matrix — Logistic Regression', fontsize=13, fontweight='bold')
    plt.xlabel('Predicted'); plt.ylabel('Actual')
    return _save('11_confusion_matrix')
