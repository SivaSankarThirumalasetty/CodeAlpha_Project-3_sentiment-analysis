"""
Streamlit Dashboard — Twitter Airline Sentiment Analysis
Run: streamlit run dashboard/app.py  (from project root)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import json
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
from PIL import Image as PILImage

from src.preprocessing import preprocess_text
from src.sentiment     import vader_score, vader_label, SentimentClassifier
from src.emotions      import detect_emotions_text, aggregate_emotions, detect_emotions_series

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analysis — Airline Tweets",
    page_icon="✈",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE     = {'Positive': '#2ecc71', 'Neutral': '#3498db', 'Negative': '#e74c3c'}
EMO_PALETTE = {'joy': '#f1c40f', 'anger': '#e74c3c', 'sadness': '#3498db',
               'fear': '#9b59b6', 'surprise': '#e67e22', 'trust': '#2ecc71'}
CHARTS_DIR  = os.path.join(os.path.dirname(__file__), '..', 'charts')
MODELS_DIR  = os.path.join(os.path.dirname(__file__), '..', 'models')
DATA_DIR    = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("✈ Sentiment Analysis")
st.sidebar.markdown("Twitter US Airline Sentiment Dataset")
st.sidebar.divider()
page = st.sidebar.radio("Navigate", [
    "🏠 Overview",
    "🔍 Live Prediction",
    "📊 EDA Charts",
    "🤖 Model Metrics",
    "💡 Business Insights",
])
st.sidebar.divider()
st.sidebar.caption("Dataset: Twitter US Airline Sentiment (Kaggle)")
st.sidebar.caption("Models: VADER + TF-IDF / Logistic Regression")


# ── Load saved artefacts ──────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading processed dataset ...")
def load_processed_data():
    path = os.path.join(DATA_DIR, 'tweets_clean.csv')
    if not os.path.exists(path):
        st.error(
            "Processed data not found. Please run `python run_all.py` first.\n"
            f"Expected: {path}"
        )
        st.stop()
    return pd.read_csv(path)


@st.cache_resource(show_spinner="Loading trained model ...")
def load_model():
    clf = SentimentClassifier()
    try:
        clf.load(MODELS_DIR)
    except Exception as e:
        st.error(
            f"Model not found: {e}\nRun `python run_all.py` to train and save the model."
        )
        st.stop()
    return clf


@st.cache_data
def load_metrics():
    path = os.path.join(MODELS_DIR, 'metrics.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data
def load_insights():
    path = os.path.join(MODELS_DIR, 'insights.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data
def load_emotion_summary():
    path = os.path.join(DATA_DIR, 'emotion_summary.csv')
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


df      = load_processed_data()
clf     = load_model()
metrics = load_metrics()
insights = load_insights()
emo_agg  = load_emotion_summary()

sentiment_counts = df['label'].value_counts().to_dict()
pos_words = Counter(' '.join(df[df['label'] == 'Positive']['clean_text'].fillna('')).split()).most_common(15)
neg_words = Counter(' '.join(df[df['label'] == 'Negative']['clean_text'].fillna('')).split()).most_common(15)


def chart_img(filename):
    path = os.path.join(CHARTS_DIR, filename)
    if os.path.exists(path):
        return PILImage.open(path)
    return None


# ── Pages ─────────────────────────────────────────────────────────────────────

if page == "🏠 Overview":
    st.title("✈ Twitter Airline Sentiment Analysis")
    st.markdown(
        "Sentiment and emotion analysis on the **Twitter US Airline Sentiment** dataset "
        "using two NLP approaches: **VADER** (rule-based) and "
        "**TF-IDF + Logistic Regression** (supervised ML)."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Tweets", f"{len(df):,}")
    c2.metric("Positive", f"{sentiment_counts.get('Positive', 0):,}")
    c3.metric("Negative", f"{sentiment_counts.get('Negative', 0):,}")
    c4.metric("Neutral",  f"{sentiment_counts.get('Neutral', 0):,}")

    if metrics:
        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("LR Accuracy",  str(metrics.get('accuracy', '—')))
        m2.metric("LR F1",        str(metrics.get('f1', '—')))
        m3.metric("VADER Accuracy", str(metrics.get('vader_accuracy', '—')))
        m4.metric("Train Size",   f"{metrics.get('train_size', '—'):,}" if isinstance(metrics.get('train_size'), int) else '—')

    st.divider()
    fig = px.pie(
        names=list(sentiment_counts.keys()),
        values=list(sentiment_counts.values()),
        color=list(sentiment_counts.keys()),
        color_discrete_map=PALETTE,
        title="Sentiment Distribution",
    )
    st.plotly_chart(fig, use_container_width=True)


elif page == "🔍 Live Prediction":
    st.title("🔍 Live Sentiment & Emotion Prediction")
    st.markdown("Enter any text to get instant predictions from both models.")

    user_text = st.text_area("Input text", height=120,
                              placeholder="e.g. The flight was delayed 3 hours with zero communication ...")

    if st.button("Analyse", type="primary"):
        if not user_text.strip():
            st.warning("Please enter some text.")
        else:
            clean = preprocess_text(user_text)

            compound   = vader_score(user_text)
            vader_sent = vader_label(compound)
            lr_sent    = clf.predict([clean])[0] if clean.strip() else "Neutral"
            emo_counts = detect_emotions_text(user_text)

            col1, col2 = st.columns(2)
            cmap = {'Positive': 'green', 'Negative': 'red', 'Neutral': 'blue'}

            with col1:
                st.subheader("Sentiment")
                st.markdown(f"**VADER:** :{cmap[vader_sent]}[{vader_sent}]  (score: {compound:.3f})")
                st.markdown(f"**Logistic Regression:** :{cmap.get(lr_sent, 'blue')}[{lr_sent}]")
                st.caption(f"Preprocessed: `{clean[:140]}{'…' if len(clean) > 140 else ''}`")

            with col2:
                st.subheader("Emotions (NRC Lexicon)")
                emo_s = pd.Series(emo_counts)
                fig = px.bar(x=emo_s.index, y=emo_s.values,
                             color=emo_s.index, color_discrete_map=EMO_PALETTE,
                             labels={'x': 'Emotion', 'y': 'Score'})
                fig.update_layout(showlegend=False, height=280)
                st.plotly_chart(fig, use_container_width=True)


elif page == "📊 EDA Charts":
    st.title("📊 Exploratory Data Analysis")

    with st.expander("Dataset Info", expanded=True):
        st.markdown(f"""
| Field | Value |
|---|---|
| **Dataset** | Twitter US Airline Sentiment |
| **Source** | https://www.kaggle.com/crowdflower/twitter-airline-sentiment |
| **Records loaded** | {len(df):,} |
| **Features used** | text, label, date |
""")

    st.subheader("Sample Tweets")
    st.dataframe(df[['text', 'label', 'vader_sentiment']].sample(
        min(10, len(df)), random_state=1), use_container_width=True)

    charts = [
        ('01_sentiment_distribution.png', 'Sentiment Distribution'),
        ('02_emotion_distribution.png',   'Emotion Distribution'),
        ('03_wordcloud_positive.png',      'Word Cloud — Positive'),
        ('04_wordcloud_negative.png',      'Word Cloud — Negative'),
        ('05_top_positive_keywords.png',   'Top Positive Keywords'),
        ('06_top_negative_keywords.png',   'Top Negative Keywords'),
        ('07_sentiment_trend.png',         'Sentiment Trend Over Time'),
        ('08_correlation_heatmap.png',     'Correlation Heatmap'),
        ('09_tweet_length_distribution.png','Tweet Length Distribution'),
        ('10_top_frequent_words.png',      'Top Frequent Words'),
        ('11_confusion_matrix.png',        'Confusion Matrix — LR'),
    ]

    for i in range(0, len(charts), 2):
        cols = st.columns(2)
        for j, (fname, title) in enumerate(charts[i:i+2]):
            img = chart_img(fname)
            if img:
                cols[j].subheader(title)
                cols[j].image(img, use_column_width=True)
            else:
                cols[j].info(f"{title} — not found (run run_all.py)")


elif page == "🤖 Model Metrics":
    st.title("🤖 Model Evaluation")

    if not metrics:
        st.warning("Metrics not found. Run `python run_all.py` first.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy",  str(metrics.get('accuracy')))
        c2.metric("Precision", str(metrics.get('precision')))
        c3.metric("Recall",    str(metrics.get('recall')))
        c4.metric("F1 Score",  str(metrics.get('f1')))

        st.divider()
        st.subheader("Confusion Matrix")
        img = chart_img('11_confusion_matrix.png')
        if img:
            st.image(img, width=550)
        else:
            cm_data = metrics.get('confusion_matrix')
            classes = metrics.get('classes', [])
            if cm_data and classes:
                cm = np.array(cm_data)
                fig = px.imshow(cm, text_auto=True, x=classes, y=classes,
                                color_continuous_scale='Blues',
                                labels={'x': 'Predicted', 'y': 'Actual'})
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

        st.subheader("Classification Report")
        st.code(metrics.get('classification_report', 'Not available'))

        st.subheader("VADER vs. Logistic Regression")
        cmp = pd.DataFrame({
            'Metric':                ['Accuracy', 'Training required', 'Speed',
                                     'Handles slang/emoji', 'Domain adaptation'],
            'VADER':                 [str(metrics.get('vader_accuracy', '—')), 'No', 'Very fast', 'Yes', 'Weak'],
            'Logistic Regression':   [str(metrics.get('accuracy', '—')), 'Yes', 'Fast', 'Depends', 'Strong'],
        })
        st.table(cmp)


elif page == "💡 Business Insights":
    st.title("💡 Business Insights")
    st.caption("All conclusions are derived from the dataset — nothing invented.")

    if not insights:
        st.warning("Insights not found. Run `python run_all.py` first.")
    else:
        section_titles = {
            'customer_satisfaction':   'Customer Satisfaction',
            'product_improvement':     'Product Improvement Suggestions',
            'marketing_opportunities': 'Marketing Opportunities',
            'risk_indicators':         'Risk Indicators',
            'public_opinion_summary':  'Public Opinion Summary',
        }
        for key, title in section_titles.items():
            with st.expander(f"📌 {title}", expanded=True):
                st.write(insights.get(key, 'Not available'))

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        fig = px.pie(
            names=list(sentiment_counts.keys()),
            values=list(sentiment_counts.values()),
            color=list(sentiment_counts.keys()),
            color_discrete_map=PALETTE,
            title="Sentiment Breakdown",
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        if not emo_agg.empty:
            fig = px.bar(
                emo_agg.head(6), x='emotion', y='percentage',
                color='emotion', color_discrete_map=EMO_PALETTE,
                labels={'percentage': 'Share (%)'},
                title="Emotion Distribution (%)",
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
