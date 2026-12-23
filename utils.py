# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# --- Natural Language Processing (NLP) ---
import nltk
from nltk.corpus import stopwords

# --- Feature Extraction & ML Utilities ---
from sklearn.feature_extraction.text import CountVectorizer

# --- Deep Learning & AI Models ---
from transformers import pipeline

# --- Web Dashboard Framework ---
import streamlit as st


# ==============================================================================
# 1. NLTK RESOURCE CHECK & MODEL LOADING
# ==============================================================================
# Verify NLTK stopwords exist before downloading to avoid redundant checks.
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)


# Cache the Hugging Face pipeline so the model is loaded only once per session.
@st.cache_resource(show_spinner=False)
def load_model(model_name):
    """
    Loads and caches a Hugging Face sentiment analysis pipeline.
    """
    return pipeline("sentiment-analysis", model=model_name)


# ==============================================================================
# 2. N-GRAM EXTRACTION FUNCTIONS
# ==============================================================================
def get_top_n_words_en(corpus, n, ngram_range):
    """
    Extracts the top N most frequent words or n-grams from an English corpus.
    """
    # Initialize vectorizer with built-in English stopwords and fit to corpus.
    vec = CountVectorizer(ngram_range=ngram_range, stop_words="english").fit(corpus)

    # Transform corpus into a sparse term-document count matrix.
    bag = vec.transform(corpus)

    # Sum term counts across all documents.
    sum_words = bag.sum(axis=0)

    # Map vocabulary terms to their total integer counts.
    words_freq = [(word, int(sum_words[0, idx])) for word, idx in vec.vocabulary_.items()]

    # Sort descending by frequency and return the top N entries.
    return sorted(words_freq, key=lambda x: x[1], reverse=True)[:n]


def get_top_n_words_id(corpus, n, ngram_range):
    """
    Extracts the top N most frequent words or n-grams from an Indonesian corpus.
    """
    # Load Indonesian stopwords while keeping "luar" and "biasa" for phrases like "luar biasa".
    indonesian_stopwords = [
        word for word in stopwords.words("indonesian")
        if word not in {"luar", "biasa"}
    ]

    # Initialize vectorizer with the adjusted Indonesian stopwords and fit to corpus.
    vec = CountVectorizer(ngram_range=ngram_range, stop_words=indonesian_stopwords).fit(corpus)

    # Transform corpus into a sparse term-document count matrix.
    bag = vec.transform(corpus)

    # Sum term counts across all documents.
    sum_words = bag.sum(axis=0)

    # Map vocabulary terms to their total integer counts.
    words_freq = [(word, int(sum_words[0, idx])) for word, idx in vec.vocabulary_.items()]

    # Sort descending by frequency and return the top N entries.
    return sorted(words_freq, key=lambda x: x[1], reverse=True)[:n]


# ==============================================================================
# 3. FILE EXPORT UTILITIES
# ==============================================================================
def convert_for_download(df):
    """
    Serializes a Pandas DataFrame into a UTF-8 CSV byte string for Streamlit downloads.
    """
    # Exclude the DataFrame index and encode output as UTF-8 bytes.
    return df.to_csv(index=False).encode("utf-8")
