# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# --- Standard Libraries ---
import re

# --- Third-Party Utility Libraries ---
import numpy as np
import pandas as pd
import plotly.express as px

# --- Web Dashboard Framework ---
import streamlit as st
import streamlit.components.v1 as components

# --- Model Explainability ---
from lime.lime_text import LimeTextExplainer

# --- Local Module Imports ---
from utils import (
    convert_for_download,
    get_top_n_words_en,
    get_top_n_words_id,
    load_model,
)


# ==============================================================================
# 1. PAGE CONFIGURATION & LANGUAGE SETTINGS
# ==============================================================================
# Configure browser tab title and page layout.
st.set_page_config(
    page_title="Review Sentiment Analyzer",
    layout="centered",
)

# Map each supported language to its model, download filename, and N-gram helper.
LANGUAGE_CONFIG = {
    "English": {
        "model_name": "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "download_file": "sentiment_english.csv",
        "top_words_fn": get_top_n_words_en,
    },
    "Indonesian": {
        "model_name": "w11wo/indonesian-roberta-base-sentiment-classifier",
        "download_file": "sentiment_indonesian.csv",
        "top_words_fn": get_top_n_words_id,
    },
}


# ==============================================================================
# 2. SIDEBAR CONTROLS & MODEL LOADING
# ==============================================================================
# Place branding, instructions, and language selection inside the sidebar.
with st.sidebar:
    # Sidebar branding header and short subtitle.
    st.title("Sentiment Analyzer")
    st.caption("Multilingual Review Analysis & LIME Explainability")
    st.divider()
    st.subheader("Settings")

    language = st.selectbox(
        "Choose Language:",
        options=list(LANGUAGE_CONFIG.keys()),
        key="language",
        help="Select the language and matching RoBERTa model used for sentiment analysis.",
    )

# Initialize session state tracker for the active language.
if "last_language" not in st.session_state:
    st.session_state.last_language = language

# Reset other session state entries when language changes while keeping the selection.
if language != st.session_state.last_language:
    for key in list(st.session_state.keys()):
        if key != "language":
            del st.session_state[key]
    st.session_state.last_language = language
    st.rerun()

# Load the active language config and pre-trained RoBERTa pipeline.
active_config = LANGUAGE_CONFIG[language]
nlp = load_model(model_name=active_config["model_name"])

# Append active model details, usage guide, and credits to the sidebar.
with st.sidebar:
    st.divider()
    st.subheader("Active Configuration")
    st.info(
        f"**Language:** {language}  \n"
        f"**Model:** `{active_config['model_name']}`"
    )

    with st.expander("How to Use", expanded=False):
        st.markdown(
            "1. Choose **English** or **Indonesian** above.\n"
            "2. **Text tab:** Enter a single review to get its sentiment, confidence score, and LIME highlights.\n"
            "3. **File tab:** Upload a `.csv` or `.xlsx` file with a `comment` column for batch analysis and charts."
        )

    with st.expander("Key Features", expanded=False):
        st.markdown(
            "- RoBERTa-based sentiment classification\n"
            "- LIME word-level explanations\n"
            "- Batch CSV/Excel inference & export\n"
            "- Sentiment distribution & N-gram analysis"
        )

    st.divider()
    st.caption("Built with Streamlit, Transformers & LIME")
    st.caption("Authors: Silvio Christian, Joe")


# ==============================================================================
# 3. MAIN UI LAYOUT (TABS)
# ==============================================================================
# Display main page header, description, and quick overview metrics above the tabs.
st.title("Review Sentiment Analyzer")
st.markdown(
    "Analyze English and Indonesian reviews using **RoBERTa** Transformers "
    "with **LIME** explainability, batch file processing, and N-gram insights."
)

col_lang, col_classes, col_tokens = st.columns(3)
col_lang.metric("Active Language", language)
col_classes.metric("Classes", "3 Labels")
col_tokens.metric("Max Tokens", "512")

st.divider()

# Split the interface into single-text analysis and batch file processing tabs.
tab_text, tab_file = st.tabs(["Text", "File"])


# ==============================================================================
# 4. TAB 1: SINGLE TEXT ANALYSIS & LIME EXPLANATION
# ==============================================================================
with tab_text:
    # Input area for a single review or comment.
    text_input = st.text_area(
        "Write Your Sentiment Here",
        help="Enter a single review or comment to predict its sentiment and explain key words with LIME.",
    )

    # Trigger prediction and LIME explanation on button click.
    if st.button(
        "Send",
        use_container_width=True,
        help="Click to analyze the text above and generate a LIME explanation.",
    ):
        # Ensure input contains non-whitespace characters.
        if text_input.strip():
            # Run single-text inference with truncation capped at 512 tokens.
            prediction = nlp(text_input, truncation=True, max_length=512)[0]
            sentiment = prediction["label"]
            confidence = float(prediction["score"])

            # Map sentiment labels to green (positive), red (negative), or blue (neutral).
            sentiment_box = {
                "positive": st.success,
                "negative": st.error,
                "neutral": st.info,
            }.get(sentiment.lower(), st.info)

            # Display predicted sentiment and rounded confidence score.
            sentiment_box(
                f"**Sentiment:** {sentiment}  \n"
                f"**Confidence:** {confidence:.2f}"
            )

            # Classifier wrapper required by LIME to score perturbed text samples.
            def predict_function(texts):
                # Normalize array or single-string input into a list of strings.
                if isinstance(texts, np.ndarray):
                    texts = texts.tolist()
                if isinstance(texts, str):
                    texts = [texts]

                # Replace empty perturbations with '.' to avoid tokenizer errors.
                validated_texts = [
                    item if item and item.strip() else "."
                    for item in texts
                ]

                # Fetch probability scores for all classes per perturbed sample.
                predictions = nlp(
                    validated_texts,
                    top_k=None,
                    truncation=True,
                    max_length=512,
                    batch_size=16,
                )

                # Sort probabilities alphabetically by label to match LIME class_names order.
                scores = []
                for pred in predictions:
                    sorted_pred = sorted(pred, key=lambda x: x["label"])
                    scores.append([item["score"] for item in sorted_pred])

                return np.array(scores)

            # Compute LIME explanation HTML for the top predicted class.
            with st.spinner("Analyzing with LIME..."):
                explainer = LimeTextExplainer(class_names=["negative", "neutral", "positive"])
                explanation = explainer.explain_instance(
                    text_instance=text_input,
                    classifier_fn=predict_function,
                    num_features=5,
                    num_samples=500,
                    top_labels=1,
                )
                html_data = explanation.as_html
