# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# --- Standard Libraries ---
import re

# --- Third-Party Utility Libraries ---
import matplotlib.pyplot as plt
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

            # Compute LIME outputs (HTML, Matplotlib figure, and weights) for the top predicted class.
            class_names = ["negative", "neutral", "positive"]
            with st.spinner("Analyzing with LIME..."):
                explainer = LimeTextExplainer(class_names=class_names)
                explanation = explainer.explain_instance(
                    text_instance=text_input,
                    classifier_fn=predict_function,
                    num_features=5,
                    num_samples=500,
                    top_labels=1,
                )
                # Use the actual predicted label index to avoid KeyError when top_labels=1.
                top_label = explanation.top_labels[0]
                html_data = explanation.as_html()
                feature_weights = explanation.as_list(label=top_label)

                # Generate and style the static Matplotlib figure for dark mode readability.
                explanation_figure = explanation.as_pyplot_figure(label=top_label)
                explanation_figure.patch.set_facecolor("#1E1E1E")
                ax = explanation_figure.gca()
                ax.set_facecolor("#1E1E1E")
                ax.title.set_color("#FFFFFF")
                ax.tick_params(colors="#E0E0E0")
                for spine in ax.spines.values():
                    spine.set_color("#444444")

            # Extract LIME <head> and <body> contents to avoid nesting a full HTML document inside a div.
            head_match = re.search(r"<head[^>]*>(.*)</head>", html_data, flags=re.DOTALL | re.IGNORECASE)
            body_match = re.search(r"<body[^>]*>(.*)</body>", html_data, flags=re.DOTALL | re.IGNORECASE)
            lime_head = head_match.group(1) if head_match else ""
            lime_body = body_match.group(1) if body_match else html_data

            # Override LIME's default black text, inner overflow box, and scrollbar styles for dark mode.
            style_block = """
            <style>
                html, body {
                    margin: 0 !important;
                    padding: 0 !important;
                    background-color: transparent !important;
                    color: #FFFFFF !important;
                    color-scheme: dark;
                    scrollbar-color: #555555 #1E1E1E;
                }
                .lime-card .lime,
                .lime-card .lime p,
                .lime-card .lime h2,
                .lime-card .lime h3,
                .lime-card .lime span,
                .lime-card .lime div,
                .lime-card .lime table,
                .lime-card .lime th,
                .lime-card .lime td {
                    color: #FFFFFF !important;
                }
                .lime-card svg text,
                .lime-card svg tspan {
                    fill: #FFFFFF !important;
                }
                .lime-card span[style*="background-color"] {
                    color: #FFFFFF !important;
                    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.75);
                    border-radius: 3px;
                    padding: 1px 4px;
                }
                .lime-card .lime.text_div,
                .lime-card div[style*="overflow"] {
                    max-width: 100% !important;
                    max-height: none !important;
                    height: auto !important;
                    overflow: visible !important;
                    box-sizing: border-box !important;
                }
                .lime-card .lime.text_div span {
                    white-space: pre-wrap !important;
                    word-break: break-word !important;
                }
                .lime-card svg {
                    max-width: 100% !important;
                    height: auto !important;
                }
                .lime-table th, .lime-table td {
                    border-color: #444444 !important;
                }
                ::-webkit-scrollbar {
                    width: 8px;
                    height: 8px;
                }
                ::-webkit-scrollbar-track {
                    background: #1E1E1E;
                }
                ::-webkit-scrollbar-thumb {
                    background: #555555;
                    border-radius: 4px;
                }
            </style>
            """

            # Wrap LIME output inside a custom dark-mode card with clean HTML structure.
            lime_html_with_bg = f"""
            <!DOCTYPE html>
            <html>
            <head>
                {lime_head}
                {style_block}
            </head>
            <body>
                <div class="lime-card" style='background-color: #1E1E1E; padding: 25px; border-radius: 12px;
                            box-shadow: 0 8px 16px rgba(0,0,0,0.5); border-top: 6px solid #00C9FF;
                            font-family: "Segoe UI", Roboto, Helvetica, Arial, sans-serif;'>
                    <h2 style='color: #FFFFFF; margin-top: 0; margin-bottom: 5px; font-weight: 700;'>
                        🧠 AI Decision Breakdown
                    </h2>
                    <p style='color: #A0AEC0; font-size: 15px; margin-top: 0; margin-bottom: 25px; font-weight: 500;'>
                        A transparent view of which words positively or negatively impacted the sentiment prediction.
                    </p>
                    {lime_body}
                </div>
            </body>
            </html>
            """

            # Fit iframe height to the text length to eliminate unused blank space below the card.
            dynamic_height = min(750, max(500, 440 + (len(text_input) // 70) * 28))
            components.html(lime_html_with_bg, height=dynamic_height, scrolling=True)

            # Render the static Matplotlib figure generated by LIME and free memory.
            st.pyplot(explanation_figure)
            plt.close(explanation_figure)

            # Display signed feature weights relative to the predicted sentiment class.
            st.markdown("### ⚖️ Feature Impact Weights")
            st.caption(f"Weights are relative to the predicted class: **{class_names[top_label]}**")
            for feature, weight in feature_weights:
                st.markdown(f"- **{feature}**: `{weight:+.2f}`")
        else:
            # Warn user when submitting empty or whitespace-only text.
            st.warning("⚠️ Please enter a review before clicking Send.")


# ==============================================================================
# 5. TAB 2: BATCH PROCESSING (CSV/EXCEL)
# ==============================================================================
with tab_file:
    # File uploader widget scoped per language via key.
    uploaded_file = st.file_uploader(
        "Please upload your data here!",
        type=["csv", "xlsx"],
        key=f"data_{language}",
        help="Upload a CSV or Excel (.xlsx) file containing a column named 'comment' for batch analysis.",
    )

    # Proceed only after a file has been uploaded.
    if uploaded_file is not None:
        # Read CSV or Excel file safely based on file extension.
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.lower().endswith(".xlsx"):
                df = pd.read_excel(uploaded_file)
        except Exception as e:
            st.error(f"File Error: Could not read the uploaded file.\n\nDetails: {e}")
            st.stop()

        # Verify the required 'comment' column exists before processing.
        if "comment" not in df.columns:
            st.error("Invalid dataset: column 'comment' was not found. Please check your file and try again.")
            st.stop()

        # Drop missing or whitespace-only comments and reset row indices.
        df = df.dropna(subset=["comment"])
        df = df[df["comment"].astype(str).str.strip() != ""].reset_index(drop=True)

        # Stop early if no valid comments remain after filtering.
        if df.empty:
            st.warning("No valid comments found in the 'comment' column after removing empty rows.")
            st.stop()

        # Notify user and display raw dataset preview.
        st.toast("📂 Data successfully loaded. Preparing for processing...")
        st.write("📊 Preview Data:")
        st.dataframe(df.head(), use_container_width=True)

        # Run batch inference once per row only if prediction columns are missing.
        if "Sentiment" not in df.columns or "Confidence" not in df.columns:
            predictions = [
                nlp(comment, truncation=True, max_length=512)[0]
                for comment in df["comment"].astype(str)
            ]
            # Assign predicted labels and confidence scores to DataFrame columns.
            if "Sentiment" not in df.columns:
                df["Sentiment"] = [pred["label"] for pred in predictions]
            if "Confidence" not in df.columns:
                df["Confidence"] = [float(pred["score"]) for pred in predictions]

        # Display processed dataset preview.
        st.write("📊 Result:")
        st.dataframe(df.head())

        # Convert processed DataFrame to CSV bytes and render download button.
        csv = convert_for_download(df)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name=active_config["download_file"],
            mime="text/csv",
            icon=":material/download:",
            help="Download the analyzed dataset with predicted sentiment and confidence scores as a CSV file.",
        )

        # Aggregate sentiment counts and render pie chart.
        sentiment_counts = df["Sentiment"].value_counts().reset_index()
        sentiment_counts.columns = ["Sentiment", "Count"]
        fig = px.pie(
            sentiment_counts,
            names="Sentiment",
            values="Count",
            title="Sentiment Distribution",
        )
        st.plotly_chart(fig, use_container_width=True)

        # N-gram analysis controls (top K, target sentiment, and N-gram span).
        num_words = st.number_input(
            "How Many K?",
            min_value=1,
            max_value=10,
            value=5,
            help="Specify how many top frequent words or phrases (1 to 10) to display.",
        )
        selected_sentiment = st.selectbox(
            "Choose sentiment:",
            ["positive", "negative", "neutral"],
            help="Filter comments by sentiment label before extracting the most frequent words.",
        )
        ngram_range = st.slider(
            "Select an N-gram range:",
            1,
            3,
            (1, 1),
            help="Set the word sequence length for N-gram analysis (1 = single words, 2 = bigrams, 3 = trigrams).",
        )

        # Filter comments matching the selected sentiment label.
        filtered_corpus = df[df["Sentiment"] == selected_sentiment]["comment"].astype(str)

        # Guard against empty subsets before running keyword extraction.
        if filtered_corpus.empty:
            st.warning(f"No comments found for sentiment '{selected_sentiment}'.")
        else:
            try:
                # Extract top N-grams and convert results into a DataFrame.
                top_words = active_config["top_words_fn"](
                    corpus=filtered_corpus,
                    n=num_words,
                    ngram_range=ngram_range,
                )
                top_words_df = pd.DataFrame(top_words, columns=["Word", "Count"])

                # Render N-gram frequency table and bar chart.
                st.dataframe(top_words_df)
                st.bar_chart(
                    top_words_df,
                    x="Word",
                    y="Count",
                    x_label="Word",
                    y_label="Frequency",
                )
            except ValueError:
                # Handle empty vocabulary when only stopwords or short texts remain.
                st.info("No words to show for this sentiment.")

        # Compute sentence count (split on '.', '!', '?') and word count per comment.
        df["Sentence Length"] = df["comment"].astype(str).apply(
            lambda x: len([s for s in re.split(r"[.!?]+", x) if s.strip()])
        )
        df["Word Count"] = df["comment"].astype(str).apply(lambda x: len(x.split()))

        # Aggregate and display mean sentence length per sentiment.
        st.write("Average Sentence Length by Sentiment:")
        avg_sentence_length = (
            df.groupby("Sentiment")["Sentence Length"]
            .mean()
            .sort_values()
            .reset_index()
        )
        st.dataframe(avg_sentence_length)

        # Aggregate and display mean word count per sentiment.
        st.write("Average Word Count by Sentiment:")
        avg_word_count = (
            df.groupby("Sentiment")["Word Count"]
            .mean()
            .sort_values()
            .reset_index()
        )
        st.dataframe(avg_word_count)

        # Show completion notification.
        st.toast("📊 Data processing completed successfully.")
    else:
        # Prompt message when no file has been uploaded yet.
        st.write("⚠️ No file uploaded yet.")


# ==============================================================================
# 6. FOOTER
# ==============================================================================
# Display a subtle footer below the active tab content.
st.divider()
st.caption(
    f"Powered by `{active_config['model_name']}` | "
    "Sentiment labels: Positive, Neutral, Negative"
)
