# 📊 Review Sentiment Analyzer: English & Indonesian with RoBERTa and LIME

![Python](https://img.shields.io/badge/Python-3.10%20to%203.12-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B?logo=streamlit&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-RoBERTa-yellow?logo=huggingface&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![LIME](https://img.shields.io/badge/Explainability-LIME-32CD32)
![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

## 📌 Overview

**Review Sentiment Analyzer** is a Streamlit web application that reads reviews and comments in **English** or **Indonesian** and labels each one as **Positive**, **Neutral**, or **Negative**, together with a confidence score. Each language uses its own pre-trained **RoBERTa** model from Hugging Face, so the text is judged by a model that was prepared for that language.

The application works in two ways. You can type a single review and see not only the predicted sentiment but also a **LIME** explanation that highlights which words pushed the model toward its answer. You can also upload a CSV or Excel file, label every comment at once, and explore the result through a chart, frequent words, and simple text statistics.

> **Note:** This is an educational and portfolio project. The models can be wrong, so their labels should not be the only basis for an important decision.

### ✨ Key Features
* 🌍 **Two languages.** Choose English or Indonesian in the sidebar, and the app loads the matching model. Changing the language resets the inputs and results, so output from one model is not mixed with the other. The active language and model name are always shown in the sidebar.
* 💬 **Single text analysis.** Type a review and click **Send** to get its label and confidence score. The result box is green for positive, red for negative, and blue for neutral. This is a quick way to test how the model reads a particular sentence.
* 🧠 **Word-level explanation.** LIME shows up to five words that had the most influence on the predicted label. This helps you see whether the model relied on words that make sense. It is especially useful when a result looks surprising.
* 📂 **Batch processing.** Upload a `.csv` or `.xlsx` file with a `comment` column, and the app adds `Sentiment` and `Confidence` columns. Empty comments are removed before prediction. The processed table can be downloaded as a CSV file.
* 📈 **Sentiment distribution.** An interactive pie chart shows the share of each label in your file. It gives a quick picture of the overall mood without reading every row. You can hover over the slices to see the numbers.
* 🔤 **Frequent words and phrases.** Pick a sentiment and see the most common words, pairs of words, or three-word phrases in its comments. Common filler words are removed first. This gives clues about the topics that people mention.
* 📏 **Text statistics.** The app calculates the average number of sentences and words for each sentiment. You can use it to check, for example, whether negative comments tend to be longer in your own data.

---

## 🎯 Context & Problem Statement

Reviews and comments contain useful feedback, but they are written as free text. Reading a few is easy, while reading hundreds takes a long time and the conclusions depend on who is reading.

### 🧩 The Problem
1. **Free text is hard to summarize.** Comments cannot be counted the way star ratings can. Someone has to read each one before knowing whether the overall response is good or bad. The effort grows with every new comment.
2. **Feedback comes in more than one language.** A model that only understands English is not a good fit for Indonesian comments. Informal spelling and everyday expressions make this even more difficult. Each language needs a suitable model.
3. **A label alone does not build trust.** When a model only answers "negative", the user cannot tell why. It may have relied on a word that has nothing to do with the opinion. Without an explanation, mistakes are harder to notice.
4. **Models are not easy to use without code.** Loading a transformer requires installing libraries and writing a script. People who do not program have no simple way to try it. A web interface removes that barrier.

### 💡 The Solution
1. 🤖 **Automatic labeling.** The batch mode labels a whole file and summarizes it with a chart. You can then open the downloaded table and read the comments that need more attention. This gives a faster starting point than reading everything in order.
2. 🌍 **A model for each language.** English text goes to a RoBERTa model trained on social media text, and Indonesian text goes to an Indonesian RoBERTa classifier. You only need to pick the language. The rest of the interface stays the same.
3. 🧠 **LIME explanations.** The app creates many variations of your sentence by removing words, then observes how the prediction changes. Words whose removal changes the result the most are highlighted. This gives a readable hint about the model's behavior.
4. 🖥️ **A simple web interface.** A text box, a file uploader, and a few controls are enough to use both models. No code has to be written or edited. The results can be taken out as a CSV file.

---

## 🧩 Tech Stack Highlights

| Layer | Tool | Role |
| :--- | :--- | :--- |
| **Interface** | Streamlit | Builds the sidebar, tabs, controls, and download button using only Python |
| **English model** | [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | Classifies English text into three labels |
| **Indonesian model** | [`w11wo/indonesian-roberta-base-sentiment-classifier`](https://huggingface.co/w11wo/indonesian-roberta-base-sentiment-classifier) | Classifies Indonesian text into three labels |
| **Model runtime** | Transformers and PyTorch | Download the models and run predictions, with input cut at 512 tokens |
| **Explainability** | LIME | Estimates which words influenced a single prediction |
| **Data handling** | Pandas and `openpyxl` | Read CSV and Excel files and export the processed table |
| **Visualization** | Plotly and Streamlit charts | Draw the pie chart and the word frequency bar chart |
| **Text analysis** | Scikit-learn and NLTK | Count words and phrases and remove stopwords |
| **Caching** | `st.cache_resource` | Loads each model once instead of on every click |

---

## 🚀 How the App Works

### 💬 Single Text
1. **Predict.** The selected model reads your sentence and returns a label with a probability. Very long input is cut at 512 tokens, where a token is a word or a piece of a word.
2. **Create variations.** LIME makes 500 versions of the sentence with different words removed. All of them are scored by the same model, 16 at a time.
3. **Explain.** LIME compares the scores and estimates how much each word mattered for the predicted label. The weights can differ a little between runs, because the variations are random.

In the explanation, a word is shown as supporting or opposing the **predicted label**. For a negative prediction, for example, a supporting word is one that makes the text look more negative.

### 📂 Batch File
1. **Check the file.** The app reads the file, confirms that the `comment` column exists, and removes empty rows.
2. **Predict.** Each comment is scored one by one. If your file already has both `Sentiment` and `Confidence` columns, they are used as they are.
3. **Analyze.** The app shows the table, download button, pie chart, frequent words, and average sentence and word counts.

### 🔄 End to End Flowchart

```mermaid
flowchart TD
    A["Choose a language"] --> B{"Choose a tab"}
    B -- "Text" --> C["Predict with RoBERTa"]
    C --> D["LIME explanation"]
    B -- "File" --> E["Check the 'comment' column"]
    E --> F["Predict every comment"]
    F --> G["Table, CSV download, pie chart"]
    G --> H["Frequent words and text statistics"]
```

---

## 📷 Screenshots

### 🏡 Home Page
![Home UI](assets/home_ui.png)
*The sidebar holds the language selector, the active model, and a short guide. The main page shows the two tabs for text and file analysis.*

### 😊 Positive Review
![Positive result](assets/text_positive.png)
*A favorable English review is shown in a green box with its confidence score.*

### 😞 Negative Review
![Negative result](assets/text_negative.png)
*An unfavorable English review is shown in a red box with its confidence score.*

### 🧠 LIME Explanation
![LIME explanation](assets/lime_explanation.png)
*The words that influenced the prediction are highlighted, together with the probability of the explained label.*

### 🇮🇩 Indonesian Text
![Indonesian result](assets/text_indonesian.png)
*The same interface analyzes an Indonesian review with the Indonesian model.*

### 📂 Batch Result
![Batch result](assets/batch_result.png)
*The processed table includes the new Sentiment and Confidence columns and can be downloaded as CSV.*

### 🥧 Sentiment Distribution
![Sentiment distribution](assets/batch_chart.png)
*The pie chart shows the share of each sentiment in the uploaded file.*

### 🔤 Frequent Words
![Frequent words](assets/batch_ngram.png)
*The most frequent words for the selected sentiment are listed in a table and a bar chart.*

---

## 🏗️ Project Structure

```text
├── app.py                    # Streamlit interface, LIME explanation, batch analysis
├── utils.py                  # Model loading, word counting, CSV export
├── requirements.txt          # Pinned Python dependencies
├── sample_data/
│   ├── english_reviews.csv   # 10 English comments
│   └── indo_reviews.xlsx     # 10 Indonesian comments
├── assets/                   # Screenshots used in this README
├── LICENSE
└── README.md
```

---

## 💻 Installation & Usage

### 📋 Prerequisites
* **Python 3.10 to 3.12.** The pinned library versions are meant for this range. A virtual environment keeps them separate from your other projects.
* **Disk space and memory.** PyTorch and the two RoBERTa models are large. Check that you have several gigabytes of free space.
* **An internet connection at the first start.** The models and the NLTK stopword list are downloaded when first needed. No API key is required.

### 🛠️ Run It Locally

#### 1. Clone the Repository
```bash
git clone https://github.com/viochris/Simple-Sentiment-Analysis.git
cd Simple-Sentiment-Analysis
```

#### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

#### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 4. Run the App
```bash
streamlit run app.py
```
Then open `http://localhost:8501`.

### 🧭 How to Use It

**Single text:** choose a language in the sidebar, open the **Text** tab, write a review, and click **Send**. The LIME explanation takes longer than the prediction itself, especially without a GPU.

**Batch file:** open the **File** tab and upload your data. You can try `sample_data/english_reviews.csv` with English selected, or `sample_data/indo_reviews.xlsx` with Indonesian selected.

### 📑 File Rules
* The file must have a column named exactly `comment`. The name is case sensitive. Other columns are kept in the output.
* Only the first sheet of an Excel file is read. Move your data there before uploading. Rows with an empty comment are removed.
* Choose the language that matches your file. A model can still return a label for the wrong language, but that label should not be trusted.

---

## ✅ Conclusion

This project brings multilingual sentiment analysis and explanation into one small web application. It is useful for exploring a set of comments and for seeing what a model pays attention to. Important decisions still need a person to read the comments and judge the context.

---

## 💪 Strengths
* **Two languages in one app.** The same workflow serves English and Indonesian text. Each has its own model.
* **Explainable single predictions.** LIME gives a visual hint about why a label was chosen. This makes surprising results easier to inspect.
* **From raw file to summary.** A file can be labeled, visualized, and exported without writing code.
* **Simple structure.** The interface is in `app.py` and the helper functions are in `utils.py`. This keeps the project easy to read.

---

## ⚠️ System Limitations
* **Not trained on your domain.** The models are used as published and were not fine-tuned on this project's data. Accuracy on your own comments has not been measured here.
* **Sarcasm and mixed opinions.** A comment that praises and complains at once receives only one label. Sarcasm can easily be misread.
* **LIME is an approximation.** It describes the model's behavior around one sentence and does not prove why the model answered that way. Results can vary between runs.
* **Speed.** The app runs the models on the server's processor when no GPU is available. LIME and large files can take a while, and free hosting may limit the CPU.
* **Fixed column name.** Files have to use `comment`. Other column names need to be renamed first.

---

## 🔮 Future Work
* **Measure accuracy.** Label a small set of real comments by hand and compare them with the predictions. This would show how far the models can be trusted.
* **Faster batch processing.** Scoring several comments at once would reduce the waiting time for large files. A progress bar would also help.
* **Flexible columns.** Letting the user choose the text column would remove the need to rename headers. A sheet selector would do the same for Excel.

---

## 📄 License
This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---
**Author:** [Silvio Christian Joe](https://www.linkedin.com/in/silvio-christian-joe)

*"Turning unstructured text into actionable insights."*
