# 📊 Review Sentiment Analyzer: English & Indonesian with RoBERTa and LIME

![Python](https://img.shields.io/badge/Python-3.10%20to%203.12-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B?logo=streamlit&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-RoBERTa-yellow?logo=huggingface&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![LIME](https://img.shields.io/badge/Explainability-LIME-32CD32)
![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://simple-sentiment-analysis-web.streamlit.app/)

## 📌 Overview

**Review Sentiment Analyzer** is a Streamlit web application that reads reviews and comments in **English** or **Indonesian** and labels each one as **Positive**, **Neutral**, or **Negative**, together with a confidence score. Each language uses its own pre-trained **RoBERTa** model from Hugging Face, so the text is judged by a model that was prepared for that language. It was built to make sentiment models approachable, so a visitor can try them in a browser without writing code, then look more closely at why a particular sentence received its answer.

The application works in two ways. You can type a single review and see not only the predicted sentiment but also a **LIME** explanation that highlights which words pushed the model toward its answer. You can also upload a CSV or Excel file, label every comment at once, and explore the result through a chart, frequent words, and simple text statistics. Both ways share the same model for the selected language, which means a sentence checked on its own and the same sentence inside a file are judged by the same classifier.

🔗 **Try it live:** [Review Sentiment Analyzer on Streamlit Cloud](https://simple-sentiment-analysis-web.streamlit.app/). The demo runs on free hosting, so the first visit can take a while if the app has been asleep, and predictions or explanations may be slow when the server is busy. Nothing has to be installed to try it. The hosted version is the quickest way to see the features before deciding whether to run the project on your own computer.

> **Note:** This is an educational and portfolio project. The models can be wrong, so their labels should not be the only basis for an important decision. Before using a result for real work, read the original comment and check whether the label matches what the writer meant. The project is meant for learning how sentiment models behave and for demonstrating how their predictions can be explored. They should also not be used to judge a person, such as an employee or a customer, from a single comment. Treat every result as a first impression that helps you decide what to read more carefully.

### ✨ Key Features
* 🌍 **Two languages.** Choose English or Indonesian in the sidebar, and the app loads the matching model. Changing the language clears the displayed results and the uploaded file, so output from one model is not mixed with the other, although text already typed in the box stays there. The active language and model name are always shown in the sidebar. You do not need to restart the app to switch between the two. This makes it easy to see which classifier is responsible for the answer you are looking at.
* 💬 **Single text analysis.** Type a review and click **Send** to get its label and confidence score. The result box is green for positive, red for negative, and blue for neutral. This is a quick way to test how the model reads a particular sentence. The confidence score is shown with two decimals, so you can see how strongly the model leans toward its answer. Each click analyzes one piece of text, and you can edit the sentence and click again as often as you like to see how small changes in wording affect the answer.
* 🧠 **Word-level explanation.** LIME shows up to five words that had the most influence on the predicted label. This helps you see whether the model relied on words that make sense. It is especially useful when a result looks surprising. The explanation appears below the result as highlighted text and a small bar chart of word weights. The words are chosen for the label the model predicted, so the same word can be important in one sentence and hardly matter in another.
* 📂 **Batch processing.** Upload a `.csv` or `.xlsx` file with a `comment` column, and the app adds `Sentiment` and `Confidence` columns. Empty comments are removed before prediction. The processed table can be downloaded as a CSV file. This saves you from copying comments one by one, and your other columns stay next to the new results. After prediction, a preview of the first five rows lets you confirm that the columns were read and filled as expected before you download the file.
* 📈 **Sentiment distribution.** An interactive pie chart shows the share of each label in your file. It gives a quick picture of the overall mood without reading every row. You can hover over the slices to see the numbers. It is useful for reports or presentations where you need to show the general response in one image. The chart only contains labels that actually appear in your data, so a label with no comments is not drawn at all.
* 🔤 **Frequent words and phrases.** Pick a sentiment and see the most common words, pairs of words, or three-word phrases in its comments. Common filler words are removed first. This gives clues about the topics that people mention. You can change how many items are listed, from one to ten, and the table and bar chart update to match your choice. The list comes with both a table and a bar chart, which lets you read the exact counts and compare them visually at the same time.
* 📏 **Text statistics.** The app calculates the average number of sentences and words for each sentiment. You can use it to check, for example, whether negative comments tend to be longer in your own data. These numbers are simple counts, so they describe how people write and not why they feel that way. Look at the comments themselves before drawing a conclusion from the averages. The two averages are shown in separate tables, sorted from the smallest value to the largest, so differences between the groups are easy to spot.

---

## 🎯 Context & Problem Statement

Reviews and comments contain useful feedback, but they are written as free text. Reading a few is easy, while reading hundreds takes a long time and the conclusions depend on who is reading. A tool that gives a first label to every comment can shorten this work, as long as people can still check how the labels were produced and read the comments that matter most. Teams, students, or researchers who collect this kind of text often need a quick first overview before they decide which parts deserve a detailed reading.

### 🧩 The Problem
1. **Free text is hard to summarize.** Comments cannot be counted the way star ratings can. Someone has to read each one before knowing whether the overall response is good or bad. The effort grows with every new comment. Important complaints can also be buried among many short and repetitive messages, where they are easy to overlook. A long list of opinions can easily leave the reader with a vague impression that is shaped by whichever comments happened to be the most memorable.
2. **Feedback comes in more than one language.** A model that only understands English is not a good fit for Indonesian comments. Informal spelling and everyday expressions make this even more difficult. Each language needs a suitable model. Running the wrong model on a comment can give a confident answer that has little to do with what was written. Many apps and services in Indonesia receive feedback in both languages, so a tool that handles only one of them would leave part of the picture out.
3. **A label alone does not build trust.** When a model only answers "negative", the user cannot tell why. It may have relied on a word that has nothing to do with the opinion. Without an explanation, mistakes are harder to notice. This matters when someone has to decide whether the result is good enough to act on or needs a closer look. This is a particular concern with short comments, where a single unusual word, a joke, or a typing mistake can change how the whole sentence is read.
4. **Models are not easy to use without code.** Loading a transformer requires installing libraries and writing a script. People who do not program have no simple way to try it. A web interface removes that barrier. Even a small task such as checking one sentence would require some setup before any answer could be seen. Without an interface, each new input also has to be written into the code and run again, which makes trying several variations slow and tiring.

### 💡 The Solution
1. 🤖 **Automatic labeling.** The batch mode labels a whole file and summarizes it with a chart. You can then open the downloaded table and read the comments that need more attention. This gives a faster starting point than reading everything in order. Because the same model and steps are used for every row, the labels are produced in a consistent way. The downloaded file can be sorted by label or confidence, so the negative comments or the uncertain ones can be reviewed first.
2. 🌍 **A model for each language.** English text goes to a RoBERTa model trained on social media text, and Indonesian text goes to an Indonesian RoBERTa classifier. You only need to pick the language. The rest of the interface stays the same. Both models return the same three labels, so the charts and tables work in the same way for either language. Only the model for the selected language is requested, and it is kept in the cache after it has been loaded, so switching back to it is faster while the app stays running.
3. 🧠 **LIME explanations.** The app creates many variations of your sentence by removing words, then observes how the prediction changes. Words whose removal changes the result the most are highlighted. This gives a readable hint about the model's behavior. The explanation is created on request for the sentence you typed, using the same model that made the prediction. Because only the sentence and the model's probabilities are needed, the same approach works for both languages without any change to the explanation code.
4. 🖥️ **A simple web interface.** A text box, a file uploader, and a few controls are enough to use both models. No code has to be written or edited. The results can be taken out as a CSV file. The buttons and inputs have short help texts, and the sidebar explains the basic steps, so a new user can get started without reading the code. The layout keeps the everyday actions in the main area and the settings at the side, which lets attention stay on the text and its result.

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

## 🧭 Page Layout and Controls

The page is divided into a sidebar and a main area. The sidebar holds the settings and short explanations, while the main area shows the title, three summary values (active language, number of labels, and maximum tokens), and the two working tabs. A footer under the tabs repeats the name of the model that is currently in use. On a narrow screen such as a phone, the sidebar is usually folded away and can be opened with the arrow at the top of the page.

| Control | Where | What it does |
| :--- | :--- | :--- |
| **Choose Language** | Sidebar | Selects English or Indonesian and therefore which model is loaded. It applies to both tabs |
| **How to Use** and **Key Features** | Sidebar | Two sections that can be opened to read a short guide and a summary of what the app offers |
| **Write Your Sentiment Here** | Text tab | A text box for one review or comment. Text that contains only spaces is rejected with a warning |
| **Send** | Text tab | Runs the prediction and then builds the LIME explanation for the predicted label |
| **File uploader** | File tab | Accepts one `.csv` or `.xlsx` file. Each language keeps its own uploader |
| **Download CSV** | File tab | Saves all processed rows as `sentiment_english.csv` or `sentiment_indonesian.csv` |
| **How Many K?** | File tab | Sets how many words or phrases are listed, from 1 to 10, with 5 as the starting value |
| **Choose sentiment** | File tab | Picks which label's comments are used for the word frequency list |
| **N-gram range** | File tab | Sets the phrase length, from single words (1) up to three-word phrases (3) |

---

## 🚀 How the App Works

### 💬 Single Text
1. **Predict.** The selected model reads your sentence and returns a label with a probability. Very long input is cut at 512 tokens, where a token is a word or a piece of a word. The label and its confidence score are displayed immediately in a colored box, before the slower explanation step starts, so you do not have to wait to see the answer. The same call is used for both languages, and only the loaded model differs. A sentence that is empty or only contains spaces never reaches the model, because a warning is shown instead.
2. **Create variations.** LIME makes 500 versions of the sentence with different words removed. All of them are scored by the same model, 16 at a time. Each version keeps only part of your original words. By comparing them, LIME can observe what happens to the prediction when certain words are missing, without needing to look inside the model itself. If removing words leaves a variation completely empty, it is replaced with a single period, so that the model always receives something it can process.
3. **Explain.** LIME compares the scores and estimates how much each word mattered for the predicted label. The weights can differ a little between runs, because the variations are random. The five words with the largest weights are shown. A longer bar means a stronger estimated influence on that label, but it should be read as a guide and not as an exact measurement of the model's reasoning. The result is then turned into an interactive panel with a dark design that matches the rest of the app, and you can scroll inside it if the sentence is long.

In the explanation, a word is shown as supporting or opposing the **predicted label**. For a negative prediction, for example, a supporting word is one that makes the text look more negative. Read the bars together with the highlighted sentence, because the same word can play a different role in another sentence. The probability panel next to them shows how the model divided its confidence among the three labels. This is why the chart shows the label name and its opposite, instead of always using the words positive and negative for the two sides.

### 📂 Batch File
1. **Check the file.** The app reads the file, confirms that the `comment` column exists, and removes empty rows. If the file cannot be read, the column is missing, or no text remains after cleaning, a message explains the problem. No prediction is run in those cases, so you can correct the file and upload it again. CSV and Excel files are read with Pandas, and the choice between them is made from the file extension, regardless of whether it is written in capital letters.
2. **Predict.** Each comment is scored one by one. If your file already has both `Sentiment` and `Confidence` columns, they are used as they are. Every label comes from the model for the language selected in the sidebar, and long comments are cut at 512 tokens. Larger files take more time, so keep the page open until the results appear. Predictions are produced for the rows in their original order, so each label stays on the same row as the comment that it describes.
3. **Analyze.** The app shows the table, download button, pie chart, frequent words, and average sentence and word counts. The word frequency controls let you switch between sentiments and phrase lengths. A message appears if the selected sentiment has no comments, or if only very common words remain after filtering. Changing the number of words, the sentiment, or the phrase length updates the list, although the page runs again each time a control is changed.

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

## 🔎 Understanding the Results

### 🏷️ Labels and Confidence
Every prediction has one of three labels: **positive**, **neutral**, or **negative**. The confidence is the probability that the model gives to the winning label, so it shows how strongly the model prefers that label over the other two. It is shown with two decimals for single text and with more decimals in the batch table. A value of 1.00 is the result of rounding and does not mean that the model cannot be wrong. Because the three probabilities add up to one, a winning label with a value near 0.50 still leaves a lot of room for the other two, and such comments are worth reading yourself.

### 🧠 Reading the LIME Explanation
The panel **AI Decision Breakdown** has three parts. The probability bars show how the model divided its answer among the three labels, the word chart lists up to five words with their estimated weights, and the highlighted text shows where those words appear in your sentence. The word chart has two sides: words that support the predicted label, and words that argue against it, which appear under "NOT" followed by the label name. The explanation is generated only for the winning label, so it does not describe in detail why each of the other two labels received its share of the probability.

### 🔤 Reading the Word Frequencies
Words are converted to lowercase and counted across all comments that received the selected label. Common words are removed first, using the English list from Scikit-learn or the Indonesian list from NLTK, where "luar" and "biasa" are kept so that the phrase "luar biasa" is not lost. Because this removal happens before phrases are built, a two-word or three-word phrase can join words that were not next to each other in the original sentence. Single characters are ignored by the counting tool, and different forms of a word, such as "crash" and "crashes", are counted separately because no stemming is applied.

### 📏 Reading the Text Statistics
A sentence is counted by splitting the comment at periods, exclamation marks, and question marks, while a word is any group of characters separated by spaces. The app then shows the average of both values for each label. These rules are deliberately simple, so abbreviations, emojis, or missing punctuation can change the counts. They are meant for comparing groups within the same file, and they should not be read as a formal measure of writing quality or of how strongly someone feels.

### 🧪 Example Batch Results

The table below comes from the first five rows of the English sample file, as shown in the screenshot of the batch result. The confidence values are the raw probabilities of the winning label, and they may differ slightly if the model or the library versions change in the future.

| Comment | Sentiment | Confidence |
| :--- | :---: | :---: |
| *This app is really great!* | positive | 0.9875 |
| *Slow and often crashes, so annoying* | negative | 0.9363 |
| *The design is cool but sometimes it errors.* | negative | 0.5321 |
| *Love the new update, runs very smoothly now.* | positive | 0.9887 |
| *Terrible customer support, nobody answers my emails.* | negative | 0.9505 |

The third comment is a good example of a mixed opinion. It contains both praise and a complaint, and the low confidence shows that the model was much less certain about it than about the other four comments. Sorting a downloaded file by confidence is an easy way to find more comments like this one, since they are the ones where a human reading adds the most value.

---

## 📷 Screenshots

### 🏡 Home Page
![Home UI](assets/home_ui.png)
*The sidebar holds the language selector, the active model, and a short guide. The main page shows the two tabs for text and file analysis. The top of the page shows the active language, the number of labels, and the maximum input length. The name of the model in use is also repeated at the bottom of the page, so it is always clear which one produced a result. From here you can type a sentence right away or switch to the File tab, and the two guide sections in the sidebar can be opened whenever you need a reminder.*

### 😊 Positive Review
![Positive result](assets/text_positive.png)
*A favorable English review is shown in a green box with its confidence score. In this example the sentence praises the app and its ease of use, and the model labels it positive with a confidence of 0.99. The label and score are placed directly under the input, so the sentence and its result can be read together. It is a straightforward case, because the words in the sentence all point in the same direction and there is no complaint mixed into the praise.*

### 😞 Negative Review
![Negative result](assets/text_negative.png)
*An unfavorable English review is shown in a red box with its confidence score. Here the sentence complains that the app is slow and keeps crashing, and the model labels it negative with a confidence of 0.93. The same sentence is used for the LIME explanation below, which shows the words behind this answer. The color of the box makes the outcome visible at a glance, while the number underneath shows how strongly the model preferred this label over the other two.*

### 🧠 LIME Explanation
![LIME explanation](assets/lime_explanation.png)
*The words that influenced the prediction are highlighted, together with the probability of the explained label. For the sentence about a slow app, the words "crashes" and "slow" have the largest weights toward the negative label. Other words such as "app" and "is" have much smaller bars, which means they changed the prediction very little. The highlighted sentence at the bottom connects the bars to the original text, so you can see exactly where the influential words appear.*

### 🇮🇩 Indonesian Text
![Indonesian result](assets/text_indonesian.png)
*The same interface analyzes an Indonesian review with the Indonesian model. The sidebar shows that Indonesian is selected, and the sentence praises the app for being very good and helpful. The model labels it positive with a confidence of 1.00 after rounding, which does not mean that the answer is certain to be correct. Informal or regional expressions may behave differently from this clear example, so it is worth trying sentences that look like the comments you actually receive.*

### 📂 Batch Result
![Batch result](assets/batch_result.png)
*The processed table includes the new Sentiment and Confidence columns and can be downloaded as CSV. The preview shows the first five rows of the English sample file, including a mixed comment about the design and errors. That comment is labeled negative with a much lower confidence than the others, so it is a good one to check by hand. The rest of the rows are not shown in the preview, but they are processed in the same way and are all included when you press the download button.*

### 🥧 Sentiment Distribution
![Sentiment distribution](assets/batch_chart.png)
*The pie chart shows the share of each sentiment in the uploaded file. For the English sample file, 60% of the comments are labeled negative and 40% positive, and no comment is labeled neutral. These figures come from only ten example comments, so they demonstrate the feature and are not a finding about any real product. The legend next to the chart matches each color with its label, and hovering over a slice reveals the number of comments it represents.*

### 🔤 Frequent Words
![Frequent words](assets/batch_ngram.png)
*The most frequent words for the selected sentiment are listed in a table and a bar chart. With the negative sentiment selected, the list includes words such as slow, crashes, and annoying. Each word appears only once because the sample file is very small, so a larger dataset would be needed before the ranking says anything meaningful. The controls above the table allow you to switch to positive or neutral comments, ask for more words, or look for two-word and three-word phrases instead.*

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
* **Python 3.10 to 3.12.** The pinned library versions are meant for this range. A virtual environment keeps them separate from your other projects. If you have a newer or older Python installed, create the environment with one of the supported versions. This avoids installation errors, especially with PyTorch and NumPy, which only provide packages for certain Python versions. You can check the installed version by running `python --version` in a terminal before you create the virtual environment for this project.
* **Disk space and memory.** PyTorch and the two RoBERTa models are large. Check that you have several gigabytes of free space. Installing the libraries and downloading the models both take time on the first run. A computer with a GPU is not required, but predictions and LIME explanations are noticeably slower when only the processor is used. Each language model is downloaded separately, so you only need the second one if you select that language in the sidebar.
* **An internet connection at the first start.** The models and the NLTK stopword list are downloaded when first needed. No API key is required. Later runs reuse the files that are already stored on your computer. If the download is interrupted, check your connection and start the app again, since a model that was not fully downloaded cannot be loaded. No account, token, or paid service is required, because both models are publicly available and run inside the application itself.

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
Then open `http://localhost:8501`. Streamlit usually opens this address in your default browser automatically. The page takes longer to appear the first time you select each language, because its model has to be downloaded and loaded into memory. Press `Ctrl+C` in the terminal when you want to stop the app. If port 8501 is already in use, Streamlit chooses another one and prints the correct address in the terminal, so open the address shown there.

### 🧭 How to Use It

**Single text:** choose a language in the sidebar, open the **Text** tab, write a review, and click **Send**. The LIME explanation takes longer than the prediction itself, especially without a GPU. Complete sentences with a clear opinion are the easiest to read for the model. If the result is surprising, try rewording the sentence and compare both the label and the highlighted words. You can also test the same idea with a positive and a negative wording to get a feeling for how confident the model is in each case.

**Batch file:** open the **File** tab and upload your data. You can try `sample_data/english_reviews.csv` with English selected, or `sample_data/indo_reviews.xlsx` with Indonesian selected. After the results appear, download the CSV and use the controls under the pie chart to explore the words for each sentiment. The average sentence and word counts are shown at the bottom of the page. Make sure the language matches the file before uploading, because changing the language afterwards clears the uploader and you would need to select the file again.

### 📑 File Rules
* The file must have a column named exactly `comment`. The name is case sensitive. Other columns are kept in the output. A header such as `Comment` or `komentar` is rejected with an error message, so rename the column before uploading. Columns with IDs, dates, or product names can stay in the file, because only the `comment` column is read by the model. A file that is damaged or cannot be parsed also produces an error message, which includes the technical detail to help you find the cause.
* Only the first sheet of an Excel file is read. Move your data there before uploading. Rows with an empty comment are removed. Other sheets are ignored without a warning, which is easy to miss in a workbook with several tabs. Keeping an ID column is helpful, since it lets you match each result with the original record after empty rows have been removed. Before uploading a workbook, open it and check that the first row of the first sheet contains the column names, with no title or blank rows above them.
* Choose the language that matches your file. A model can still return a label for the wrong language, but that label should not be trusted. For a file that mixes English and Indonesian, split it into two files and analyze each with its own language setting. This gives each comment a model that was prepared for it and makes the summary charts easier to interpret. If your file already contains `Sentiment` and `Confidence` columns from an earlier run, remove them first when you want the current model to label the comments again.

---

## 🛠️ Troubleshooting

| Problem | Likely cause | What to do |
| :--- | :--- | :--- |
| *Column 'comment' was not found* | The header has a different name or different capital letters | Rename the column to `comment` in lowercase and upload the file again |
| *pyarrow requires NumPy 2.0 or newer* | A newer `pyarrow` was installed next to the pinned NumPy | Install from `requirements.txt`, which pins `pyarrow==17.0.0` |
| The explanation takes very long | LIME scores 500 variations with a large model on the processor | Wait for the spinner to finish, or try a shorter sentence |
| Streamlit Cloud says the app is throttled | The app used much of the free processor allowance | Wait until the time shown in the notice, since the app keeps running more slowly in the meantime |
| *No words to show for this sentiment* | Only very common words remain after filtering | Use more or longer comments, or choose another sentiment |

---

## ✅ Conclusion

This project brings multilingual sentiment analysis and explanation into one small web application. It is useful for exploring a set of comments and for seeing what a model pays attention to, whether you are checking a single sentence or summarizing a whole file. Important decisions still need a person to read the comments and judge the context. It also shows how a ready-made transformer can be combined with an explanation method and simple text statistics to make its answers easier to examine.

---

## 💪 Strengths
* **Two languages in one app.** The same workflow serves English and Indonesian text. Each has its own model. You can switch languages from the sidebar without learning a second interface, which makes it easy to try the same kind of sentence in both and see how each model responds to it. This is especially helpful for people who collect feedback from users who write in either language and want one place to check both.
* **Explainable single predictions.** LIME gives a visual hint about why a label was chosen. This makes surprising results easier to inspect. Users can check whether the important words are the ones they expected. When they are not, that is a useful warning that the prediction deserves a closer look before anyone relies on it. Seeing the influential words also helps when presenting the project, because the audience can follow the reasoning on screen instead of only seeing a label.
* **From raw file to summary.** A file can be labeled, visualized, and exported without writing code. The same page covers labeling, charts, common words, and simple statistics, so the data does not have to be moved between several tools. The CSV export keeps the results available for further work in a spreadsheet. This lowers the effort needed to get a first overview, especially for someone who is comfortable with spreadsheets but not with programming.
* **Simple structure.** The interface is in `app.py` and the helper functions are in `utils.py`. This keeps the project easy to read. Someone reading the code can follow the page layout in one file and look up model loading or word counting in the other. This also makes it easier to replace a model or add another language later. The settings for each language are also collected in one place near the top of the code, which keeps the two paths consistent with each other.

---

## ⚠️ System Limitations
* **Not trained on your domain.** The models are used as published and were not fine-tuned on this project's data. Accuracy on your own comments has not been measured here. Comments about a very specific product or field may use words in ways the models did not learn. Testing a sample of your own comments and checking the labels by hand is the safest way to judge whether the results are usable. Model pages on Hugging Face describe how each model was trained, and reading them is helpful before deciding whether it suits your kind of text.
* **Sarcasm and mixed opinions.** A comment that praises and complains at once receives only one label. Sarcasm can easily be misread. Short or informal comments can also be ambiguous even for a human reader. In a summary chart these cases are counted like any other, so the percentages can hide disagreement or uncertainty inside individual comments. The neutral label does not solve this either, since it is a separate class and is not a guaranteed way of marking comments that contain both sides.
* **LIME is an approximation.** It describes the model's behavior around one sentence and does not prove why the model answered that way. Results can vary between runs. The method only changes which words are present, so it does not capture every way that word order or context affects the model. Use it to spot suspicious behavior, not as proof that a prediction is right. A word that receives a large weight may simply be common in similar training examples, so an explanation can look convincing even when the label is wrong.
* **Speed.** The app runs the models on the server's processor when no GPU is available. LIME and large files can take a while, and free hosting may limit the CPU. Comments in a file are scored one at a time, so the waiting time grows with the number of rows. On a shared free server, the app can also be slowed down after heavy use, especially when LIME is run repeatedly. Because the whole page runs from top to bottom after an interaction, the statistics and charts may also take a moment to reappear after you change a control.
* **Simplified phrases.** Stopwords are removed before phrases are formed, and the English list includes words such as "not". A phrase like "not good" therefore does not appear in the frequency list, so read the original comments before interpreting what a phrase means. The statistics are still useful for spotting topics, but they should be treated as keywords and not as quotations of what people actually wrote.
* **Fixed column name.** Files have to use `comment`. Other column names need to be renamed first. Excel files must also have the data on the first sheet. These fixed rules keep the code simple, but they mean that exports from other systems usually need a small amount of preparation before they can be analyzed. There is also no option to combine several text columns, so feedback that is split across columns has to be merged before it is uploaded.

---

## 🔮 Future Work
* **Measure accuracy.** Label a small set of real comments by hand and compare them with the predictions. This would show how far the models can be trusted. Accuracy, precision, and recall could then be reported for each language and each label. The results would show where the models struggle and whether a fine-tuned model for a specific domain would be worth the effort. A confusion matrix for each language would also make it clear which labels are mixed up most often, for instance whether neutral comments are read as negative.
* **Faster batch processing.** Scoring several comments at once would reduce the waiting time for large files. A progress bar would also help. The app already processes the LIME variations in groups, and the same idea could be applied to uploaded files. The speed gain should be measured, because it depends on the hardware and the length of the comments. Saving the finished result in the session would also prevent the same file from being scored again every time a chart control is changed.
* **Flexible columns.** Letting the user choose the text column would remove the need to rename headers. A sheet selector would do the same for Excel. The app could also remember the choice while the session is open. This would make it easier to analyze files from different sources and reduce the number of errors caused by a header that does not match exactly. Clear messages could then guide the user when the chosen column contains numbers or is mostly empty, instead of producing labels that have no meaning.

---

## 📄 License
This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details. In short, you may use, modify, and share the code, as long as the copyright notice and license text stay with it. The models downloaded from Hugging Face are separate works with their own terms, so check their model pages before using them elsewhere. The full license text in the repository is the authoritative version, and this short summary is only there to help you get an idea of what it allows.

---
**Author:** [Silvio Christian Joe](https://www.linkedin.com/in/silvio-christian-joe)

*"Turning unstructured text into actionable insights."*
