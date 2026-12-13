# Email Spam Classification (Machine Learning & NLP)


A machine learning classification project that detects whether an email is **Spam** or **Normal (Ham)** based on its text content.


## Overview
- **Goal:** Build and evaluate text classification models capable of distinguishing unwanted spam emails from legitimate messages.
- **Dataset:** `spam_dataset.csv` — 1,000 labeled emails (`500` Spam, `500` Normal) with `message_content` and `is_spam` columns.
- **Tech Stack:** Python, Pandas, NumPy, Regular Expressions (`re`), Scikit-learn, Matplotlib.


## Methodology
1. **Exploratory Data Analysis (EDA):** Checked for missing values and verified balanced class distribution (50/50 split).
2. **Text Preprocessing:** Lowercased text, removed URLs (`http`/`www`), stripped punctuation and numbers, and normalized whitespace.
3. **Feature Extraction:** Split data into 80% training and 20% testing sets with stratification, then vectorized text using **TF-IDF** (`stop_words="english"`, `max_features=3000`).
4. **Model Training & Evaluation:** Trained **Multinomial Naive Bayes** and **Logistic Regression**, achieving **100% accuracy** on the test set.
5. **Inference & Interpretability:** Tested predictions with probability confidence scores on unseen custom emails and extracted the top 15 most indicative spam keywords.


## Key Results
- **Test Accuracy:** `1.00` (Multinomial Naive Bayes & Logistic Regression)
- **Top Spam Keywords:** `contact`, `directly`, `website`, `click`, `limited`, `visit`, `verify`, `exclusive`, `account`, `selected`, `promotion`


## How to Run
1. Clone this repository or download `email_spam_classification.ipynb` along with `spam_dataset.csv`.
2. Install required dependencies:
   ```bash
   pip install pandas numpy matplotlib scikit-learn
   ```
3. Open the notebook in Jupyter Notebook or Google Colab and run all cells from top to bottom.