"""
sentiment_analysis.py

Usage:
    - Prepare a CSV file with at least two columns: text (reviews) and label (binary sentiment).
      Example header: review,label
      label values: 1 (positive) and 0 (negative) or "positive"/"negative".
    - Run: python sentiment_analysis.py --data_path path/to/reviews.csv
    - Options available via CLI. Defaults assume 'review' and 'label' columns.

What it does (step-by-step):
    1. Loads dataset (CSV).
    2. Basic cleaning and preprocessing (lowercase, remove punctuation, optional lemmatization).
    3. Tokenize and remove stopwords.
    4. Vectorize using TF-IDF and CountVectorizer.
    5. Train Logistic Regression (TF-IDF) and Multinomial Naive Bayes (CountVectorizer).
    6. Evaluate models and print classification reports and accuracy.
    7. Plot most frequent positive and negative words.
    8. Saves trained models and vectorizers to disk (joblib).

Dependencies:
    pandas, numpy, scikit-learn, matplotlib, nltk, joblib, tqdm, spacy (optional)
"""

import argparse
import os
import re
import string
from collections import Counter, defaultdict

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from tqdm import tqdm

# NLP tools
import nltk

# Ensure required NLTK resources exist
nltk_resources = ["punkt", "stopwords", "wordnet", "omw-1.4"]
for res in nltk_resources:
    try:
        nltk.data.find(res)
    except Exception:
        nltk.download(res, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


USE_SPACY = False
try:
    import spacy

    try:
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        USE_SPACY = True
    except Exception:
        # attempt to download model if not present - may fail without internet; ignore if fails.
        try:
            from spacy.cli import download as spacy_download

            spacy_download("en_core_web_sm")
            nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
            USE_SPACY = True
        except Exception:
            USE_SPACY = False
except Exception:
    USE_SPACY = False


STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """
    Basic cleaning: lowercase, remove HTML tags, remove URLs, remove non-alpha (keep spaces),
    strip extra spaces.
    """
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)  # remove HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # remove URLs
    text = re.sub(r"[^a-z\s']", " ", text)  # keep letters and spaces and apostrophes
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_and_normalize(text: str, do_lemmatize=True, remove_stopwords=True) -> list:

    text = clean_text(text)
    tokens = nltk.word_tokenize(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    if do_lemmatize:
        if USE_SPACY:
            # spaCy pipeline on small text: faster for batches but acceptable here.
            doc = nlp(" ".join(tokens))
            tokens = [tok.lemma_ for tok in doc if tok.lemma_ != ""]
        else:
            tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return tokens


def preprocess_series(series: pd.Series, do_lemmatize=True, remove_stopwords=True) -> pd.Series:

    outputs = []
    for text in tqdm(series.astype(str), desc="Preprocessing"):
        tokens = tokenize_and_normalize(text, do_lemmatize=do_lemmatize, remove_stopwords=remove_stopwords)
        outputs.append(" ".join(tokens))
    return pd.Series(outputs, index=series.index)


# -------------------------
def top_n_words_by_label(df: pd.DataFrame, text_col: str, label_col: str, n=25):

    pos_texts = df[df[label_col] == 1][text_col].astype(str)
    neg_texts = df[df[label_col] == 0][text_col].astype(str)

    pos_counter = Counter()
    neg_counter = Counter()

    for txt in pos_texts:
        tokens = tokenize_and_normalize(txt)
        pos_counter.update(tokens)

    for txt in neg_texts:
        tokens = tokenize_and_normalize(txt)
        neg_counter.update(tokens)

    return pos_counter.most_common(n), neg_counter.most_common(n)


def plot_top_words(pos_common, neg_common, save_path=None):

    # Prepare data
    pos_words, pos_counts = zip(*pos_common) if pos_common else ([], [])
    neg_words, neg_counts = zip(*neg_common) if neg_common else ([], [])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].barh(pos_words[::-1], pos_counts[::-1])
    axes[0].set_title("Top Positive Words")
    axes[0].set_xlabel("Frequency")
    axes[1].barh(neg_words[::-1], neg_counts[::-1])
    axes[1].set_title("Top Negative Words")
    axes[1].set_xlabel("Frequency")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


# -------------------------
def evaluate_model(model, X_test, y_test, model_name="Model"):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, digits=4)
    cm = confusion_matrix(y_test, preds)
    print(f"=== {model_name} ===")
    print(f"Accuracy: {acc:.4f}")
    print("Classification report:")
    print(report)
    print("Confusion matrix:")
    print(cm)
    return {"accuracy": acc, "report": report, "confusion_matrix": cm}


def train_and_compare(X_train_tfidf, X_test_tfidf, X_train_count, X_test_count, y_train, y_test, out_dir):
    results = {}

    # Logistic Regression on TF-IDF
    lr = LogisticRegression(max_iter=1000)
    print("Training Logistic Regression (TF-IDF)...")
    lr.fit(X_train_tfidf, y_train)
    results['logistic_tfidf'] = evaluate_model(lr, X_test_tfidf, y_test, "Logistic Regression (TF-IDF)")
    joblib.dump(lr, os.path.join(out_dir, "logistic_tfidf.joblib"))

    # Multinomial Naive Bayes on CountVectorizer
    nb = MultinomialNB()
    print("Training Multinomial Naive Bayes (CountVectorizer)...")
    nb.fit(X_train_count, y_train)
    results['nb_count'] = evaluate_model(nb, X_test_count, y_test, "MultinomialNB (CountVectorizer)")
    joblib.dump(nb, os.path.join(out_dir, "nb_count.joblib"))

    return results


# -------------------------
def normalize_labels(series):

    def to_binary(x):
        if pd.isna(x):
            return 0
        if isinstance(x, (int, float, np.integer, np.floating)):
            return int(x) if x in (0, 1) else int(x > 0.5)
        s = str(x).strip().lower()
        if s in {"1", "true", "t", "positive", "pos", "p", "yes", "y"}:
            return 1
        if s in {"0", "false", "f", "negative", "neg", "n", "no"}:
            return 0
        # fallback: treat anything not clearly negative as positive
        return 1

    return series.apply(to_binary)



# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Sentiment analysis pipeline script.")
    parser.add_argument("--data_path", type=str, required=True, help="Path to CSV dataset.")
    parser.add_argument("--text_col", type=str, default="review", help="Name of the review/text column.")
    parser.add_argument("--label_col", type=str, default="label", help="Name of the label column.")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test set fraction.")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed.")
    parser.add_argument("--out_dir", type=str, default="models_output", help="Directory to save models/plots.")
    parser.add_argument("--no_lemmatize", action="store_true", help="Disable lemmatization.")
    parser.add_argument("--no_stopwords", action="store_true", help="Do not remove stopwords.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading dataset:", args.data_path)
    df = pd.read_csv(args.data_path)

    if args.text_col not in df.columns or args.label_col not in df.columns:
        raise KeyError(f"Dataset must contain columns '{args.text_col}' and '{args.label_col}'. Found: {df.columns.tolist()}")

    # Normalize labels to 0/1
    df[args.label_col] = normalize_labels(df[args.label_col])

    # Simple class balance info
    class_counts = df[args.label_col].value_counts().to_dict()
    print("Class distribution (label:count):", class_counts)

    # Preprocess text column into cleaned token strings
    processed_col_name = f"{args.text_col}_processed"
    df[processed_col_name] = preprocess_series(df[args.text_col], do_lemmatize=not args.no_lemmatize, remove_stopwords=not args.no_stopwords)

    # Train-test split
    X = df[processed_col_name]
    y = df[args.label_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=args.random_state, stratify=y)

    # Vectorization
    print("Vectorizing with TF-IDF and CountVectorizer...")
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    count = CountVectorizer(max_features=20000, ngram_range=(1, 2))

    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    X_train_count = count.fit_transform(X_train)
    X_test_count = count.transform(X_test)

    # Save vectorizers
    joblib.dump(tfidf, os.path.join(args.out_dir, "tfidf_vectorizer.joblib"))
    joblib.dump(count, os.path.join(args.out_dir, "count_vectorizer.joblib"))

    # Train models and compare
    results = train_and_compare(X_train_tfidf, X_test_tfidf, X_train_count, X_test_count, y_train, y_test, args.out_dir)

    # Frequent words by label (on entire dataset raw text)
    print("Computing top words for positive and negative classes (for visualization)...")
    pos_common, neg_common = top_n_words_by_label(df, args.text_col, args.label_col, n=25)
    plot_path = os.path.join(args.out_dir, "top_words.png")
    plot_top_words(pos_common, neg_common, save_path=plot_path)
    print(f"Saved top words plot to {plot_path}")

    # Save evaluation summary
    summary_path = os.path.join(args.out_dir, "evaluation_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Model evaluation summary\n\n")
        for name, res in results.items():
            f.write(f"== {name} ==\n")
            f.write(f"Accuracy: {res['accuracy']:.4f}\n\n")
            f.write(res['report'])
            f.write("\n\nConfusion matrix:\n")
            f.write(np.array2string(res['confusion_matrix']))
            f.write("\n\n")
    print(f"Saved evaluation summary to {summary_path}")

    print("All done. Models and artifacts are in:", args.out_dir)


if __name__ == "__main__":
    main()
