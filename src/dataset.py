import numpy as np
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def process_data(file_path="SMSSpamCollection"):
    df = pd.read_csv(file_path, sep="\t", header=None)
    df.columns = ["label", "text"]

    y_list = [1 if val == "spam" else 0 for val in df["label"]]
    y = np.array(y_list)

    X_list = [clean_text(msg) for msg in df["text"]]
    X = np.array(X_list)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    max_features = 8000
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features)

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    return X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer
