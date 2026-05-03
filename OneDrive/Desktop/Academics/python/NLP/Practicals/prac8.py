import pandas as pd
import kagglehub
import os
import re
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("Downloading dataset via kagglehub...")
dataset_folder = kagglehub.dataset_download("lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")
csv_path = os.path.join(dataset_folder, "IMDB Dataset.csv")

print(f"Loading data from: {csv_path}")
df = pd.read_csv(csv_path)

df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})

print("Cleaning text data")

def clean_text(text):
    text = re.sub(r'<.*?>', ' ', text) #Removing HTML tags 
    text = re.sub(r'[^a-zA-Z]', ' ', text)  #Removing non-alphabetical chars
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip() #removing extra whitespaces
    return text

df['cleaned_review'] = df['review'].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_review'], 
    df['sentiment'], 
    test_size=0.2, 
    random_state=42
)

print("Converting text to TF-IDF features")
vectorizer = TfidfVectorizer(max_features=10000, stop_words='english')

# Fit the vectorizer on the training data and transform it
X_train_tfidf = vectorizer.fit_transform(X_train)
#ONLY transform the test data
X_test_tfidf = vectorizer.transform(X_test)


model = LogisticRegression(max_iter=500)
model.fit(X_train_tfidf, y_train)

predictions = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, predictions)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%\n")

print("Classification Report:")
print(classification_report(y_test, predictions, target_names=['Negative', 'Positive']))