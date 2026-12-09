
import streamlit as st
import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.title("IMDB Sentiment Analysis")

# Load Dataset
df = pd.read_csv("IMDB Dataset.csv")

# Use only 10,000 reviews for faster execution
df = df.sample(10000, random_state=42)

# Clean Text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

df['review'] = df['review'].apply(clean_text)

# Input and Output
X = df['review']
y = df['sentiment']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert Text into Numbers
cv = CountVectorizer(max_features=3000, stop_words='english')
X_train = cv.fit_transform(X_train)
X_test = cv.transform(X_test)

# Train Model
model = LogisticRegression(max_iter=100)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.write("Accuracy:", round(accuracy * 100, 2), "%")

# User Input
review = st.text_area("Enter Movie Review")

if st.button("Predict"):
    if review.strip():
        review = clean_text(review)
        review = cv.transform([review])
        result = model.predict(review)[0]

        st.success("Sentiment: " + result)
    else:
        st.warning("Enter a review first!")
