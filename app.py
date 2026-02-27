import streamlit as st
import pandas as pd
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

df = pd.read_csv("mental_health_dataset.csv")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words and w not in string.punctuation]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)

df['clean_text'] = df['text'].apply(preprocess)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_text'])

model = LogisticRegression()
model.fit(X, df['label'])

st.title("Mental Health Sentiment Detection")

user_input = st.text_area("Enter your text")

if st.button("Predict"):
    clean_input = preprocess(user_input)
    vector = vectorizer.transform([clean_input])
    prediction = model.predict(vector)
    st.success(f"Prediction: {prediction[0]}")