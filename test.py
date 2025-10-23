# test.py
import pickle
import re
import html
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources once
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Load pre-trained objects
with open('best_sentiment_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

with open('label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

# Preprocessing setup
stop_words = set(stopwords.words('english')) - {"not", "no", "never"}
lemmatizer = WordNetLemmatizer()

def preprocess_input(text):
    """Clean and preprocess text."""
    text = BeautifulSoup(text, "html.parser").get_text()
    text = html.unescape(text)
    text = re.sub(r'[^a-zA-Z\s]', '', text).lower().strip()
    text = " ".join([
        lemmatizer.lemmatize(word, pos='v')
        for word in text.split() if word not in stop_words
    ])
    return text

def predict_sentiment(user_review):
    """Predict sentiment for a given review."""
    cleaned = preprocess_input(user_review)
    vectorized = vectorizer.transform([cleaned])
    pred = model.predict(vectorized)[0]
    decoded = le.inverse_transform([pred])[0]
    return decoded

# Optional: Run standalone for quick testing
if __name__ == '__main__':
    user_review = input("Enter a movie review: ")
    print("Predicted Sentiment:", predict_sentiment(user_review))
