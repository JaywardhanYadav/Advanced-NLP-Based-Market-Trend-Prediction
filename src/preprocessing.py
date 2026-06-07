import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import pandas as pd

# Download required NLTK data safely
def download_nltk_data():
    resources = ['punkt', 'stopwords', 'wordnet', 'omw-1.4']
    for resource in resources:
        try:
            nltk.data.find(f'tokenizers/{resource}')
        except LookupError:
            try:
                nltk.data.find(f'corpora/{resource}')
            except LookupError:
                nltk.download(resource, quiet=True)

download_nltk_data()

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    """
    Cleans the input text by removing URLs, special characters, and converting to lowercase.
    """
    if not isinstance(text, str):
        return ""
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    # Remove special characters and numbers (optional, but requested "symbols")
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Convert to lowercase
    text = text.lower()
    return text

def preprocess_text(text):
    """
    Applies full preprocessing pipeline: cleaning, tokenization, stopword removal, lemmatization.
    """
    # 1. Clean
    text = clean_text(text)
    
    # 2. Tokenize
    tokens = word_tokenize(text)
    
    # 3. Stopword removal & 4. Lemmatization
    processed_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    
    # Rejoin tokens
    return ' '.join(processed_tokens)

def preprocess_dataframe(df, text_column='Text'):
    """
    Applies preprocessing to a specific column in a dataframe and returns the series.
    """
    return df[text_column].apply(preprocess_text)

if __name__ == "__main__":
    # Test with a sample to show before/after
    sample_text = "BREAKING: TSLA stock surges 5% today! Analysts predict $1000 price target. Check it out: https://example.com #Tesla"
    print("--- Preprocessing Example ---")
    print(f"Original: {sample_text}")
    print(f"Cleaned : {clean_text(sample_text)}")
    print(f"Fully PP: {preprocess_text(sample_text)}")
