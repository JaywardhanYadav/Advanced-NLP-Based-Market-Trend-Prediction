# Advanced Sentiment-Based Market Trend Prediction using Fine-Tuned BERT with Explainable AI

This project builds an end-to-end pipeline to predict stock market trends using financial text data and stock prices. 

## Features
- **Synthetic Data Generation**: Creates 3000+ rows of synthetic financial tweets/news and correlated stock prices.
- **Data Preprocessing**: Uses NLTK for tokenization, stopword removal, and lemmatization.
- **BERT Fine-Tuning**: Fine-tunes `bert-base-uncased` via HuggingFace Transformers to classify sentiment (Positive, Negative, Neutral).
- **Trend Prediction**: Uses Random Forest to predict stock trajectory based on computed sentiment scores.
- **Explainable AI**: Features LIME for local text sentiment explanations and SHAP for global feature importance in predictions.

## Project Structure
- `data/`: Datasets.
- `notebooks/`: Jupyter Notebooks (if applicable).
- `outputs/`: Saved models, charts, and metrics.
- `src/`: Python source code modules.
- `main.py`: Main orchestration script.

## How to Run

1. **Install Requirements**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Execute Pipeline**:
   ```bash
   python main.py
   ```
   This will generate the data, train the BERT model, predict stock movements using a machine learning classifier, and output graphs in the `outputs/` folder.



uvicorn server:app --host 127.0.0.1 --port 8000