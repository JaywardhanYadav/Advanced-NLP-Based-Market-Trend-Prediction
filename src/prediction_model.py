import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import os

def prepare_data(sentiment_csv='data/sentiment_data.csv', market_csv='data/market_data.csv'):
    sense_df = pd.read_csv(sentiment_csv)
    market_df = pd.read_csv(market_csv)
    
    # Convert Sentiment to Score
    def get_score(s):
        if s == 'Positive': return 1
        elif s == 'Negative': return -1
        return 0
    
    sense_df['Score'] = sense_df['Sentiment'].apply(get_score)
    sense_df['Date'] = pd.to_datetime(sense_df['Timestamp']).dt.date
    
    # Aggregate daily sentiment per stock
    daily_sense = sense_df.groupby(['Date', 'Stock'])['Score'].mean().reset_index()
    daily_sense['Date'] = pd.to_datetime(daily_sense['Date'])
    
    # Merge with Market Data
    market_df['Date'] = pd.to_datetime(market_df['Date'])
    merged_df = pd.merge(market_df, daily_sense, on=['Date', 'Stock'], how='left')
    merged_df['Score'] = merged_df['Score'].fillna(0) # Neutral if no news
    
    # Create Features
    merged_df = merged_df.sort_values(by=['Stock', 'Date']).reset_index(drop=True)
    
    features = []
    
    for stock in merged_df['Stock'].unique():
        stock_df = merged_df[merged_df['Stock'] == stock].copy()
        
        stock_df['Prev_Close'] = stock_df['Close'].shift(1)
        stock_df['Return_1d'] = (stock_df['Close'] - stock_df['Prev_Close']) / stock_df['Prev_Close']
        stock_df['MA_3d'] = stock_df['Close'].rolling(window=3).mean()
        stock_df['Return_3d'] = (stock_df['Close'] - stock_df['MA_3d'].shift(1)) / stock_df['MA_3d'].shift(1)
        
        # Predict Next Day Movement: 1 (Up), 0 (Down)
        stock_df['Next_Close'] = stock_df['Close'].shift(-1)
        stock_df['Target_Up'] = (stock_df['Next_Close'] > stock_df['Close']).astype(int)
        
        features.append(stock_df)
        
    final_df = pd.concat(features).dropna()
    return final_df

def train_prediction_model(df, output_dir='outputs/models'):
    X = df[['Score', 'Return_1d', 'Return_3d']]
    y = df['Target_Up']
    
    # Chronological split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
    
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf_model.fit(X_train, y_train)
    
    y_pred = rf_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n--- Stock Prediction Model Results ---")
    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix:\n", cm)
    
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(rf_model, f'{output_dir}/rf_model.pkl')
    
    X_test_df = X_test.copy()
    X_test_df['Target_Up'] = y_test
    X_test_df['Predicted'] = y_pred
    X_test_df.to_csv(f'{output_dir}/test_predictions.csv', index=False)
    
    return rf_model, X_test, y_test, cm, df

if __name__ == "__main__":
    df = prepare_data()
    train_prediction_model(df)
