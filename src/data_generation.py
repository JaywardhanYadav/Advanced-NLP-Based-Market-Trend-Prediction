import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

def generate_financial_text(sentiment, stock):
    # Expanded templates to ensure diverse texts
    positive_texts = [
        f"{stock} just reported record earnings this quarter! Incredible growth.",
        f"Analysts upgrade {stock} to strong buy following the new product launch.",
        f"Bullish momentum for {stock} continues as investors pour in.",
        f"Great news for {stock} today, expecting a solid uptrend.",
        f"{stock} expands its market share significantly.",
        f"I am buying more {stock} stock, it looks very promising.",
        f"The recent acquisition by {stock} is a brilliant strategic move.",
        f"Strong dividends announced by {stock}, shareholders are happy.",
        f"{stock} shatters expectations, stock price surges in pre-market.",
        f"Positive regulatory updates for {stock} drive optimism.",
        f"Record-breaking quarter for {stock}! Outstanding performance.",
        f"Huge institutional buying seen in {stock} today.",
        f"{stock} announces a massive share buyback program.",
        f"Upward revision of guidance for {stock} sets up a rally.",
        f"Profit margins for {stock} have improved dramatically."
    ]
    negative_texts = [
        f"{stock} faces a massive lawsuit, stock plummets.",
        f"Disappointing earnings report from {stock}, revenue misses expectations.",
        f"Analysts downgrade {stock} due to poor guidance.",
        f"Bearish sentiment surrounds {stock} amidst economic downturn.",
        f"Massive sell-off for {stock} as CEO resigns unexpectedly.",
        f"Supply chain issues continue to plague {stock}'s production.",
        f"{stock} is losing market share to its main competitors.",
        f"Regulatory crackdown hits {stock} hard today.",
        f"Quarterly losses for {stock} widen, investors panic.",
        f"I'm shorting {stock}, the fundamentals look terrible.",
        f"{stock} fails to meet projected targets for the year.",
        f"Major insider selling reported for {stock}, bad sign.",
        f"{stock} issues a profit warning ahead of earnings call.",
        f"Layoffs announced at {stock} following rapid cost increases.",
        f"A cyberattack breaches {stock}'s databases, shares tumble."
    ]
    neutral_texts = [
        f"{stock} is trading sideways amid market uncertainty.",
        f"No major news for {stock} today, volume remains low.",
        f"{stock} reports earnings in line with estimates.",
        f"Analysts maintain a hold rating on {stock}.",
        f"Market conditions remain stable for {stock}.",
        f"Just holding my {stock} shares for now.",
        f"{stock} announces regular management reshuffle.",
        f"Volatility is low for {stock} this week.",
        f"Mixed signals for {stock}, waiting for a clear trend.",
        f"{stock} continues its normal operations without disruption.",
        f"{stock} sets a date for its next annual general meeting.",
        f"A quiet day in the markets for {stock}.",
        f"Trading volume for {stock} is exactly at the 30-day average.",
        f"No significant developments for {stock} pending regulatory review.",
        f"{stock} stock price remains unchanged at the close."
    ]
    
    if sentiment == 'Positive':
        return random.choice(positive_texts)
    elif sentiment == 'Negative':
        return random.choice(negative_texts)
    else:
        return random.choice(neutral_texts)

def generate_synthetic_data(num_rows=3500):
    stocks = ['AAPL', 'TSLA', 'RELIANCE', 'TCS']
    sentiments = ['Positive', 'Negative', 'Neutral']
    
    start_date = datetime(2023, 1, 1)
    
    data = []
    
    # Generate rows distributed across approx 1 year window
    for _ in range(num_rows):
        stock = random.choice(stocks)
        sentiment = random.choices(sentiments, weights=[0.4, 0.4, 0.2])[0]
        text = generate_financial_text(sentiment, stock)
        
        days_offset = random.randint(0, 365)
        hours_offset = random.randint(0, 23)
        minutes_offset = random.randint(0, 59)
        timestamp = start_date + timedelta(days=days_offset, hours=hours_offset, minutes=minutes_offset)
        
        data.append({
            'Timestamp': timestamp,
            'Stock': stock,
            'Text': text,
            'Sentiment': sentiment
        })
        
    df = pd.DataFrame(data)
    df = df.sort_values('Timestamp').reset_index(drop=True)
    return df

def generate_stock_data(sentiment_df):
    stocks = sentiment_df['Stock'].unique()
    market_data = []
    
    for stock in stocks:
        stock_df = sentiment_df[sentiment_df['Stock'] == stock].copy()
        stock_df['Date'] = stock_df['Timestamp'].dt.date
        
        def get_score(s):
            if s == 'Positive': return 1
            if s == 'Negative': return -1
            return 0
            
        stock_df['Score'] = stock_df['Sentiment'].apply(get_score)
        daily_sentiment = stock_df.groupby('Date')['Score'].mean().reset_index()
        
        # Determine continuous date range
        min_date = daily_sentiment['Date'].min()
        max_date = daily_sentiment['Date'].max()
        all_dates = [min_date + timedelta(days=x) for x in range((max_date - min_date).days + 1)]
        
        daily_sentiment = daily_sentiment.set_index('Date').reindex(all_dates).fillna(0).reset_index()
        daily_sentiment.columns = ['Date', 'Score']
        
        current_price = random.uniform(50, 300)
        
        for index, row in daily_sentiment.iterrows():
            date = row['Date']
            sent_score = row['Score']

            volatility = random.uniform(0.5, 3.0)
            # Add general drift + sentiment correlation
            change = (sent_score * random.uniform(1.0, 3.0)) + random.uniform(-1.5, 1.5)
            
            open_price = current_price
            close_price = current_price + change
            
            high_price = max(open_price, close_price) + random.uniform(0, volatility)
            low_price = min(open_price, close_price) - random.uniform(0, volatility)
            
            market_data.append({
                'Date': pd.to_datetime(date),
                'Stock': stock,
                'Open': round(open_price, 2),
                'High': round(high_price, 2),
                'Low': round(low_price, 2),
                'Close': round(close_price, 2)
            })
            
            # Avoid negative prices
            current_price = max(close_price, 5.0)
            
    market_df = pd.DataFrame(market_data)
    return market_df

if __name__ == "__main__":
    os.makedirs('data', exist_ok=True)
    
    print("Generating synthetic sentiment text data...")
    sentiment_df = generate_synthetic_data(3500)
    sentiment_path = 'data/sentiment_data.csv'
    sentiment_df.to_csv(sentiment_path, index=False)
    print(f"Saved {len(sentiment_df)} rows to {sentiment_path}")
    
    print("Generating synthetic market data based on sentiment...")
    market_df = generate_stock_data(sentiment_df)
    market_path = 'data/market_data.csv'
    market_df.to_csv(market_path, index=False)
    print(f"Saved {len(market_df)} rows to {market_path}")
