import os
from src.data_generation import generate_synthetic_data, generate_stock_data
from src.bert_model import train_bert_model
from src.prediction_model import prepare_data, train_prediction_model
from src.explainability import plot_sentiment_vs_price, plot_confusion_matrix, generate_shap_explainer, generate_lime_explainer
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=" * 60)
    print(" ADVANCED SENTIMENT-BASED MARKET TREND PREDICTION ")
    print("=" * 60)
    
    os.makedirs('data', exist_ok=True)
    os.makedirs('outputs/plots', exist_ok=True)
    os.makedirs('outputs/models', exist_ok=True)
    os.makedirs('outputs/bert_model', exist_ok=True)
    
    # 1. Generate Data
    print("\n[1/5] GENERATING SYNTHETIC DATA")
    if not os.path.exists('data/sentiment_data.csv') or not os.path.exists('data/market_data.csv'):
        print(" -> Generating new synthetic data...")
        sentiment_df = generate_synthetic_data(3500)
        sentiment_path = 'data/sentiment_data.csv'
        sentiment_df.to_csv(sentiment_path, index=False)
        print(f" -> Saved {len(sentiment_df)} text records to {sentiment_path}.")
        
        market_df = generate_stock_data(sentiment_df)
        market_path = 'data/market_data.csv'
        market_df.to_csv(market_path, index=False)
        print(f" -> Saved {len(market_df)} market records to {market_path}.")
    else:
        print(" -> Data already exists. Skipping generation.")
    
    # 2. Fine-tune BERT
    print("\n[2/5] FINE-TUNING BERT MODEL")
    if not os.path.exists('outputs/bert_model/config.json'):
        print(" -> Initiating BERT fine-tuning (this may take a while depending on GPU/CPU)...")
        # Run 2 epochs for demonstration
        train_bert_model('data/sentiment_data.csv', 'outputs/bert_model', epochs=2, batch_size=16)
    else:
        print(" -> BERT model already fine-tuned. Skipping.")
        
    # 3. Prepare Features
    print("\n[3/5] PREPARING FEATURES FOR FORECASTING")
    merged_df = prepare_data('data/sentiment_data.csv', 'data/market_data.csv')
    print(f" -> Feature dataframe shape after merging sentiment and stock data: {merged_df.shape}")
    
    # 4. Train Stock Prediction Model
    print("\n[4/5] TRAINING RANDOM FOREST CLASSIFIER")
    model, X_test, y_test, cm, full_df = train_prediction_model(merged_df, 'outputs/models')
    print(" -> Saved prediction model.")
    
    # 5. Explainability & Visualizations
    print("\n[5/5] GENERATING EXPLAINABLE AI ARTIFACTS")
    
    plot_sentiment_vs_price(full_df, 'AAPL', 'outputs/plots')
    print(" -> Saved Sentiment vs Price Chart (AAPL) to outputs/plots/sentiment_vs_price_AAPL.png")
    
    plot_confusion_matrix(cm, 'outputs/plots')
    print(" -> Saved Confusion Matrix to outputs/plots/confusion_matrix.png")
    
    print(" -> Computing SHAP values...")
    generate_shap_explainer(model, X_test, 'outputs/plots')
    print(" -> Saved SHAP feature importance to outputs/plots/shap_feature_importance.png")
    
    print(" -> Computing LIME explanation...")
    # Derive X_train easily
    split_idx = int(len(merged_df) * 0.8)
    X = merged_df[['Score', 'Return_1d', 'Return_3d']]
    X_train = X.iloc[:split_idx]
    
    generate_lime_explainer(model, X_train, X_test, instance_idx=0, output_dir='outputs/plots')
    print(" -> Saved LIME local explanation to outputs/plots/lime_local_explanation.png")

    print("\n" + "=" * 60)
    print(" PIPELINE EXECUTION COMPLETE ")
    print(" Check the 'outputs' folder for models and visual artifacts.")
    print("=" * 60)

if __name__ == "__main__":
    main()
