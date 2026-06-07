import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import lime
import lime.lime_tabular
import joblib
import os

def plot_sentiment_vs_price(df, stock='AAPL', output_dir='outputs/plots'):
    os.makedirs(output_dir, exist_ok=True)
    stock_df = df[df['Stock'] == stock].copy()
    
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    color = 'tab:blue'
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Close Price', color=color)
    ax1.plot(stock_df['Date'], stock_df['Close'], color=color, label='Price')
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()  
    color = 'tab:orange'
    ax2.set_ylabel('Sentiment Score', color=color)  
    ax2.plot(stock_df['Date'], stock_df['Score'].rolling(10).mean(), color=color, linestyle='--', label='10-Day Avg Sentiment')
    ax2.tick_params(axis='y', labelcolor=color)
    
    fig.tight_layout()
    plt.title(f'{stock}: Price Trend vs Sentiment Score')
    plt.savefig(f'{output_dir}/sentiment_vs_price_{stock}.png')
    plt.close()
    
def plot_confusion_matrix(cm, output_dir='outputs/plots'):
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Prediction Confusion Matrix')
    plt.savefig(f'{output_dir}/confusion_matrix.png')
    plt.close()

def generate_shap_explainer(model, X_test, output_dir='outputs/plots'):
    os.makedirs(output_dir, exist_ok=True)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    plt.figure(figsize=(8, 6))
    # For binary classification logic, shap_values might be a list. We take class 1 (Up).
    if isinstance(shap_values, list):
        shap.summary_plot(shap_values[1], X_test, show=False)
    else:
        shap.summary_plot(shap_values, X_test, show=False)
    plt.title("SHAP Feature Importance (Global Explanation)")
    plt.tight_layout()
    plt.savefig(f'{output_dir}/shap_feature_importance.png')
    plt.close()

def generate_lime_explainer(model, X_train, X_test, instance_idx=0, output_dir='outputs/plots'):
    os.makedirs(output_dir, exist_ok=True)
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=X_train.columns,
        class_names=['Down', 'Up'],
        mode='classification'
    )
    
    instance = X_test.iloc[instance_idx]
    exp = explainer.explain_instance(
        data_row=instance.values, 
        predict_fn=model.predict_proba
    )
    
    fig = exp.as_pyplot_figure()
    plt.title(f"LIME Local Explanation (Instance {instance_idx})")
    plt.tight_layout()
    plt.savefig(f'{output_dir}/lime_local_explanation.png')
    plt.close()

if __name__ == "__main__":
    from src.prediction_model import prepare_data, train_prediction_model
    
    print("Preparing data and training model for explainability...")
    df = prepare_data()
    X = df[['Score', 'Return_1d', 'Return_3d']]
    
    # Re-run train logic just to get splits for explainability test
    model, _, _, cm, _ = train_prediction_model(df)
    
    # We load saved test data
    test_df = pd.read_csv('outputs/models/test_predictions.csv')
    X_test = test_df[['Score', 'Return_1d', 'Return_3d']]
    
    plot_sentiment_vs_price(df, 'AAPL')
    plot_confusion_matrix(cm)
    
    print("Generating SHAP explanations...")
    generate_shap_explainer(model, X_test)
    
    print("Generating LIME explanations...")
    generate_lime_explainer(model, X, X_test, instance_idx=5)
    
    print("All explainability artifacts generated in outputs/plots.")
