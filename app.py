import streamlit as st
import torch
import joblib
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from transformers import BertTokenizer, BertForSequenceClassification
import shap
from lime.lime_text import LimeTextExplainer
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Market Sentiment & Trend Analyzer", page_icon="📈", layout="wide")

st.title("Market Sentiment & Trend Analyzer 📈")
st.markdown("""
This application predicts stock market trends using a combination of **Fine-Tuned BERT** for financial sentiment analysis 
and a **Random Forest Classification** model for forecasting. It features built-in **Explainable AI (SHAP & LIME)** to 
provide transparent insights into exactly why specific predictions are made.
""")
st.markdown("---")

# Load models
@st.cache_resource(show_spinner="Loading NLP & Prediction Models...")
def load_models():
    bert_path = 'outputs/bert_model'
    rf_path = 'outputs/models/rf_model.pkl'
    
    # Load BERT
    if os.path.exists(bert_path):
        tokenizer = BertTokenizer.from_pretrained(bert_path)
        bert_model = BertForSequenceClassification.from_pretrained(bert_path)
        bert_model.eval()
    else:
        tokenizer, bert_model = None, None
        
    # Load RF
    if os.path.exists(rf_path):
        rf_model = joblib.load(rf_path)
    else:
        rf_model = None
        
    return tokenizer, bert_model, rf_model

tokenizer, bert_model, rf_model = load_models()

if tokenizer is None or bert_model is None or rf_model is None:
    st.error("🚨 Models not found! Please run `python main.py` first to execute the pipeline and generate the models.")
    st.stop()

# Load Market Data
@st.cache_data
def load_dataset():
    if os.path.exists('data/market_data.csv'):
        return pd.read_csv('data/market_data.csv')
    return None

market_df = load_dataset()

# UI Inputs
st.sidebar.header("Input Features")
selected_stock = st.sidebar.selectbox("Select Target Stock", ["AAPL", "TSLA", "RELIANCE", "TCS"])
user_text = st.sidebar.text_area("Enter Financial News / Tweet:", 
                         "Apple just reported incredible Q4 earnings, shattering all expectations! Analysts are extremely bullish on the stock.",
                         height=150)

analyze_btn = st.sidebar.button("🚀 Analyze Sentiment & Trend")

# Global Output & Explainability Sections (drawn horizontally)
plots_dir = 'outputs/plots'

if analyze_btn:
    if not user_text.strip():
        st.sidebar.warning("Please enter some text to analyze.")
    else:
        # Layout Splitting
        col1, col2 = st.columns([1, 1])
        
        # -----------------------------
        # 🔹 Sentiment Analysis (BERT)
        # -----------------------------
        with col1:
            st.subheader("1. Sentiment Analysis")
            
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            bert_model.to(device)
            
            def predict_probs(texts):
                is_single = isinstance(texts, str)
                if is_single: texts = [texts]
                
                encodings = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)
                with torch.no_grad():
                    outputs = bert_model(**encodings)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1).cpu().numpy()
                return probs
                
            probs = predict_probs(user_text)[0]
            pred_class = np.argmax(probs)
            
            label_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
            score_map = {0: -1, 1: 0, 2: 1}
            color_map = {0: 'red', 1: 'gray', 2: 'green'}
            
            sentiment_label = label_map[pred_class]
            sentiment_score = score_map[pred_class]
            
            c1, c2 = st.columns(2)
            c1.metric("Predicted Sentiment", sentiment_label)
            c2.metric("Propagated Sentiment Score", sentiment_score)
            
            st.write("**LIME Text Explanation (Local Interpretability):**")
            with st.spinner("Generating LIME Explanation..."):
                explainer = LimeTextExplainer(class_names=['Negative', 'Neutral', 'Positive'])
                exp = explainer.explain_instance(user_text, predict_probs, num_features=10, num_samples=100)
                st.components.v1.html(exp.as_html(predict_proba=False), height=250, scrolling=True)

        # -----------------------------
        # 🔹 Market Trend Prediction
        # -----------------------------
        with col2:
            st.subheader("2. Market Trend Forecasting")
            
            if market_df is not None:
                stock_data = market_df[market_df['Stock'] == selected_stock].copy()
                stock_data['Date'] = pd.to_datetime(stock_data['Date'])
                stock_data = stock_data.sort_values('Date')
                
                # Fetch recent real momentum
                latest_close = stock_data['Close'].iloc[-1]
                prev_close = stock_data['Close'].iloc[-2]
                return_1d = (latest_close - prev_close) / prev_close
                ma_3d = stock_data['Close'].iloc[-4:-1].mean()
                return_3d = (latest_close - ma_3d) / ma_3d if ma_3d != 0 else 0
            else:
                return_1d, return_3d = 0.0, 0.0
                
            features = np.array([[sentiment_score, return_1d, return_3d]])
            rf_probs = rf_model.predict_proba(features)[0]
            # Classes: 0: Down, 1: Up
            rf_pred = np.argmax(rf_probs)
            rf_conf = rf_probs[rf_pred]
            
            trend_label = "Up ⬆️" if rf_pred == 1 else "Down ⬇️"
            
            c3, c4 = st.columns(2)
            c3.metric("Predicted Next-Day Trend", trend_label)
            c4.metric("Model Confidence", f"{rf_conf*100:.2f}%")
            
            # Show historical stats
            st.write(f"**{selected_stock} Recent Metrics:**")
            st.write(f"- Latest Close Price: **${latest_close:.2f}**")
            st.write(f"- 1-Day Return: **{return_1d*100:.2f}%**")
            st.write(f"- Sentiment Input Score: **{sentiment_score}**")
            
        st.markdown("---")
        
        # -----------------------------
        # 🔹 Global Visualization
        # -----------------------------
        st.subheader("3. Pipeline Visualizations & Global Explainability")
        
        col3, col4, col5 = st.columns(3)
        
        with col3:
            st.write("**Stock Price vs Sentiment Trend**")
            trend_path = f"{plots_dir}/sentiment_vs_price_{selected_stock}.png"
            if os.path.exists(trend_path):
                st.image(trend_path, use_container_width=True)
            else:
                st.info(f"Trend chart for {selected_stock} not generated yet.")
                
        with col4:
            st.write("**Prediction Confusion Matrix**")
            cm_path = f"{plots_dir}/confusion_matrix.png"
            if os.path.exists(cm_path):
                st.image(cm_path, use_container_width=True)
                
        with col5:
            st.write("**SHAP Feature Importance (Global Model)**")
            shap_path = f"{plots_dir}/shap_feature_importance.png"
            if os.path.exists(shap_path):
                st.image(shap_path, use_container_width=True)
else:
    st.info("👈 Enter a financial tweet/news item in the sidebar, select a stock, and click **Analyze**.")

    # Show default dashboard widgets instead if not analyzing
    st.subheader("Pipeline Overview")
    
    c_a, c_b, c_c = st.columns(3)
    plots_dir = 'outputs/plots'
    if os.path.exists(f"{plots_dir}/confusion_matrix.png"):
        c_a.image(f"{plots_dir}/confusion_matrix.png", caption="RF Testing Matrix", use_container_width=True)
    if os.path.exists(f"{plots_dir}/shap_feature_importance.png"):
        c_b.image(f"{plots_dir}/shap_feature_importance.png", caption="Global Model Feature Impact", use_container_width=True)
    if os.path.exists(f"{plots_dir}/sentiment_vs_price_AAPL.png"):
        c_c.image(f"{plots_dir}/sentiment_vs_price_AAPL.png", caption="AAPL Price vs Syntax Context", use_container_width=True)
