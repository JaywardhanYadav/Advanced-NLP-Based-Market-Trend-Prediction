import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import pandas as pd
from tqdm import tqdm
from src.preprocessing import clean_text
import warnings
warnings.filterwarnings('ignore')

class FinancialSentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        
        # Map labels to integers
        self.label_map = {'Negative': 0, 'Neutral': 1, 'Positive': 2}

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.label_map[self.labels[item]]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'text': text,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def train_bert_model(data_path='data/sentiment_data.csv', output_dir='outputs/bert_model', epochs=3, batch_size=16):
    print("Loading predictive data...")
    df = pd.read_csv(data_path)
    
    if torch.cuda.is_available():
        pass
    else:
        print(" -> CPU detected, subsampling to 100 records for fast demonstration...")
        df = df.sample(100, random_state=42)
        
    # Preprocess the text minimally before passing to BERT
    df['CleanText'] = df['Text'].apply(clean_text)

    # Train / Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        df['CleanText'].values, 
        df['Sentiment'].values, 
        test_size=0.2, 
        random_state=42
    )

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    train_dataset = FinancialSentimentDataset(X_train, y_train, tokenizer)
    test_dataset = FinancialSentimentDataset(X_test, y_test, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=3)
    model = model.to(device)

    optimizer = AdamW(model.parameters(), lr=2e-5)

    print(f"Starting training loop...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        loop = tqdm(train_loader, leave=True)
        for batch in loop:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()

            loss.backward()
            optimizer.step()

            loop.set_description(f'Epoch {epoch+1}/{epochs}')
            loop.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

    # Validation
    model.eval()
    predictions = []
    real_labels = []
    
    print("Evaluating model...")
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask)
            _, preds = torch.max(outputs.logits, dim=1)

            predictions.extend(preds.cpu().tolist())
            real_labels.extend(labels.cpu().tolist())

    acc = accuracy_score(real_labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(real_labels, predictions, average='macro')

    print("\n--- BERT Fine-Tuning Results ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    # Save model
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

def predict_sentiment(text, model_path='outputs/bert_model'):
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    encoding = tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        max_length=128,
        return_token_type_ids=False,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt',
    )
    
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        _, preds = torch.max(outputs.logits, dim=1)

    label_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
    return label_map[preds.item()]

if __name__ == "__main__":
    train_bert_model(epochs=3)
