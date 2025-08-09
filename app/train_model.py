# train_model.py
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
import joblib
import os

def train_and_save_model():
    # Load CSV
    df = pd.read_csv('data/sentiment.csv')

    # Keep only required columns & rename
    df = df[['Sentiment', 'Comment']].dropna()
    df.columns = ['label', 'text']  # label = target, text = feature

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        df[['text']],  # keep as DataFrame
        df['label'],
        test_size=0.2,
        random_state=42
    )

    # CatBoost model
    model = CatBoostClassifier(
        iterations=300,
        learning_rate=0.1,
        depth=6,
        loss_function='MultiClass',
        text_features=['text'],
        verbose=100
    )

    # Train
    model.fit(X_train, y_train)

    # Save
    os.makedirs('model', exist_ok=True)
    joblib.dump(model, 'model/sentiment_model.pkl')
    print("✅ CatBoost model trained and saved to 'model/sentiment_model.pkl'")

if __name__ == '__main__':
    train_and_save_model()



