# predict.py
from .model import model

def analyze_comments(comments):
    import pandas as pd

    # Create DataFrame
    X = pd.DataFrame({'text': comments})

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    label_map = {
        0: "Negative",
        1: "Neutral",
        2: "Positive"
    }

    results = []
    for comment, label, prob in zip(comments, predictions, probabilities):
        sentiment = label_map.get(int(label), "Unknown")
        rating = round(max(prob) * 10, 2)
        results.append({
            "comment": comment,
            "sentiment": sentiment,
            "rating": rating
        })
    return results



