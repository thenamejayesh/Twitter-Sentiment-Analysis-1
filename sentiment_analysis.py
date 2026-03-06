"""
🤖 Sentiment Analysis on Twitter/Social Media Data
A beginner-friendly NLP project for Data Scientist portfolio

Tech Stack: Python, HuggingFace Transformers, Pandas, Streamlit
Author: [Your Name]
"""

import pandas as pd
import numpy as np
from transformers import pipeline
from collections import Counter
import json

# ─────────────────────────────────────────────
# 1. LOAD & EXPLORE DATA
# ─────────────────────────────────────────────

def load_sample_data():
    """
    In a real project, load from Twitter API or Kaggle dataset.
    Here we simulate realistic tweets for demo purposes.
    """
    sample_tweets = [
        {"id": 1, "text": "I absolutely love this new AI assistant! It's changing my life.", "date": "2024-01-15"},
        {"id": 2, "text": "The customer service was terrible. Never buying again.", "date": "2024-01-15"},
        {"id": 3, "text": "Just watched the new movie. It was okay, nothing special.", "date": "2024-01-16"},
        {"id": 4, "text": "Excited about the new iPhone launch! Can't wait to get one.", "date": "2024-01-16"},
        {"id": 5, "text": "Traffic is awful today. Completely ruined my morning.", "date": "2024-01-17"},
        {"id": 6, "text": "The coffee at this new cafe is amazing. Highly recommend!", "date": "2024-01-17"},
        {"id": 7, "text": "Disappointed with the latest software update. It broke everything.", "date": "2024-01-18"},
        {"id": 8, "text": "Had the best workout session today! Feeling unstoppable 💪", "date": "2024-01-18"},
        {"id": 9, "text": "Not sure how I feel about this new policy. Mixed feelings.", "date": "2024-01-19"},
        {"id": 10, "text": "The AI model I built finally works! 3 weeks of debugging paid off!", "date": "2024-01-19"},
    ]
    return pd.DataFrame(sample_tweets)


# ─────────────────────────────────────────────
# 2. SENTIMENT ANALYSIS MODEL
# ─────────────────────────────────────────────

def run_sentiment_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Uses HuggingFace's pre-trained DistilBERT model fine-tuned on SST-2.
    Returns: DataFrame with sentiment labels and confidence scores.

    Key concept: We use TRANSFER LEARNING — a model trained on millions
    of texts, which we apply directly to our data. No training needed!
    """
    print("⏳ Loading pre-trained sentiment model...")
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        truncation=True,
        max_length=512
    )

    print("🔍 Analyzing sentiment for each tweet...")
    results = sentiment_pipeline(df["text"].tolist())

    df["sentiment"] = [r["label"] for r in results]
    df["confidence"] = [round(r["score"], 4) for r in results]
    df["sentiment_score"] = df.apply(
        lambda row: row["confidence"] if row["sentiment"] == "POSITIVE" else -row["confidence"],
        axis=1
    )
    return df


# ─────────────────────────────────────────────
# 3. ANALYSIS & INSIGHTS
# ─────────────────────────────────────────────

def generate_insights(df: pd.DataFrame) -> dict:
    """
    Extract business-relevant insights from the sentiment data.
    This section demonstrates data storytelling skills.
    """
    total = len(df)
    sentiment_counts = Counter(df["sentiment"])

    positive_pct = round(sentiment_counts["POSITIVE"] / total * 100, 1)
    negative_pct = round(sentiment_counts["NEGATIVE"] / total * 100, 1)

    avg_confidence = round(df["confidence"].mean(), 4)
    most_positive = df.loc[df["sentiment_score"].idxmax(), "text"]
    most_negative = df.loc[df["sentiment_score"].idxmin(), "text"]

    insights = {
        "total_analyzed": total,
        "positive_percentage": positive_pct,
        "negative_percentage": negative_pct,
        "average_confidence": avg_confidence,
        "most_positive_tweet": most_positive,
        "most_negative_tweet": most_negative,
        "overall_mood": "Positive 😊" if positive_pct > 50 else "Negative 😟"
    }

    return insights


# ─────────────────────────────────────────────
# 4. MAIN EXECUTION
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("   🤖 NLP Sentiment Analysis Pipeline")
    print("=" * 60)

    # Step 1: Load data
    df = load_sample_data()
    print(f"\n✅ Loaded {len(df)} tweets\n")

    # Step 2: Run model
    df = run_sentiment_analysis(df)

    # Step 3: Get insights
    insights = generate_insights(df)

    # Step 4: Display results
    print("\n📊 RESULTS:")
    print(df[["text", "sentiment", "confidence"]].to_string(index=False))

    print("\n\n📈 KEY INSIGHTS:")
    for key, value in insights.items():
        print(f"   {key}: {value}")

    # Step 5: Save results
    df.to_csv("sentiment_results.csv", index=False)
    with open("insights.json", "w") as f:
        json.dump(insights, f, indent=2)
    print("\n\n💾 Results saved to sentiment_results.csv and insights.json")


if __name__ == "__main__":
    main()
