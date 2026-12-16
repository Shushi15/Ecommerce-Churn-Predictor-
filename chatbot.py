# chatbot.py - Simple Rule-based Chatbot for AI Part
# For E-Commerce Customer Churn Predictor

import pandas as pd

def get_chatbot_response(user_input, df=None):
    msg = user_input.lower().strip()

    # Greetings
    if any(word in msg for word in ["hi", "hello", "hey"]):
        return "Hi! I am Churn Assistant. Ask me about churn, high-risk customers, or health score."

    # What is churn
    if "churn" in msg and "what" in msg:
        return "Churn means customer stops buying from us. If a customer has not purchased for a long time, we mark them as churned."

    # High risk customers
    if "high risk" in msg or "risky" in msg:
        if df is not None and 'Churn' in df.columns:
            high_risk = df[df['Churn'] == 1].shape[0]
            return f"Currently there are {high_risk} high-risk / churned customers in the dataset. Check the Watchlist tab for their list."
        return "High-risk customers are those with high Recency (not purchased for long), low Frequency and low Monetary value."

    # Health score
    if "health" in msg or "score" in msg:
        return "Health Score is 0-100. 80+ = Healthy, 50-80 = At Risk, Below 50 = High Risk. It is calculated using RFM - Recency, Frequency, Monetary."

    # RFM
    if "rfm" in msg:
        return "RFM = Recency (last purchase kitne din pehle), Frequency (kitni baar kharida), Monetary (kitna paisa kharcha kiya)."

    # Model
    if "model" in msg or "accuracy" in msg or "random forest" in msg:
        return "We use Random Forest Classifier for churn prediction. It uses RFM features to predict if a customer will churn or not."

    # Revenue at risk
    if "revenue" in msg:
        return "Revenue at Risk = High-risk customers ka total Monetary value. Ye batata hai kitna paisa hum lose kar sakte hai."

    # How to retain
    if "retain" in msg or "save" in msg or "reduce" in msg:
        return "To retain customers: Give discount to high-risk customers, send reminder emails, and give personalized offers."

    # Bye
    if "bye" in msg or "thank" in msg:
        return "Welcome! All the best for your review"

    return "Sorry, I didn't understand. Try asking: What is churn? Who are high-risk customers? What is health score?"

# For testing
if __name__ == "__main__":
    print(get_chatbot_response("What is churn?"))
    print(get_chatbot_response("Who are high risk customers?"))
