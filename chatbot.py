def get_chatbot_response(user_input):
    q = user_input.lower()

    if "1" in q or "churn" in q:
        return "Churn means customer stops buying from us. If a customer has not purchased for a long time, they are churned."
    elif "2" in q or "high" in q or "risk" in q:
        return "High-risk customers are those with low Recency, low Frequency and low Monetary value. They need offers and follow-up."
    elif "3" in q or "health" in q:
        return "Health Score is 0 to 100. High score means customer is active and loyal, low score means customer may leave soon."
    elif "4" in q or "rfm" in q:
        return "RFM means Recency, Frequency, Monetary. Recency = last purchase kab hua, Frequency = kitni baar kharida, Monetary = kitna paisa kharcha kiya."
    elif "5" in q or "retain" in q:
        return "To retain customers, give them discount, personal offer, reminder message and good service before they leave."
    elif "6" in q or "offer" in q or "discount" in q:
        return "For high-risk customers, give 10-20% discount, free delivery or personalised offer to bring them back."
    elif "7" in q or "model" in q or "predict" in q:
        return "We use Random Forest model. It learns from past customer data and predicts who will churn in future."
    elif "hello" in q or "hi" in q:
        return "Hi! I am Churn Assistant. Please choose a number from the menu - 1 to 7."
    else:
        return "Sorry, please choose a number from the menu - 1 to 7. For example, type 1 for Churn."