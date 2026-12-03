
def generate_retention_recommendations(
    customer,
    churn_probability,
    customer_data
):
    """
    Generate transparent, rule-based customer retention actions.
    Risk bands are illustrative, not calibrated business thresholds.
    """

    recency = float(customer["Recency_Days"].iloc[0])
    frequency = float(customer["Frequency"].iloc[0])
    monetary = float(customer["Monetary"].iloc[0])

    median_spend = float(customer_data["Monetary"].median())
    high_value_threshold = float(
        customer_data["Monetary"].quantile(0.75)
    )

    recommendations = []

    # Churn-risk intervention
    if churn_probability >= 0.70:
        recommendations.append({
            "priority": "HIGH",
            "action": "Immediate retention outreach",
            "reason": "The model indicates a high illustrative churn-risk band.",
            "suggestion": (
                "Contact the customer with a personalised retention "
                "message and ask about their experience."
            )
        })

    elif churn_probability >= 0.40:
        recommendations.append({
            "priority": "MEDIUM",
            "action": "Proactive engagement",
            "reason": "The model indicates a moderate illustrative churn-risk band.",
            "suggestion": (
                "Send a relevant product update or personalised "
                "re-engagement communication."
            )
        })

    else:
        recommendations.append({
            "priority": "LOW",
            "action": "Maintain customer engagement",
            "reason": "The model indicates a low illustrative churn-risk band.",
            "suggestion": (
                "Continue normal engagement and monitor future "
                "purchase behaviour."
            )
        })

    # Inactivity-based recommendation
    if recency >= 180:
        recommendations.append({
            "priority": "HIGH",
            "action": "Win-back campaign",
            "reason": f"No recorded purchase in {int(recency)} days.",
            "suggestion": (
                "Send a reactivation campaign with relevant products "
                "or a limited-time incentive."
            )
        })

    elif recency >= 90:
        recommendations.append({
            "priority": "MEDIUM",
            "action": "Re-engagement campaign",
            "reason": f"The customer has been inactive for {int(recency)} days.",
            "suggestion": (
                "Share product recommendations or updates to encourage "
                "the next purchase."
            )
        })

    # Purchase-frequency recommendation
    if frequency <= 2:
        recommendations.append({
            "priority": "MEDIUM",
            "action": "Increase purchase frequency",
            "reason": "The customer has a relatively low recorded purchase frequency.",
            "suggestion": (
                "Introduce product discovery emails, useful bundles "
                "or repeat-purchase reminders."
            )
        })

    # Customer-value recommendation
    if monetary >= high_value_threshold:
        recommendations.append({
            "priority": "HIGH",
            "action": "Protect a high-value customer",
            "reason": "Historical spending is in the top quartile of the churn dataset.",
            "suggestion": (
                "Consider personalised service, loyalty benefits "
                "and priority customer support."
            )
        })

    elif monetary < median_spend:
        recommendations.append({
            "priority": "LOW",
            "action": "Encourage customer growth",
            "reason": "Historical spending is below the dataset median.",
            "suggestion": (
                "Recommend relevant complementary products "
                "without relying on aggressive discounts."
            )
        })

    return recommendations
