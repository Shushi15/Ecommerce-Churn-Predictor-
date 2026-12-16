import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from io import BytesIO
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from sklearn.ensemble import IsolationForest

from src.retention_engine import generate_retention_recommendations
from pathlib import Path
from matplotlib.patches import Wedge
from sklearn.metrics import confusion_matrix


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ChurnGuard AI | Customer Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

# ============================================================
# 3. ENTERPRISE THEME
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --page: #0b1220;
        --panel: #121d30;
        --panel-2: #17243a;
        --border: #263852;
        --text: #edf4ff;
        --muted: #91a4bd;
        --blue: #38bdf8;
        --cyan: #22d3ee;
        --green: #34d399;
        --amber: #fbbf24;
        --red: #fb7185;
    }

    .stApp {
        background: radial-gradient(
            ellipse at 15% 0%, #14243b 0%, var(--page) 46%
        );
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(11, 18, 32, 0.88);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101b2d 0%, #0c1525 100%);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] > div {
        padding-top: 1.25rem;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #c5d3e5;
    }

    [data-testid="stSidebar"] hr {
        border-color: #2a3b54;
    }

    .brand-mark {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.25rem;
        font-weight: 800;
        letter-spacing: -0.4px;
        color: #f4f8ff;
        margin: 0 0 2px 0;
    }

    .brand-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 38px;
        height: 38px;
        border-radius: 12px;
        background: linear-gradient(135deg, #0ea5e9, #6366f1);
        box-shadow: 0 8px 24px rgba(14,165,233,.22);
        font-size: 19px;
    }

    .brand-caption {
        color: var(--muted);
        font-size: .78rem;
        margin: 4px 0 18px 48px;
    }

    .eyebrow {
        color: var(--cyan);
        text-transform: uppercase;
        letter-spacing: 1.6px;
        font-size: .70rem;
        font-weight: 800;
        margin-bottom: 7px;
    }

    .hero-title {
        color: #f7fbff;
        font-size: clamp(1.8rem, 3vw, 2.55rem);
        font-weight: 850;
        letter-spacing: -1.2px;
        line-height: 1.12;
        margin: 0;
    }

    .hero-subtitle {
        color: #9fb0c7;
        font-size: .94rem;
        margin-top: 9px;
        margin-bottom: 24px;
    }

    .section-heading {
        color: #edf4ff;
        font-size: 1.12rem;
        font-weight: 750;
        margin: 8px 0 12px 0;
    }

    .section-note {
        color: var(--muted);
        font-size: .82rem;
        margin-top: -7px;
        margin-bottom: 14px;
    }

    .metric-card {
        background: linear-gradient(
            145deg, rgba(26, 42, 65, .98), rgba(17, 29, 47, .98)
        );
        border: 1px solid #2a3d59;
        border-radius: 16px;
        padding: 17px 18px 16px 18px;
        min-height: 118px;
        box-shadow: 0 10px 28px rgba(0,0,0,.13);
        transition: transform .2s ease, border-color .2s ease;
        overflow: hidden;
    }

    .metric-card:hover {
        transform: translateY(-3px);
        border-color: #38bdf8;
    }

    .metric-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
    }

    .metric-label {
        color: #a9bad0;
        font-size: .78rem;
        font-weight: 650;
    }

    .metric-icon {
        width: 31px;
        height: 31px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 10px;
        background: rgba(56,189,248,.12);
        color: #67d5ff;
        font-size: 15px;
        flex-shrink: 0;
    }

    .metric-value {
        color: #f7fbff;
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -.7px;
        margin-top: 10px;
        line-height: 1.1;
        overflow-wrap: anywhere;
    }

    .metric-foot {
        color: #8196b1;
        font-size: .72rem;
        margin-top: 7px;
    }

    .info-panel {
        background: linear-gradient(
            145deg, rgba(23,36,58,.95), rgba(16,28,46,.95)
        );
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 17px 18px;
        overflow: hidden;
    }

    .info-title {
        color: #a9bad0;
        font-size: .78rem;
        font-weight: 650;
        margin-bottom: 8px;
    }

    .info-value {
        color: #f7fbff;
        font-size: 1.45rem;
        font-weight: 800;
        overflow-wrap: anywhere;
    }

    .pill {
        display: inline-block;
        border-radius: 999px;
        padding: 5px 10px;
        font-size: .70rem;
        font-weight: 750;
        letter-spacing: .3px;
        background: rgba(56,189,248,.12);
        color: #7dd3fc;
        border: 1px solid rgba(56,189,248,.22);
    }

    .callout {
        border: 1px solid #29435f;
        background: rgba(19,39,62,.78);
        border-radius: 13px;
        padding: 13px 15px;
        color: #c6d7ea;
        font-size: .86rem;
    }

    .risk-high {
        border-color: rgba(251,113,133,.45);
        background: rgba(127,29,29,.22);
    }

    .risk-medium {
        border-color: rgba(251,191,36,.42);
        background: rgba(120,75,10,.18);
    }

    .risk-low {
        border-color: rgba(52,211,153,.40);
        background: rgba(6,95,70,.18);
    }

    div[data-testid="stDataFrame"],
    div[data-testid="stTable"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }

    div[data-testid="stMetric"] {
        background: var(--panel-2);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 14px 16px;
    }

    div[data-testid="stMetricLabel"] {
        color: #a9bad0;
    }

    div[data-testid="stMetricValue"] {
        color: #f7fbff;
    }

    div.stButton > button {
        border-radius: 10px;
        border: 1px solid #2386b8;
        font-weight: 750;
        background: linear-gradient(90deg,#0284c7,#2563eb);
        color: white;
        min-height: 2.7rem;
        transition: all .18s ease;
    }

    div.stButton > button:hover {
        border-color: #7dd3fc;
        box-shadow: 0 5px 18px rgba(14,165,233,.22);
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background: #17243a;
        border-color: #30445f;
        border-radius: 10px;
    }

    .footer-note {
        color: #71859f;
        font-size: .72rem;
        padding-top: 8px;
    }

    @media (max-width: 768px) {
        .hero-title { font-size: 1.7rem; }
        .metric-value { font-size: 1.35rem; }
        .info-value { font-size: 1.2rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 4. CACHED DATA AND MODEL LOADING
# ============================================================

@st.cache_data(show_spinner="Loading customer analytics data...")
def load_data():
    churn = pd.read_csv(DATA_DIR / "churn_dataset.csv")
    rfm = pd.read_csv(DATA_DIR / "customer_rfm.csv")
    temporal_test = pd.read_csv(DATA_DIR / "temporal_test_dataset.csv")
    temporal_predictions = pd.read_csv(
        REPORT_DIR / "temporal_test_predictions.csv"
    )
    temporal_results = pd.read_csv(
        REPORT_DIR / "temporal_validation_results.csv"
    )

    return (
        churn,
        rfm,
        temporal_test,
        temporal_predictions,
        temporal_results,
    )


@st.cache_resource(show_spinner="Loading trained prediction model...")
def load_model():
    return joblib.load(MODEL_DIR / "temporal_logistic_regression.pkl")


try:
    (
        churn_df,
        rfm_df,
        temporal_test_df,
        temporal_predictions_df,
        temporal_results,
    ) = load_data()

    model = load_model()

except FileNotFoundError as error:
    st.error(f"Required project file not found: {error}")
    st.info(
        "Run the data preparation and temporal validation scripts "
        "before starting the dashboard."
    )
    st.stop()

except Exception as error:
    st.error(
        f"The dashboard could not load a required data or model file: {error}"
    )
    st.stop()


# ============================================================
# 5. SHARED HELPERS
# ============================================================
def explain_logistic_prediction(model, features):
    """
    Explain a binary Logistic Regression prediction using
    feature contributions on the log-odds scale.
    """
    if not hasattr(model, "steps") or len(model.steps) < 2:
        raise ValueError("The loaded model is not a preprocessing pipeline.")

    classifier = model.steps[-1][1]

    if not hasattr(classifier, "coef_"):
        raise ValueError("The final model does not expose Logistic Regression coefficients.")

    classes = getattr(classifier, "classes_", np.array([0, 1]))

    if 1 not in classes:
        raise ValueError("The model does not contain the churn class (1).")

    # Transform the customer using the pipeline's fitted preprocessing.
    transformed = model[:-1].transform(features)
    transformed = np.asarray(transformed, dtype=float)

    # For binary Logistic Regression, coef_[0] represents classes_[1].
    coefficients = np.asarray(classifier.coef_[0], dtype=float)

    if transformed.shape[1] != len(coefficients):
        raise ValueError("Feature count does not match model coefficients.")

    contributions = transformed[0] * coefficients

    explanation = pd.DataFrame({
        "Feature": features.columns,
        "Contribution": contributions
    })

    explanation["Direction"] = np.where(
        explanation["Contribution"] > 1e-10,
        "Increases churn score",
        np.where(
            explanation["Contribution"] < -1e-10,
            "Decreases churn score",
            "Minimal effect"
        )
    )

    explanation["Absolute contribution"] = (
        explanation["Contribution"].abs()
    )

    explanation = explanation.sort_values(
        "Absolute contribution",
        ascending=False
    ).reset_index(drop=True)

    return explanation

def prepare_customer_features(data):
    feature_columns = [
        "Recency_Days",
        "Frequency",
        "Monetary",
        "Total_Quantity",
        "Unique_Products",
        "Average_Order_Value",
    ]

    features = data[feature_columns].copy()

    log_columns = [
        "Frequency",
        "Monetary",
        "Total_Quantity",
        "Unique_Products",
        "Average_Order_Value",
    ]

    for column in log_columns:
        features[f"Log_{column}"] = np.log1p(
            features[column].clip(lower=0)
        )

    return features


def generate_churn_pdf_report(churn_data):
    """Generate a PDF summary of customer churn analytics."""

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=45,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(
        Paragraph("ChurnGuard AI", styles["Title"])
    )
    story.append(
        Paragraph(
            "Customer Intelligence & Retention Report",
            styles["Heading2"],
        )
    )
    story.append(Spacer(1, 18))

    total_customers = len(churn_data)
    churned = int((churn_data["Churn"] == 1).sum())
    active = int((churn_data["Churn"] == 0).sum())
    churn_rate = (
        churned / total_customers * 100
        if total_customers else 0
    )

    summary = [
        ["Metric", "Value"],
        ["Total Customers", f"{total_customers:,}"],
        ["Active Customers", f"{active:,}"],
        ["Churned Customers", f"{churned:,}"],
        ["Historical Churn Rate", f"{churn_rate:.2f}%"],
    ]

    table = Table(summary, colWidths=[250, 200])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F0F4F8")),
    ]))

    story.append(
        Paragraph("Customer Summary", styles["Heading2"])
    )
    story.append(Spacer(1, 8))
    story.append(table)
    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "This report summarizes historical customer data "
            "used by the ChurnGuard AI platform. Churn predictions "
            "are generated by the trained Logistic Regression model.",
            styles["BodyText"],
        )
    )

    document.build(story)

    buffer.seek(0)
    return buffer.getvalue()

def hero(eyebrow, title, subtitle, badge_text=None):
    badge_html = (
        f'<span class="pill">{badge_text}</span>'
        if badge_text else ""
    )

    st.markdown(
        f'<div class="eyebrow">{eyebrow}</div>'
        f'<div style="display:flex;align-items:center;'
        f'justify-content:space-between;gap:12px;flex-wrap:wrap;">'
        f'<h1 class="hero-title">{title}</h1>{badge_html}</div>'
        f'<div class="hero-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def section_title(title, note=None):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True,
    )

    if note:
        st.markdown(
            f'<div class="section-note">{note}</div>',
            unsafe_allow_html=True,
        )


def metric_card(column, label, value, icon, foot=""):
    html = (
        f'<div class="metric-card">'
        f'<div class="metric-top">'
        f'<span class="metric-label">{label}</span>'
        f'<span class="metric-icon">{icon}</span>'
        f'</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-foot">{foot}</div>'
        f'</div>'
    )

    column.markdown(html, unsafe_allow_html=True)


def info_card(column, label, value):
    html = (
        f'<div class="info-panel">'
        f'<div class="info-title">{label}</div>'
        f'<div class="info-value">{value}</div>'
        f'</div>'
    )

    column.markdown(html, unsafe_allow_html=True)


def style_axis(ax, title=None):
    ax.set_facecolor("#121d30")
    ax.tick_params(colors="#a9bad0", labelsize=9)
    ax.xaxis.label.set_color("#a9bad0")
    ax.yaxis.label.set_color("#a9bad0")

    if title:
        ax.set_title(
            title,
            color="#edf4ff",
            fontsize=12,
            fontweight="bold",
            pad=14,
        )

    for spine in ax.spines.values():
        spine.set_color("#2a3d59")

    ax.grid(
        axis="y",
        color="#2a3d59",
        alpha=.65,
        linewidth=.7,
    )
    ax.set_axisbelow(True)


def render_bar_chart(
    labels,
    values,
    title,
    color="#38bdf8",
    horizontal=False,
    height=4.0,
):
    fig, ax = plt.subplots(
        figsize=(8, height),
        facecolor="#121d30",
    )

    if horizontal:
        bars = ax.barh(
            labels,
            values,
            color=color,
            height=.62,
        )
        ax.invert_yaxis()
        ax.set_xlabel("Customers", color="#a9bad0")

        for bar, value in zip(bars, values):
            ax.text(
                value,
                bar.get_y() + bar.get_height() / 2,
                f" {int(value):,}",
                va="center",
                color="#dce8f7",
                fontsize=8,
            )
    else:
        bars = ax.bar(
            labels,
            values,
            color=color,
            width=.58,
        )
        ax.set_ylabel("Customers", color="#a9bad0")
        ax.tick_params(axis="x", rotation=20)

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{int(value):,}",
                ha="center",
                va="bottom",
                color="#dce8f7",
                fontsize=8,
            )

    style_axis(ax, title)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_donut(active, churned):
    fig, ax = plt.subplots(
        figsize=(6, 4),
        facecolor="#121d30",
    )

    values = [active, churned]
    colors = ["#38bdf8", "#fb7185"]

    wedges, _ = ax.pie(
        values,
        colors=colors,
        startangle=90,
        wedgeprops={
            "width": .34,
            "edgecolor": "#121d30",
            "linewidth": 3,
        },
    )

    ax.text(
        0, .06, f"{active + churned:,}",
        ha="center", va="center",
        color="#f7fbff", fontsize=22, fontweight="bold",
    )

    ax.text(
        0, -.20, "CUSTOMERS",
        ha="center", va="center",
        color="#91a4bd", fontsize=8,
    )

    ax.legend(
        wedges,
        [f"Active  {active:,}", f"Churned  {churned:,}"],
        loc="lower center",
        bbox_to_anchor=(.5, -.12),
        ncol=2,
        frameon=False,
        labelcolor="#c5d3e5",
        fontsize=9,
    )

    ax.set_facecolor("#121d30")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ============================================================
# FIXED CHURN PROBABILITY GAUGE
# ============================================================

def render_probability_gauge(probability):
    probability = float(np.clip(probability, 0, 1))

    color = (
        "#34d399" if probability < .40
        else "#fbbf24" if probability < .70
        else "#fb7185"
    )

    fig, ax = plt.subplots(
        figsize=(4.8, 2.8),
        facecolor="#17243a",
    )

    ax.set_facecolor("#17243a")

    # Background semicircle.
    ax.add_patch(
        Wedge(
            (0, 0),
            1,
            0,
            180,
            width=.22,
            facecolor="#263852",
            edgecolor="none",
        )
    )

    # Probability-filled semicircle.
    if probability > 0:
        ax.add_patch(
            Wedge(
                (0, 0),
                1,
                0,
                180 * probability,
                width=.22,
                facecolor=color,
                edgecolor="none",
            )
        )

    # Text is positioned in ordinary Cartesian coordinates.
    ax.text(
        0,
        -.10,
        f"{probability * 100:.1f}%",
        ha="center",
        va="center",
        color="#f7fbff",
        fontsize=25,
        fontweight="bold",
    )

    ax.text(
        0,
        -.34,
        "PREDICTED CHURN PROBABILITY",
        ha="center",
        va="center",
        color="#91a4bd",
        fontsize=8,
        fontweight="bold",
    )

    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-.48, 1.12)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.tight_layout(pad=.4)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    # ============================================================
# 6. SIDEBAR NAVIGATION AND PROJECT STATUS
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand-mark">
            <span class="brand-icon">🛡️</span>
            ChurnGuard AI
        </div>
        <div class="brand-caption">
            CUSTOMER INTELLIGENCE PLATFORM
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    page = st.radio(
    "WORKSPACE",
    [
        "Dashboard Overview",
        "Customer Analytics",
        "Churn Prediction",
        "Customer Comparison",
        "Model Performance",
        "Customer Anomaly Detection",
        "Customer Lifetime Value",
        "SHAP Explainability",
        "Customer Health Score",
        "Churn What-if Simulator",
        "PDF Reports",
        "Revenue at Risk",
    ],
    label_visibility="visible",
)

    st.divider()
    st.markdown("#### PROJECT SNAPSHOT")
    with st.sidebar.expander("Dataset · Online Retail II"):
        st.write("Transactions: 1,067,371")
        st.write("Period: Dec 2009 – Dec 2011")
        st.write("Source: Online Retail II")

    with st.sidebar.expander(f"Customer profiles · {len(churn_df):,}"):
        st.write("Customer-level behavioural profiles")
        st.write("Features: Recency, Frequency, Monetary")

    with st.sidebar.expander("Classifier · Logistic Regression"):
        st.write("Algorithm: Logistic Regression")
        st.write("Task: Binary churn classification")
        st.write("Output: Customer churn probability")

    with st.sidebar.expander("Evaluation · Temporal holdout"):
        st.write("Accuracy: 69.65%")
        st.write("Precision: 66.02%")
        st.write("Recall: 79.40%")
        st.write("F1 Score: 72.09%")
        st.write("ROC-AUC: 0.7622")

    st.divider()
    st.markdown("#### MODEL STATUS")

    st.markdown(
        '<span class="pill">● MODEL LOADED</span>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Historical validation metrics are shown "
        "in the Model Performance workspace."
    )

    st.divider()

    st.markdown(
        """
        <div class="footer-note">
            ChurnGuard AI · E-Commerce Customer Churn Predictor
            <br>
            Built with Python, Pandas, Scikit-learn and Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 7. SHARED BUSINESS METRICS
# ============================================================

total_customers = len(churn_df)

churned_customers = int(
    (churn_df["Churn"] == 1).sum()
)

active_customers = int(
    (churn_df["Churn"] == 0).sum()
)

churn_rate = (
    churned_customers / total_customers * 100
    if total_customers else 0.0
)

total_revenue = float(churn_df["Monetary"].sum())

average_spending = (
    float(churn_df["Monetary"].mean())
    if total_customers else 0.0
)


# ============================================================
# REVENUE AT RISK CALCULATIONS
# ============================================================

risk_df = temporal_predictions_df.merge(
    churn_df[["Customer ID", "Monetary"]],
    on="Customer ID",
    how="left"
)

risk_df = risk_df.dropna(
    subset=["Monetary", "Churn_Probability"]
).copy()

risk_df["Revenue_At_Risk"] = (
    risk_df["Monetary"] * risk_df["Churn_Probability"]
)

def assign_risk(probability):
    if probability >= 0.70:
        return "High Risk"
    elif probability >= 0.40:
        return "Medium Risk"
    else:
        return "Low Risk"

risk_df["Risk_Category"] = (
    risk_df["Churn_Probability"].apply(assign_risk)
)

total_revenue_at_risk = risk_df["Revenue_At_Risk"].sum()

high_risk_customers = risk_df[
    risk_df["Risk_Category"] == "High Risk"
]

high_risk_count = len(high_risk_customers)

average_churn_probability = (
    risk_df["Churn_Probability"].mean() * 100
    if not risk_df.empty else 0
)

# ============================================================
# 8. DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    hero(
        "CUSTOMER INTELLIGENCE / OVERVIEW",
        "Know your customers. Protect your revenue.",
        "An interactive view of customer activity, historical churn "
        "and value segments from the Online Retail II dataset.",
        "LIVE DATA VIEW",
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")

    metric_card(
        k1,
        "Total customers",
        f"{total_customers:,}",
        "👥",
        "Customer profiles in churn dataset",
    )

    metric_card(
        k2,
        "Churned customers",
        f"{churned_customers:,}",
        "↗",
        "Historically labelled as churned",
    )

    metric_card(
        k3,
        "Active customers",
        f"{active_customers:,}",
        "✓",
        "Historically labelled as active",
    )

    metric_card(
        k4,
        "Historical churn rate",
        f"{churn_rate:.2f}%",
        "⚠",
        "Share of customers labelled churned",
    )

    st.write("")

    left, right = st.columns([1, 1.35], gap="large")

    with left:
        section_title(
            "Customer status mix",
            "Historical active and churned customer counts",
        )

        render_donut(active_customers, churned_customers)

    with right:
        section_title(
            "RFM customer segments",
            "Distribution of customers across the RFM segments",
        )

        segment_counts = (
            rfm_df["Segment"]
            .value_counts()
            .sort_values(ascending=True)
        )

        render_bar_chart(
            segment_counts.index.tolist(),
            segment_counts.values.tolist(),
            "Customer segment distribution",
            color="#8b7cf6",
            horizontal=True,
            height=4.4,
        )

    section_title(
        "Business snapshot",
        "Historical customer value from the available transaction dataset",
    )

    b1, b2, b3 = st.columns(3, gap="medium")

    info_card(
        b1,
        "Historical customer revenue",
        f"£{total_revenue:,.2f}",
    )

    info_card(
        b2,
        "Average customer spending",
        f"£{average_spending:,.2f}",
    )

    info_card(
        b3,
        "Historical RFM profiles",
        f"{len(rfm_df):,}",
    )

    st.markdown(
        """
        <div class="callout">
            <strong>Data population note:</strong>
            Churn metrics are based on customers included in the
            defined churn observation window. RFM analysis uses a
            broader population of customers with qualifying
            transactions across the available history. These
            customer counts therefore represent different
            populations and should not be compared directly.
            <br><br>
            Revenue and churn figures describe the available
            transaction history. They are not forecasts of future
            revenue or guaranteed future churn.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 9. CUSTOMER ANALYTICS
# ============================================================

elif page == "Customer Analytics":

    hero(
        "CUSTOMER INTELLIGENCE / SEGMENTS",
        "Customer analytics",
        "Explore customer value, purchase frequency and RFM-based "
        "behaviour across the available transaction history.",
        "RFM ANALYSIS",
    )

    segments = (
        ["All segments"]
        + sorted(rfm_df["Segment"].dropna().unique().tolist())
    )

    filter_col, search_col = st.columns([1, 1.5])

    with filter_col:
        selected_segment = st.selectbox(
            "Customer segment",
            segments,
        )

    with search_col:
        customer_search = st.text_input(
            "Find customer ID",
            placeholder="Enter a customer ID...",
        )

    filtered_rfm = rfm_df.copy()

    if selected_segment != "All segments":
        filtered_rfm = filtered_rfm[
            filtered_rfm["Segment"] == selected_segment
        ]

    if customer_search.strip():
        filtered_rfm = filtered_rfm[
            filtered_rfm["CustomerID"]
            .astype(str)
            .str.contains(
                customer_search.strip(),
                case=False,
                na=False,
            )
        ]

    avg_frequency = (
        float(filtered_rfm["Frequency"].mean())
        if not filtered_rfm.empty else 0.0
    )

    avg_monetary = (
        float(filtered_rfm["Monetary"].mean())
        if not filtered_rfm.empty else 0.0
    )

    avg_recency = (
        float(filtered_rfm["Recency"].mean())
        if not filtered_rfm.empty else 0.0
    )

    a, b, c, d = st.columns(4, gap="medium")

    metric_card(
        a,
        "Customers in view",
        f"{len(filtered_rfm):,}",
        "👥",
        "After applying selected filters",
    )

    metric_card(
        b,
        "Average frequency",
        f"{avg_frequency:.2f}",
        "🔁",
        "Average recorded purchase frequency",
    )

    metric_card(
        c,
        "Average monetary value",
        f"£{avg_monetary:,.2f}",
        "£",
        "Average historical customer spend",
    )

    metric_card(
        d,
        "Average recency",
        f"{avg_recency:.1f} days",
        "◷",
        "Average recency in the RFM table",
    )

    st.write("")

    chart_col, detail_col = st.columns([1.1, 1], gap="large")

    with chart_col:
        section_title(
            "Segment distribution",
            "Overall RFM segment population",
        )

        counts = (
            rfm_df["Segment"]
            .value_counts()
            .sort_values(ascending=True)
        )

        render_bar_chart(
            counts.index.tolist(),
            counts.values.tolist(),
            "Customers by RFM segment",
            color="#34d399",
            horizontal=True,
            height=4.5,
        )

    with detail_col:
        section_title(
            "Segment profile",
            "Average recency and monetary value for the current selection",
        )

        if not filtered_rfm.empty:
            p1, p2 = st.columns(2)

            info_card(
                p1,
                "Average RFM score",
                f"{filtered_rfm['RFM_Score'].mean():.1f}",
            )

            info_card(
                p2,
                "Top customer spend",
                f"£{filtered_rfm['Monetary'].max():,.2f}",
            )
        else:
            st.info("No customers match the selected filters.")

    section_title(
        "Customer records",
        "Sorted by historical monetary value",
    )

    display_columns = [
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary",
        "RFM_Score",
        "Segment",
    ]

    if filtered_rfm.empty:
        st.info(
            "No customer records to display. Adjust the filters above."
        )
    else:
        display_df = filtered_rfm[
            display_columns
        ].sort_values(
            "Monetary",
            ascending=False,
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            height=350,
        )

        st.download_button(
            "⬇ Download filtered customer data",
            data=filtered_rfm.to_csv(index=False).encode("utf-8"),
            file_name="churnguard_customer_analytics.csv",
            mime="text/csv",
        )
        # ============================================================
# 10. CHURN PREDICTION
# ============================================================

elif page == "Churn Prediction":

    hero(
        "PREDICTIVE INTELLIGENCE / CUSTOMER RISK",
        "Customer churn prediction",
        "Score a customer using historical behavioural features "
        "and the saved temporal model.",
        "INDIVIDUAL SCORING",
    )

    st.markdown(
        """
        <div class="callout">
            Select a customer from the temporal test dataset.
            The model uses historical customer features prepared
            during the project pipeline. This is retrospective
            scoring on the saved temporal test data, not continuous
            monitoring of new transactions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    available_customers = (
        temporal_test_df["Customer ID"]
        .dropna()
        .astype(int)
        .tolist()
    )

    if not available_customers:
        st.warning(
            "The temporal test dataset does not contain any customer IDs."
        )
        st.stop()

    selected_customer = st.selectbox(
        "Select customer ID",
        available_customers,
    )

    customer_row = temporal_test_df[
        temporal_test_df["Customer ID"] == selected_customer
    ].iloc[[0]]

    section_title(
        "Purchase behaviour",
        "Historical customer features used for this prediction",
    )

    r1, r2, r3, r4 = st.columns(4, gap="medium")

    metric_card(
        r1,
        "Recency",
        f"{int(customer_row['Recency_Days'].iloc[0])} days",
        "◷",
        "Days since the last recorded purchase",
    )

    metric_card(
        r2,
        "Frequency",
        f"{int(customer_row['Frequency'].iloc[0]):,}",
        "🔁",
        "Recorded purchase frequency",
    )

    metric_card(
        r3,
        "Monetary value",
        f"£{customer_row['Monetary'].iloc[0]:,.2f}",
        "£",
        "Historical customer monetary value",
    )

    metric_card(
        r4,
        "Unique products",
        f"{int(customer_row['Unique_Products'].iloc[0]):,}",
        "▦",
        "Distinct products purchased",
    )

    st.write("")

    if st.button(
        "Run churn risk prediction",
        type="primary",
        use_container_width=True,
    ):
        try:
            customer_features = prepare_customer_features(customer_row)

            probability = float(
                model.predict_proba(customer_features)[0][1]
            )

            prediction = int(
                model.predict(customer_features)[0]
            )

            st.session_state["last_prediction"] = {
                "customer_id": int(selected_customer),
                "probability": probability,
                "prediction": prediction,
            }

        except Exception as error:
            st.error(
                f"Prediction could not be completed: {error}"
            )

    result = st.session_state.get("last_prediction")

    if result and result["customer_id"] == int(selected_customer):

        probability = result["probability"]
        prediction = result["prediction"]

        st.write("")

        gauge_col, outcome_col = st.columns(
            [1, 1.2],
            gap="large",
        )

        with gauge_col:
            section_title(
                "Predicted churn probability",
                "Model probability for the selected customer",
            )

            render_probability_gauge(probability)

        with outcome_col:
            section_title(
                "Prediction outcome",
                "Classification from the model's default decision threshold",
            )

            if prediction == 1:
                st.markdown(
                    """
                    <div class="callout risk-high">
                        <strong style="color:#fb7185;font-size:1.05rem;">
                            ● Predicted churn
                        </strong>
                        <br>
                        <span style="color:#d8c2ca;">
                            The model classifies this customer in the churn class.
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="callout risk-low">
                        <strong style="color:#34d399;font-size:1.05rem;">
                            ● Predicted active
                        </strong>
                        <br>
                        <span style="color:#c5e8dc;">
                            The model classifies this customer in the active class.
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if probability >= .70:
                st.markdown(
                    """
                    <div class="callout risk-high" style="margin-top:12px;">
                        High illustrative risk band.
                        Consider reviewing this customer for a retention intervention.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            elif probability >= .40:
                st.markdown(
                    """
                    <div class="callout risk-medium" style="margin-top:12px;">
                        Moderate illustrative risk band.
                        Monitor future purchase activity.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            else:
                st.markdown(
                    """
                    <div class="callout risk-low" style="margin-top:12px;">
                        Low illustrative risk band based on the displayed probability.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.caption(
            "Risk bands are illustrative dashboard categories, "
            "not calibrated business thresholds. Model probabilities "
            "are not guarantees of future behaviour."
        )
                # MODEL-BASED CUSTOMER PREDICTION EXPLANATION

        section_title(
            "Why did the model make this prediction?",
            "Feature contributions from the fitted Logistic Regression model"
        )

        try:
            explanation_df = explain_logistic_prediction(
                model,
                prepare_customer_features(customer_row)
            )

            positive_drivers = explanation_df[
                explanation_df["Contribution"] > 1e-10
            ].head(3)

            negative_drivers = explanation_df[
                explanation_df["Contribution"] < -1e-10
            ].head(3)

            driver_col, protective_col = st.columns(2, gap="large")

            with driver_col:
                st.markdown(
                    '<div class="callout risk-high">'
                    '<strong>Factors increasing churn score</strong></div>',
                    unsafe_allow_html=True
                )

                if positive_drivers.empty:
                    st.info("No positive feature contributions found.")
                else:
                    for _, driver in positive_drivers.iterrows():
                        st.markdown(
                            f"""
                            <div class="callout risk-high"
                                 style="margin-top:9px;">
                                <strong>{driver['Feature'].replace('_', ' ')}</strong>
                                <br>
                                Contribution:
                                +{driver['Contribution']:.3f} log-odds
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

            with protective_col:
                st.markdown(
                    '<div class="callout risk-low">'
                    '<strong>Factors decreasing churn score</strong></div>',
                    unsafe_allow_html=True
                )

                if negative_drivers.empty:
                    st.info("No negative feature contributions found.")
                else:
                    for _, driver in negative_drivers.iterrows():
                        st.markdown(
                            f"""
                            <div class="callout risk-low"
                                 style="margin-top:9px;">
                                <strong>{driver['Feature'].replace('_', ' ')}</strong>
                                <br>
                                Contribution:
                                {driver['Contribution']:.3f} log-odds
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

            with st.expander("View all feature contributions"):
                display_explanation = explanation_df[
                    ["Feature", "Contribution", "Direction"]
                ].copy()

                display_explanation["Contribution"] = (
                    display_explanation["Contribution"].map(
                        lambda value: f"{value:+.4f}"
                    )
                )

                st.dataframe(
                    display_explanation,
                    use_container_width=True,
                    hide_index=True
                )

            st.caption(
                "Positive contributions push the model score towards churn; "
                "negative contributions push it away from churn. "
                "Contributions are measured on the log-odds scale and "
                "describe model behaviour, not cause and effect."
            )

        except Exception as explanation_error:
            st.warning(
                f"Model explanation is unavailable: {explanation_error}"
            )

        # CUSTOMER RETENTION RECOMMENDATIONS

        section_title(
            "Recommended retention actions",
            "Suggested business actions based on churn risk and purchase behaviour"
        )

        recommendations = generate_retention_recommendations(
            customer=customer_row,
            churn_probability=probability,
            customer_data=churn_df
        )

        for recommendation in recommendations:

            priority = recommendation["priority"]

            css_class = (
                "risk-high" if priority == "HIGH"
                else "risk-medium" if priority == "MEDIUM"
                else "risk-low"
            )

            st.markdown(
                f"""
                <div class="callout {css_class}" style="margin-bottom:12px;">
                    <strong>{priority} PRIORITY · {recommendation['action']}</strong>
                    <br><br>
                    <strong>Why:</strong> {recommendation['reason']}
                    <br>
                    <strong>Suggested action:</strong>
                    {recommendation['suggestion']}
                </div>
                """,
                unsafe_allow_html=True
            )


    elif result:
        st.info(
            "A prediction for another customer is available. "
            "Run prediction again for the currently selected customer."
        )

    else:
        st.info(
            "Choose a customer and select Run churn risk prediction "
            "to view the model result."
        )

# ============================================================
# 11. CUSTOMER COMPARISON
# ============================================================

elif page == "Customer Comparison":

    hero(
        "CUSTOMER INTELLIGENCE / COMPARISON",
        "Compare customer risk",
        "Compare two customers using churn probability, purchase "
        "behaviour and model predictions.",
        "CUSTOMER COMPARISON",
    )

    st.markdown(
        """
        <div class="callout">
            Select two customers from the temporal test dataset.
            Both customers are scored using the same saved
            Logistic Regression model.
        </div>
        """,
        unsafe_allow_html=True,
    )

    customer_ids = sorted(
        temporal_test_df["Customer ID"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )

    if len(customer_ids) < 2:
        st.warning("At least two customers are required for comparison.")
        st.stop()

    left_select, right_select = st.columns(2, gap="large")

    with left_select:
        customer_a_id = st.selectbox(
            "Select first customer",
            customer_ids,
            index=0,
            key="comparison_customer_a",
        )

    available_b = [
        customer_id
        for customer_id in customer_ids
        if customer_id != customer_a_id
    ]

    default_b_index = min(1, len(available_b) - 1)

    with right_select:
        customer_b_id = st.selectbox(
            "Select second customer",
            available_b,
            index=default_b_index,
            key="comparison_customer_b",
        )

    customer_a = temporal_test_df[
        temporal_test_df["Customer ID"] == customer_a_id
    ].iloc[[0]]

    customer_b = temporal_test_df[
        temporal_test_df["Customer ID"] == customer_b_id
    ].iloc[[0]]

    try:
        features_a = prepare_customer_features(customer_a)
        features_b = prepare_customer_features(customer_b)

        probability_a = float(
            model.predict_proba(features_a)[0][1]
        )

        probability_b = float(
            model.predict_proba(features_b)[0][1]
        )

        prediction_a = int(model.predict(features_a)[0])
        prediction_b = int(model.predict(features_b)[0])

        st.write("")

        section_title(
            "Churn risk comparison",
            "Model-generated churn probabilities for both customers",
        )

        col_a, col_b = st.columns(2, gap="large")

        def risk_label(probability):
            if probability >= 0.70:
                return "HIGH RISK", "risk-high"
            elif probability >= 0.40:
                return "MEDIUM RISK", "risk-medium"
            return "LOW RISK", "risk-low"

        with col_a:
            label_a, class_a = risk_label(probability_a)

            st.markdown(
                f"""
                <div class="info-panel">
                    <div class="info-title">CUSTOMER {customer_a_id}</div>
                    <div class="info-value">
                        {probability_a * 100:.1f}%
                    </div>
                    <br>
                    <div class="callout {class_a}">
                        <strong>{label_a}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.caption(
                "Prediction: "
                + ("Churn" if prediction_a == 1 else "Active")
            )

        with col_b:
            label_b, class_b = risk_label(probability_b)

            st.markdown(
                f"""
                <div class="info-panel">
                    <div class="info-title">CUSTOMER {customer_b_id}</div>
                    <div class="info-value">
                        {probability_b * 100:.1f}%
                    </div>
                    <br>
                    <div class="callout {class_b}">
                        <strong>{label_b}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.caption(
                "Prediction: "
                + ("Churn" if prediction_b == 1 else "Active")
            )

        difference = abs(probability_a - probability_b) * 100

        if probability_a > probability_b:
            higher_risk_id = customer_a_id
        elif probability_b > probability_a:
            higher_risk_id = customer_b_id
        else:
            higher_risk_id = None

        st.write("")

        if higher_risk_id is not None:
            st.markdown(
                f"""
                <div class="callout risk-medium">
                    <strong>Comparison insight</strong>
                    <br><br>
                    Customer {higher_risk_id} has a higher predicted
                    churn probability by {difference:.1f} percentage
                    points.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Both customers have the same predicted churn probability.")

        section_title(
            "Purchase behaviour comparison",
            "Compare the historical features used by the model",
        )

        comparison_data = pd.DataFrame({
            "Metric": [
                "Recency (days)",
                "Purchase frequency",
                "Monetary value (£)",
                "Total quantity",
                "Unique products",
                "Average order value (£)",
            ],
            f"Customer {customer_a_id}": [
                float(customer_a["Recency_Days"].iloc[0]),
                float(customer_a["Frequency"].iloc[0]),
                float(customer_a["Monetary"].iloc[0]),
                float(customer_a["Total_Quantity"].iloc[0]),
                float(customer_a["Unique_Products"].iloc[0]),
                float(customer_a["Average_Order_Value"].iloc[0]),
            ],
            f"Customer {customer_b_id}": [
                float(customer_b["Recency_Days"].iloc[0]),
                float(customer_b["Frequency"].iloc[0]),
                float(customer_b["Monetary"].iloc[0]),
                float(customer_b["Total_Quantity"].iloc[0]),
                float(customer_b["Unique_Products"].iloc[0]),
                float(customer_b["Average_Order_Value"].iloc[0]),
            ],
        })

        st.dataframe(
            comparison_data,
            use_container_width=True,
            hide_index=True,
        )

        section_title(
            "Feature-level differences",
            "Positive differences mean the first customer has a higher value",
        )

        difference_data = comparison_data.copy()

        difference_data["Difference (A - B)"] = (
            difference_data[f"Customer {customer_a_id}"]
            - difference_data[f"Customer {customer_b_id}"]
        )

        st.dataframe(
            difference_data[
                ["Metric", "Difference (A - B)"]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Risk bands are illustrative dashboard categories, not "
            "calibrated business thresholds. Comparison results describe "
            "the historical temporal test dataset and do not guarantee "
            "future customer behaviour."
        )

    except Exception as error:
        st.error(
            f"Customer comparison could not be completed: {error}"
        )


# ============================================================
# 12. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    hero(
        "MODEL INTELLIGENCE / VALIDATION",
        "Model performance",
        "Review historical temporal holdout results for the "
        "currently integrated classifier.",
        "TEMPORAL HOLDOUT",
    )

    if temporal_results.empty:
        st.warning(
            "The temporal validation results file contains no results."
        )
        st.stop()

    result = temporal_results.iloc[0]

    m1, m2, m3 = st.columns(3, gap="medium")

    metric_card(
        m1,
        "Accuracy",
        f"{result['Accuracy'] * 100:.2f}%",
        "◎",
        "Correct predictions / all test predictions",
    )

    metric_card(
        m2,
        "Precision",
        f"{result['Precision'] * 100:.2f}%",
        "✓",
        "Positive predictions that were correct",
    )

    metric_card(
        m3,
        "Recall",
        f"{result['Recall'] * 100:.2f}%",
        "↗",
        "Actual churn cases identified",
    )

    m4, m5, m6 = st.columns(3, gap="medium")

    metric_card(
        m4,
        "F1 score",
        f"{result['F1_Score']:.4f}",
        "⚖",
        "Harmonic mean of precision and recall",
    )

    metric_card(
        m5,
        "ROC-AUC",
        f"{result['ROC_AUC']:.4f}",
        "⌁",
        "Ranking discrimination on temporal holdout",
    )

    metric_card(
        m6,
        "Test customers",
        f"{int(result['Testing_Customers']):,}",
        "👥",
        "Number of customers in the test set",
    )

    st.write("")

    matrix_col, explanation_col = st.columns(
        [1.15, 1],
        gap="large",
    )

    with matrix_col:
        section_title(
            "Confusion matrix",
            "Actual versus predicted classes on the temporal test set",
        )

        actual = temporal_predictions_df["Churn"]
        predicted = temporal_predictions_df["Predicted_Churn"]

        cm = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1],
        )

        fig, ax = plt.subplots(
            figsize=(6.2, 4.8),
            facecolor="#121d30",
        )

        ax.set_facecolor("#121d30")

        matrix_image = ax.imshow(
            cm,
            interpolation="nearest",
            cmap="Blues",
        )

        ax.set_title(
            "Temporal test confusion matrix",
            color="#edf4ff",
            fontsize=12,
            fontweight="bold",
            pad=14,
        )

        ax.set_xlabel(
            "Predicted class",
            color="#a9bad0",
            labelpad=9,
        )

        ax.set_ylabel(
            "Actual class",
            color="#a9bad0",
            labelpad=9,
        )

        ax.set_xticks(
            [0, 1],
            ["Active", "Churned"],
            color="#c5d3e5",
        )

        ax.set_yticks(
            [0, 1],
            ["Active", "Churned"],
            color="#c5d3e5",
        )

        threshold = cm.max() / 2 if cm.size else 0

        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if cm[i, j] > threshold
                        else "#102033"
                    ),
                    fontsize=14,
                    fontweight="bold",
                )

        for spine in ax.spines.values():
            spine.set_color("#2a3d59")

        fig.colorbar(
            matrix_image,
            ax=ax,
            fraction=.046,
            pad=.04,
        )

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with explanation_col:
        section_title(
            "How to read these results",
            "Evaluation metrics for the current saved model",
        )

        info_card(
            st,
            "Integrated classifier",
            "Temporal Logistic Regression",
        )

        st.write("")

        st.markdown(
            """
            <div class="callout">
                <strong>Accuracy</strong>
                <br>
                Overall share of correct predictions.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="callout" style="margin-top:10px;">
                <strong>Precision</strong>
                <br>
                Of the customers predicted to churn,
                the share who were actually labelled churned.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="callout" style="margin-top:10px;">
                <strong>Recall</strong>
                <br>
                Of the customers actually labelled churned,
                the share identified by the model.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="callout" style="margin-top:10px;">
                <strong>ROC-AUC</strong>
                <br>
                Measures how well the model ranks churn cases
                above non-churn cases across thresholds.
            </div>
            """,
            unsafe_allow_html=True,
        )

    section_title(
        "Validation details",
        "Values loaded from the project's temporal validation results file",
    )

    st.dataframe(
        temporal_results,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Metrics describe the historical temporal holdout. "
        "They do not guarantee future business performance. "
        "This page reports the currently integrated temporal "
        "Logistic Regression model; it does not claim a Random Forest comparison."
    )

# 11. CUSTOMER ANOMALY DETECTION
# ============================================================

elif page == "Customer Anomaly Detection":

    hero(
        "CUSTOMER BEHAVIOUR INTELLIGENCE",
        "Customer Anomaly Detection",
        "Identify unusual customer purchasing patterns using "
        "unsupervised machine learning.",
        "ISOLATION FOREST",
    )

    section_title(
        "Behavioural anomaly analysis",
        "Detect unusual spending, purchasing frequency and customer activity.",
    )

    anomaly_features = [
        "Recency_Days",
        "Frequency",
        "Monetary",
        "Total_Quantity",
        "Unique_Products",
        "Average_Order_Value",
    ]

    # Prepare customer data
    anomaly_data = churn_df[
        ["Customer ID"] + anomaly_features
    ].copy()

    for column in anomaly_features:
        anomaly_data[column] = pd.to_numeric(
            anomaly_data[column], errors="coerce"
        )

    anomaly_data[anomaly_features] = (
        anomaly_data[anomaly_features]
        .replace([np.inf, -np.inf], np.nan)
    )

    anomaly_data = anomaly_data.dropna(
        subset=anomaly_features
    )

    if len(anomaly_data) < 10:
        st.warning(
            "Not enough valid customer records for anomaly detection."
        )

    else:
        control_col, info_col = st.columns([1, 2])

        with control_col:
            contamination = st.slider(
                "Anomaly sensitivity",
                min_value=0.01,
                max_value=0.15,
                value=0.05,
                step=0.01,
                help=(
                    "Controls the expected proportion of unusual "
                    "customer profiles identified."
                ),
            )

        with info_col:
            st.info(
                "Isolation Forest identifies unusual customer "
                "behaviour by isolating observations that differ "
                "from the majority of customer profiles."
            )

        # Train anomaly detection model
        anomaly_model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=42,
        )

        predictions = anomaly_model.fit_predict(
            anomaly_data[anomaly_features]
        )

        decision_scores = anomaly_model.decision_function(
            anomaly_data[anomaly_features]
        )

        anomaly_data["Anomaly Status"] = np.where(
            predictions == -1,
            "Anomaly",
            "Normal",
        )

        # Higher score means more unusual
        anomaly_data["Anomaly Score"] = -decision_scores

        anomaly_data = anomaly_data.sort_values(
            "Anomaly Score",
            ascending=False,
        )

        total_analyzed = len(anomaly_data)

        anomaly_count = int(
            (anomaly_data["Anomaly Status"] == "Anomaly").sum()
        )

        normal_count = total_analyzed - anomaly_count

        anomaly_percentage = (
            anomaly_count / total_analyzed * 100
        )

       
        # KPI cards
        k1, k2, k3 = st.columns(3)

        with k1:
            metric_card(
                k1,
                "Customers analyzed",
                f"{total_analyzed:,}",
                "users",
                "Valid customer profiles",
            )

        with k2:
            metric_card(
                k2,
                "Anomalies detected",
                f"{anomaly_count:,}",
                "alert-triangle",
                "Unusual customer profiles",
            )

        with k3:
            metric_card(
                k3,
                "Anomaly percentage",
                f"{anomaly_percentage:.1f}%",
                "activity",
                "Share of analyzed customers",
            )

        st.divider()

        # Anomaly distribution
        section_title(
            "Anomaly distribution",
            "Normal customer behaviour compared with unusual profiles.",
        )

        chart_col, summary_col = st.columns([1.3, 1])

        with chart_col:
            fig, ax = plt.subplots(figsize=(9, 5))

            colors = anomaly_data["Anomaly Status"].map({
                "Normal": "#38bdf8",
                "Anomaly": "#fb7185",
            })

            ax.scatter(
                anomaly_data["Frequency"],
                anomaly_data["Monetary"],
                c=colors,
                alpha=0.65,
                s=35,
            )

            ax.set_xlabel("Purchase Frequency")
            ax.set_ylabel("Monetary Value (£)")
            ax.set_title("Customer Spending Anomaly Analysis")

            ax.grid(alpha=0.2)

            st.pyplot(fig)
            plt.close(fig)

        with summary_col:
            st.markdown("#### Detection summary")

            st.metric("Normal customers", f"{normal_count:,}")
            st.metric("Unusual customers", f"{anomaly_count:,}")

            st.caption(
                "Anomaly scores are relative model scores, "
                "not churn probabilities."
            )

        # Customer anomaly table
        section_title(
            "Flagged customer profiles",
            "Customers ranked by unusual behavioural patterns.",
        )

        flagged_customers = anomaly_data[
            anomaly_data["Anomaly Status"] == "Anomaly"
        ]

        display_columns = [
            "Customer ID",
            "Recency_Days",
            "Frequency",
            "Monetary",
            "Total_Quantity",
            "Unique_Products",
            "Average_Order_Value",
            "Anomaly Score",
            "Anomaly Status",
        ]

        st.dataframe(
            flagged_customers[display_columns].round(3),
            use_container_width=True,
            hide_index=True,
        )

        # Download results
        csv_data = anomaly_data.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download anomaly detection report",
            data=csv_data,
            file_name="customer_anomaly_report.csv",
            mime="text/csv",
        )

        st.caption(
            "Method: Isolation Forest | "
            "Features: Six customer behavioural variables | "
            "Random state: 42"
        )
        # ============================================================

# CUSTOMER LIFETIME VALUE ANALYSIS
# ============================================================

elif page == "Customer Lifetime Value":

    hero(
        "CUSTOMER VALUE INTELLIGENCE",
        "Customer Lifetime Value",
        "Analyze historical customer revenue and identify "
        "high-value customers.",
        "CLV ANALYTICS",
    )

    section_title(
        "Customer value overview",
        "Understand how much revenue each customer has historically generated.",
    )

    clv_df = churn_df[
        ["Customer ID", "Monetary", "Frequency", "Recency_Days", "Churn"]
    ].copy()

    clv_df = clv_df.dropna()

    clv_df["Customer Value"] = clv_df["Monetary"]

    value_75 = clv_df["Customer Value"].quantile(0.75)
    value_25 = clv_df["Customer Value"].quantile(0.25)

    clv_df["Value Segment"] = np.select(
        [
            clv_df["Customer Value"] >= value_75,
            clv_df["Customer Value"] <= value_25,
        ],
        [
            "High Value",
            "Low Value",
        ],
        default="Medium Value",
    )

    total_value = clv_df["Customer Value"].sum()
    average_value = clv_df["Customer Value"].mean()

    high_value_count = (
        clv_df["Value Segment"] == "High Value"
    ).sum()

    high_value_churned = (
        (clv_df["Value Segment"] == "High Value")
        & (clv_df["Churn"] == 1)
    ).sum()  
    st.divider()

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        metric_card(
            k1,
            "Total Historical Value",
            f"£{total_value:,.0f}",
            "£",
            "Combined customer revenue",
        )

    with k2:
        metric_card(
            k2,
            "Average Customer Value",
            f"£{average_value:,.2f}",
            "users",
            "Average historical revenue",
        )

    with k3:
        metric_card(
            k3,
            "High-Value Customers",
            f"{high_value_count:,}",
            "star",
            "Top customer value quartile",
        )

    with k4:
        metric_card(
            k4,
            "High-Value Churned",
            f"{high_value_churned:,}",
            "alert-triangle",
            "High-value customers classified as churned",
        )

    st.divider()

    # Customer value segment distribution
    section_title(
        "Customer value segmentation",
        "Distribution of customers across historical value groups.",
    )

    segment_col, revenue_col = st.columns(2, gap="large")

    segment_summary = (
        clv_df.groupby("Value Segment")
        .agg(
            Customers=("Customer ID", "count"),
            Revenue=("Customer Value", "sum"),
        )
        .reindex(["High Value", "Medium Value", "Low Value"])
        .fillna(0)
    )

    with segment_col:
        fig, ax = plt.subplots(figsize=(7, 5))

        ax.pie(
            segment_summary["Customers"],
            labels=segment_summary.index,
            autopct="%1.1f%%",
            startangle=90,
        )

        ax.set_title("Customer Value Distribution")
        st.pyplot(fig)
        plt.close(fig)

    with revenue_col:
        fig, ax = plt.subplots(figsize=(7, 5))

        segment_summary["Revenue"].plot(
            kind="bar",
            ax=ax,
        )

        ax.set_title("Revenue Contribution by Segment")
        ax.set_xlabel("Customer Segment")
        ax.set_ylabel("Historical Revenue (£)")
        ax.tick_params(axis="x", rotation=0)

        st.pyplot(fig)
        plt.close(fig)

    # High-value churned customers
    st.divider()

    section_title(
        "High-value customers at risk",
        "Historically valuable customers classified as churned.",
    )

    high_value_risk = clv_df[
        (clv_df["Value Segment"] == "High Value")
        & (clv_df["Churn"] == 1)
    ].sort_values("Customer Value", ascending=False)

    st.dataframe(
        high_value_risk[
            [
                "Customer ID",
                "Customer Value",
                "Frequency",
                "Recency_Days",
                "Value Segment",
                "Churn",
            ]
        ].round(2),
        use_container_width=True,
        hide_index=True,
    )

    # Download CLV report
    clv_csv = clv_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Customer Lifetime Value Report",
        data=clv_csv,
        file_name="customer_lifetime_value_report.csv",
        mime="text/csv",
    )

# ============================================================

# 13. SHAP EXPLAINABILITY
# ============================================================

elif page == "SHAP Explainability":

    hero(
        "MODEL INTELLIGENCE / EXPLAINABLE AI",
        "Understand why customers may churn",
        "Explore global feature importance and individual customer "
        "explanations generated using SHAP.",
        "SHAP EXPLANATIONS",
    )

    st.markdown(
        """
        <div class="callout">
            <strong>What is SHAP?</strong>
            <br>
            SHAP (SHapley Additive exPlanations) helps explain
            how individual input features influence a model's
            prediction. It shows which features push a prediction
            towards or away from the churn class.
        </div>
        """,
        unsafe_allow_html=True,
    )

    shap_csv_path = REPORT_DIR / "shap_customer_contributions.csv"

    feature_importance_path = (
        FIGURE_DIR / "shap_feature_importance.png"
    )

    summary_plot_path = (
        FIGURE_DIR / "shap_summary_plot.png"
    )

    customer_explanation_path = (
        FIGURE_DIR / "shap_customer_explanation.png"
    )

    shap_feature_columns = [
        "Recency_Days",
        "Frequency",
        "Monetary",
        "Total_Quantity",
        "Unique_Products",
        "Average_Order_Value",
        "Log_Frequency",
        "Log_Monetary",
        "Log_Total_Quantity",
        "Log_Unique_Products",
        "Log_Average_Order_Value",
    ]

    required_shap_files = [
        shap_csv_path,
        feature_importance_path,
        summary_plot_path,
        customer_explanation_path,
    ]

    missing_shap_files = [
        path.name
        for path in required_shap_files
        if not path.exists()
    ]

    if missing_shap_files:
        st.error(
            "Some SHAP output files are missing. "
            "Please check the SHAP generation script."
        )

        for filename in missing_shap_files:
            st.write(f"- {filename}")

        st.stop()

    try:
        shap_df = pd.read_csv(shap_csv_path)

    except Exception as error:
        st.error(f"Could not read the SHAP contributions CSV: {error}")
        st.stop()

    required_columns = [
        "Customer_ID",
        "Predicted_Churn_Probability",
    ] + shap_feature_columns

    missing_columns = [
        column
        for column in required_columns
        if column not in shap_df.columns
    ]

    if missing_columns:
        st.error(
            "The SHAP CSV does not contain all expected columns."
        )

        st.write("Missing columns:")

        for column in missing_columns:
            st.write(f"- {column}")

        st.stop()

    if shap_df.empty:
        st.warning("The SHAP contributions CSV contains no customer records.")
        st.stop()

    # Ensure feature contribution columns are numeric.
    for column in shap_feature_columns + [
        "Predicted_Churn_Probability"
    ]:
        shap_df[column] = pd.to_numeric(
            shap_df[column],
            errors="coerce",
        )

    shap_df = shap_df.dropna(
        subset=["Customer_ID", "Predicted_Churn_Probability"]
        + shap_feature_columns
    ).copy()

    if shap_df.empty:
        st.warning(
            "No valid customer contribution records were found in the SHAP CSV."
        )
        st.stop()

    shap_df["Customer_ID"] = shap_df["Customer_ID"].astype(str)

    # --------------------------------------------------------
    # SHAP SUMMARY METRICS
    # --------------------------------------------------------

    section_title(
        "SHAP analysis overview",
        "Summary of the customers included in the SHAP explanation sample",
    )

    shap_metric_1, shap_metric_2, shap_metric_3 = st.columns(3)

    metric_card(
        shap_metric_1,
        "Customers explained",
        f"{len(shap_df):,}",
        "👥",
        "Customer records included in the SHAP sample",
    )

    metric_card(
        shap_metric_2,
        "Features analysed",
        f"{len(shap_feature_columns)}",
        "▦",
        "Behavioural features used by the model",
    )

    metric_card(
        shap_metric_3,
        "Average predicted churn probability",
        f"{shap_df['Predicted_Churn_Probability'].mean() * 100:.2f}%",
        "◎",
        "Average probability across explained customers",
    )

    st.write("")

    # --------------------------------------------------------
    # GLOBAL FEATURE IMPORTANCE
    # --------------------------------------------------------

    section_title(
        "1. Global SHAP feature importance",
        "Shows which features have the greatest overall influence "
        "on the model across the explained customer sample.",
    )

    st.image(
        str(feature_importance_path),
        use_container_width=True,
        caption="SHAP global feature importance",
    )

    st.markdown(
        """
        <div class="callout">
            <strong>How to interpret this chart:</strong>
            Features with higher SHAP importance have a greater
            overall influence on the model's predictions across
            the customers being explained. Importance indicates
            influence, not whether a feature always increases
            or decreases churn.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # --------------------------------------------------------
    # SHAP SUMMARY PLOT
    # --------------------------------------------------------

    section_title(
        "2. SHAP summary plot",
        "Shows how feature values influence predictions across "
        "the explained customer sample.",
    )

    st.image(
        str(summary_plot_path),
        use_container_width=True,
        caption="SHAP summary plot for the explained customer sample",
    )

    st.markdown(
        """
        <div class="callout">
            <strong>How to interpret this chart:</strong>
            Each point represents a feature value for a customer.
            SHAP values to the right indicate a contribution towards
            the churn class, while values to the left indicate a
            contribution away from the churn class. The colour
            represents the feature value.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # --------------------------------------------------------
    # INDIVIDUAL CUSTOMER SHAP EXPLANATION
    # --------------------------------------------------------

    section_title(
        "3. Individual customer explanation",
        "Select a customer to inspect the contribution of each "
        "feature to their model prediction.",
    )

    selected_shap_customer = st.selectbox(
        "Select customer ID",
        shap_df["Customer_ID"].tolist(),
        key="shap_customer_selector",
    )

    selected_customer_shap = shap_df[
        shap_df["Customer_ID"] == selected_shap_customer
    ].iloc[0]

    selected_probability = float(
        selected_customer_shap["Predicted_Churn_Probability"]
    )

    probability_col, risk_col = st.columns(2, gap="large")

    with probability_col:
        st.metric(
            "Predicted churn probability",
            f"{selected_probability * 100:.2f}%",
        )

    with risk_col:
        if selected_probability >= 0.70:
            st.metric("Illustrative risk category", "High risk")
        elif selected_probability >= 0.40:
            st.metric("Illustrative risk category", "Medium risk")
        else:
            st.metric("Illustrative risk category", "Low risk")

    st.caption(
        f"SHAP explanation for customer ID: {selected_shap_customer}"
    )

    # Read the selected customer's feature contribution values.
    customer_contributions = pd.DataFrame({
        "Feature": shap_feature_columns,
        "SHAP Value": [
            float(selected_customer_shap[column])
            for column in shap_feature_columns
        ],
    })

    customer_contributions["Absolute SHAP Value"] = (
        customer_contributions["SHAP Value"].abs()
    )

    customer_contributions = customer_contributions.sort_values(
        "Absolute SHAP Value",
        ascending=True,
    )

    # Positive contributions push towards churn.
    # Negative contributions push away from churn.
    contribution_colors = [
        "#fb7185" if value > 0 else "#38bdf8"
        for value in customer_contributions["SHAP Value"]
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6),
        facecolor="#121d30",
    )

    ax.set_facecolor("#121d30")

    bars = ax.barh(
        customer_contributions["Feature"].str.replace(
            "_", " ", regex=False
        ),
        customer_contributions["SHAP Value"],
        color=contribution_colors,
        height=.65,
    )

    ax.axvline(
        0,
        color="#edf4ff",
        linewidth=1,
        alpha=.8,
    )

    ax.set_title(
        f"SHAP contributions for customer {selected_shap_customer}",
        color="#edf4ff",
        fontsize=13,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(
        "SHAP value",
        color="#a9bad0",
    )

    ax.tick_params(
        axis="x",
        colors="#a9bad0",
        labelsize=9,
    )

    ax.tick_params(
        axis="y",
        colors="#c5d3e5",
        labelsize=9,
    )

    for spine in ax.spines.values():
        spine.set_color("#2a3d59")

    ax.grid(
        axis="x",
        color="#2a3d59",
        alpha=.65,
        linewidth=.7,
    )

    ax.set_axisbelow(True)

    for bar, value in zip(
        bars,
        customer_contributions["SHAP Value"],
    ):
        if value >= 0:
            ax.text(
                value,
                bar.get_y() + bar.get_height() / 2,
                f"  {value:.3f}",
                va="center",
                ha="left",
                color="#edf4ff",
                fontsize=8,
            )
        else:
            ax.text(
                value,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.3f}  ",
                va="center",
                ha="right",
                color="#edf4ff",
                fontsize=8,
            )

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)

    st.markdown(
        """
        <div class="callout">
            <strong>Contribution colours:</strong>
            <br>
            <span style="color:#fb7185;">■ Pink</span>
            &nbsp; Positive SHAP value — pushes the model output
            towards churn.
            <br>
            <span style="color:#38bdf8;">■ Blue</span>
            &nbsp; Negative SHAP value — pushes the model output
            away from churn.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    with st.expander("View selected customer's SHAP values"):
        display_shap_values = customer_contributions[
            ["Feature", "SHAP Value"]
        ].copy()

        display_shap_values["SHAP Value"] = (
            display_shap_values["SHAP Value"].map(
                lambda value: f"{value:+.6f}"
            )
        )

        st.dataframe(
            display_shap_values.sort_values(
                "Feature"
            ),
            use_container_width=True,
            hide_index=True,
        )

    # --------------------------------------------------------
    # SAVED WATERFALL EXPLANATION
    # --------------------------------------------------------

    st.write("")

    section_title(
        "4. Example SHAP waterfall explanation",
        "A saved example showing how individual feature contributions "
        "combine for one customer.",
    )

    with st.expander("View saved SHAP waterfall plot"):

        st.image(
            str(customer_explanation_path),
            use_container_width=True,
            caption=(
                "Saved waterfall explanation for the first customer "
                "in the original SHAP sample. This is a static example, "
                "not the currently selected customer."
            ),
        )

        st.caption(
            "The individual customer bar chart above changes when "
            "you select a different customer. This saved waterfall "
            "image remains the original first-customer example."
        )

    # --------------------------------------------------------
    # SHAP EXPLANATION SUMMARY
    # --------------------------------------------------------

    st.write("")

    st.markdown(
        """
        <div class="callout">
            <strong>Important interpretation note:</strong>
            SHAP explains how the trained model uses the input
            features to produce predictions. These explanations
            describe model behaviour and feature contributions.
            They do not prove that a feature causes a customer
            to churn. Predicted probabilities are not guarantees
            of future customer behaviour.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# CUSTOMER HEALTH SCORE
# ============================================================
elif page == "Customer Health Score":

    hero(
        "CUSTOMER INTELLIGENCE",
        "Customer Health Score",
        "Measure customer engagement and identify customers "
        "who need retention attention.",
        "HEALTH MONITORING",
    )

    section_title(
        "Customer health overview",
        "A transparent score from 0 to 100 based on purchase "
        "behaviour and predicted churn probability.",
    )

    health_df = churn_df[
    [
        "Customer ID",
        "Recency_Days",
        "Frequency",
        "Monetary",
        "Total_Quantity",
        "Unique_Products",
        "Average_Order_Value",
        "Churn",
    ]
].copy()

    health_df = health_df.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    # Normalize customer behaviour to a 0-100 scale.
    recency_score = (
        100 - health_df["Recency_Days"].rank(pct=True) * 100
    )

    frequency_score = (
        health_df["Frequency"].rank(pct=True) * 100
    )

    monetary_score = (
        health_df["Monetary"].rank(pct=True) * 100
    )

    # Use the existing trained churn model.
    health_features = prepare_customer_features(health_df)

    churn_probabilities = model.predict_proba(
        health_features
    )[:, 1] * 100

    health_df["Churn Probability"] = churn_probabilities

    # Weighted customer health score.
    health_df["Health Score"] = (
        recency_score * 0.30
        + frequency_score * 0.25
        + monetary_score * 0.20
        + (100 - health_df["Churn Probability"]) * 0.25
    ).round(1)

    health_df["Health Status"] = np.select(
        [
            health_df["Health Score"] >= 75,
            health_df["Health Score"] >= 40,
        ],
        [
            "Healthy",
            "Needs Attention",
        ],
        default="At Risk",
    )

    total_customers = len(health_df)

    healthy_count = (
        health_df["Health Status"] == "Healthy"
    ).sum()

    attention_count = (
        health_df["Health Status"] == "Needs Attention"
    ).sum()

    risk_count = (
        health_df["Health Status"] == "At Risk"
    ).sum()

    average_health = health_df["Health Score"].mean()

    # KPI cards
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        metric_card(
            k1, "Average Health Score",
            f"{average_health:.1f}/100",
            "heart", "Overall customer health"
        )

    with k2:
        metric_card(
            k2, "Healthy Customers",
            f"{healthy_count:,}",
            "check-circle", "Score 75-100"
        )

    with k3:
        metric_card(
            k3, "Needs Attention",
            f"{attention_count:,}",
            "alert-circle", "Score 40-74"
        )

    with k4:
        metric_card(
            k4, "At Risk Customers",
            f"{risk_count:,}",
            "alert-triangle", "Score below 40"
        )

    st.divider()

    section_title(
        "Customer health distribution",
        "Number of customers in each health category.",
    )

    health_summary = (
        health_df["Health Status"]
        .value_counts()
        .reindex(
            ["Healthy", "Needs Attention", "At Risk"],
            fill_value=0,
        )
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    health_summary.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title("Customer Health Distribution")
    ax.set_xlabel("Health Status")
    ax.set_ylabel("Number of Customers")
    ax.tick_params(axis="x", rotation=0)

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    section_title(
        "Customer health details",
        "Search, filter and inspect individual customer scores.",
    )

    status_filter = st.selectbox(
        "Filter by health status",
        ["All", "Healthy", "Needs Attention", "At Risk"],
        key="health_status_filter",
    )

    if status_filter == "All":
        filtered_health = health_df.copy()
    else:
        filtered_health = health_df[
            health_df["Health Status"] == status_filter
        ]

    filtered_health = filtered_health.sort_values(
        "Health Score",
        ascending=True,
    )

    st.dataframe(
        filtered_health[
            [
                "Customer ID",
                "Health Score",
                "Health Status",
                "Recency_Days",
                "Frequency",
                "Monetary",
                "Churn Probability",
            ]
        ].round(2),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download Customer Health Report",
        data=health_df.to_csv(index=False).encode("utf-8"),
        file_name="customer_health_report.csv",
        mime="text/csv",
    )

    st.info(
        "Health Score formula: Recency 30%, Frequency 25%, "
        "Monetary 20%, and inverse predicted churn probability 25%. "
        "Higher scores indicate healthier customers. "
        "This is a project-defined analytical score, not "
        "a clinically validated measure."
    )


# ============================================================

# CHURN WHAT-IF SIMULATOR
# ============================================================
elif page == "Churn What-if Simulator":

    hero(
        "PREDICTIVE INTELLIGENCE",
        "Churn What-if Simulator",
        "Explore how changes in customer behaviour may affect "
        "predicted churn probability.",
        "SCENARIO ANALYSIS",
    )

    # Customer selection
    section_title(
        "Select a customer",
        "Choose a customer from the temporal test dataset.",
    )

    available_customers = sorted(
        temporal_test_df["Customer ID"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )

    selected_customer = st.selectbox(
        "Customer ID",
        available_customers,
        key="whatif_customer",
    )

    customer_row = temporal_test_df[
        temporal_test_df["Customer ID"].astype(int)
        == int(selected_customer)
    ].iloc[[0]].copy()

    # Original customer values
    defaults = {
        "recency": int(customer_row["Recency_Days"].iloc[0]),
        "frequency": int(customer_row["Frequency"].iloc[0]),
        "monetary": float(customer_row["Monetary"].iloc[0]),
        "quantity": int(customer_row["Total_Quantity"].iloc[0]),
        "products": int(customer_row["Unique_Products"].iloc[0]),
        "average_order": float(
            customer_row["Average_Order_Value"].iloc[0]
        ),
    }

    # Customer-specific widget keys prevent values carrying
    # over when the user selects a different customer.
    widget_keys = {
        name: f"whatif_{name}_{int(selected_customer)}"
        for name in defaults
    }

    # Reset callback runs before the widgets are recreated.
    def reset_whatif_inputs(customer_id, original_values):
        for name, value in original_values.items():
            key = f"whatif_{name}_{int(customer_id)}"
            st.session_state[key] = value

    st.button(
        "Reset to Original Values",
        on_click=reset_whatif_inputs,
        args=(selected_customer, defaults),
        key=f"whatif_reset_{int(selected_customer)}",
    )

    section_title(
        "Adjust customer behaviour",
        "Change the values and click Run Simulation to "
        "calculate the updated churn probability.",
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        recency = st.number_input(
            "Recency (days)",
            min_value=0,
            value=defaults["recency"],
            step=1,
            key=widget_keys["recency"],
        )

        frequency = st.number_input(
            "Frequency",
            min_value=0,
            value=defaults["frequency"],
            step=1,
            key=widget_keys["frequency"],
        )

        monetary = st.number_input(
            "Monetary value (£)",
            min_value=0.0,
            value=defaults["monetary"],
            step=10.0,
            key=widget_keys["monetary"],
        )

    with col2:
        quantity = st.number_input(
            "Total quantity",
            min_value=0,
            value=defaults["quantity"],
            step=1,
            key=widget_keys["quantity"],
        )

        products = st.number_input(
            "Unique products",
            min_value=0,
            value=defaults["products"],
            step=1,
            key=widget_keys["products"],
        )

        average_order = st.number_input(
            "Average order value (£)",
            min_value=0.0,
            value=defaults["average_order"],
            step=10.0,
            key=widget_keys["average_order"],
        )

    # Original prediction
    original_features = prepare_customer_features(customer_row)

    original_probability = float(
        model.predict_proba(original_features)[0][1]
    )

    original_prediction = int(
        model.predict(original_features)[0]
    )

    # Explicit simulation button
    if st.button(
        "Run Simulation",
        type="primary",
        use_container_width=True,
        key=f"whatif_run_{int(selected_customer)}",
    ):

        try:
            simulated_customer = customer_row.copy()

            simulated_customer["Recency_Days"] = recency
            simulated_customer["Frequency"] = frequency
            simulated_customer["Monetary"] = monetary
            simulated_customer["Total_Quantity"] = quantity
            simulated_customer["Unique_Products"] = products
            simulated_customer["Average_Order_Value"] = average_order

            simulated_features = prepare_customer_features(
                simulated_customer
            )

            simulated_probability = float(
                model.predict_proba(simulated_features)[0][1]
            )

            simulated_prediction = int(
                model.predict(simulated_features)[0]
            )

            st.session_state["whatif_result"] = {
                "customer_id": int(selected_customer),
                "original_probability": original_probability,
                "simulated_probability": simulated_probability,
                "original_prediction": original_prediction,
                "simulated_prediction": simulated_prediction,
            }

        except Exception as error:
            st.error(f"Simulation failed: {error}")

    # Display results only for the selected customer.
    result = st.session_state.get("whatif_result")

    if result and result["customer_id"] == int(selected_customer):

        original_probability = result["original_probability"]
        simulated_probability = result["simulated_probability"]

        difference = (
            simulated_probability - original_probability
        ) * 100

        st.divider()

        section_title(
            "Scenario comparison",
            "Original versus simulated prediction from the "
            "same trained Logistic Regression model.",
        )

        result1, result2, result3 = st.columns(3)

        with result1:
            metric_card(
                result1,
                "Original Churn Risk",
                f"{original_probability * 100:.4f}%",
                "activity",
                "Original customer behaviour",
            )

        with result2:
            metric_card(
                result2,
                "Simulated Churn Risk",
                f"{simulated_probability * 100:.4f}%",
                "sliders",
                "Adjusted customer behaviour",
            )

        with result3:
            metric_card(
                result3,
                "Risk Change",
                f"{difference:+.4f} pp",
                "trending-up",
                "Percentage-point change",
            )

        if difference < -0.0001:
            st.success(
                "The simulated scenario reduces predicted churn risk."
            )
        elif difference > 0.0001:
            st.warning(
                "The simulated scenario increases predicted churn risk."
            )
        else:
            st.info(
                "The model produced almost no change in predicted "
                "churn probability for this scenario."
            )

        comparison_df = pd.DataFrame({
            "Scenario": ["Original", "Simulated"],
            "Churn Probability (%)": [
                original_probability * 100,
                simulated_probability * 100,
            ],
        })

        fig, ax = plt.subplots(figsize=(8, 4))

        comparison_df.set_index("Scenario").plot(
            kind="bar",
            ax=ax,
            legend=False,
        )

        ax.set_title("Original vs Simulated Churn Probability")
        ax.set_ylabel("Churn Probability (%)")
        ax.set_xlabel("Scenario")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=0)

        st.pyplot(fig)
        plt.close(fig)

        st.write(
            "**Original classification:**",
            "Churned" if result["original_prediction"] == 1
            else "Active",
        )

        st.write(
            "**Simulated classification:**",
            "Churned" if result["simulated_prediction"] == 1
            else "Active",
        )

    else:
        st.info(
            "Adjust the customer values and click Run Simulation "
            "to compare the predictions."
        )

    st.info(
        "The simulator uses the existing trained Logistic Regression "
        "model. It evaluates hypothetical customer feature values "
        "without retraining the model. Results show model predictions, "
        "not guaranteed real-world outcomes."
    )

# ============================================================

# PDF REPORTS
# ============================================================
elif page == "PDF Reports":

    hero(
        "REPORTING / EXPORTS",
        "PDF Reports",
        "Generate downloadable customer churn analytics reports.",
        "REPORT GENERATION",
    )

    section_title(
        "Customer churn report",
        "Generate a PDF summary using the processed customer dataset.",
    )

    total_customers = len(churn_df)
    churned_customers = int((churn_df["Churn"] == 1).sum())
    active_customers = int((churn_df["Churn"] == 0).sum())

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            col1,
            "Total Customers",
            f"{total_customers:,}",
            "users",
            "Customer profiles analyzed",
        )

    with col2:
        metric_card(
            col2,
            "Active Customers",
            f"{active_customers:,}",
            "users",
            "Historically active",
        )

    with col3:
        metric_card(
            col3,
            "Churned Customers",
            f"{churned_customers:,}",
            "alert-circle",
            "Historically classified as churned",
        )

    st.divider()

    st.markdown(
        "Click below to generate and download your PDF report."
    )

    if st.button(
        "Generate PDF Report",
        type="primary",
        use_container_width=True,
    ):
        try:
            pdf_bytes = generate_churn_pdf_report(churn_df)

            st.download_button(
                "Download ChurnGuard AI PDF Report",
                data=pdf_bytes,
                file_name="ChurnGuard_AI_Customer_Report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

            st.success("Your PDF report has been generated successfully!")

        except Exception as error:
            st.error(f"PDF generation failed: {error}")
            
# ============================================================

elif page == "Revenue at Risk":

    hero(
        "BUSINESS INTELLIGENCE / REVENUE PROTECTION",
        "Revenue at Risk Analysis",
        "Identify customers whose spending is associated with predicted churn risk.",
        "REVENUE ANALYSIS",
    )

    section_title(
        "Revenue risk overview",
        "Risk-weighted historical customer spending",
    )

    c1, c2, c3, c4 = st.columns(4, gap="medium")

    metric_card(
        c1,
        "Revenue at risk",
        f"£{total_revenue_at_risk:,.2f}",
        "£",
        "Probability-weighted historical spending",
    )

    metric_card(
        c2,
        "High-risk customers",
        f"{high_risk_count:,}",
        "⚠",
        "Churn probability ≥ 70%",
    )

    metric_card(
        c3,
        "Average churn probability",
        f"{average_churn_probability:.2f}%",
        "↗",
        "Average predicted churn probability",
    )

    metric_card(
        c4,
        "Customers analysed",
        f"{len(risk_df):,}",
        "👥",
        "Customers with available predictions",
    )

    st.write("")

    section_title(
        "Revenue risk by customer category",
        "Compare customer spending across risk categories",
    )

    category_summary = (
        risk_df.groupby("Risk_Category")
        .agg(
            Customer_Count=("Customer ID", "count"),
            Historical_Revenue=("Monetary", "sum"),
            Revenue_At_Risk=("Revenue_At_Risk", "sum"),
        )
        .reindex(["High Risk", "Medium Risk", "Low Risk"])
        .fillna(0)
        .reset_index()
    )

    chart_col, table_col = st.columns([1.2, 1])

    with chart_col:
        st.markdown("#### Revenue at risk distribution")
        st.bar_chart(
            category_summary.set_index("Risk_Category")[
                "Revenue_At_Risk"
            ]
        )

    with table_col:
        st.markdown("#### Category breakdown")
        st.dataframe(
            category_summary.style.format({
                "Customer_Count": "{:,.0f}",
                "Historical_Revenue": "£{:,.2f}",
                "Revenue_At_Risk": "£{:,.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.write("")

    section_title(
        "High-risk customer list",
        "Prioritize customers with high churn probability",
    )

    display_columns = [
        "Customer ID",
        "Monetary",
        "Churn_Probability",
        "Revenue_At_Risk",
        "Risk_Category",
    ]

    display_df = risk_df.sort_values(
        "Churn_Probability",
        ascending=False,
    ).copy()

    display_df["Churn_Probability"] *= 100

    st.dataframe(
        display_df[display_columns].style.format({
            "Monetary": "£{:,.2f}",
            "Churn_Probability": "{:.2f}%",
            "Revenue_At_Risk": "£{:,.2f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    section_title(
        "Download revenue risk report",
        "Export your customer-level analysis",
    )

    csv_data = risk_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Revenue at Risk Report",
        data=csv_data,
        file_name="revenue_at_risk_report.csv",
        mime="text/csv",
        use_container_width=True,
    )

    # ============================================================
# 12. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer-note">
        CHURNGUARD AI · Customer Intelligence & Retention Platform
        · Historical analytics and model-assisted risk scoring
    </div>
    """,
    unsafe_allow_html=True,
)
