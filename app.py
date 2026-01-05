import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# ------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------
st.set_page_config(
    page_title="Engagement Level Predictor",
    layout="wide"
)

# ------------------------------------------------
# LOAD MODEL & DATA
# ------------------------------------------------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

df = pd.read_csv("Social Media Engagement Dataset.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

df["engagement"] = (
    df["likes_count"] +
    df["shares_count"] +
    df["comments_count"]
)

df["hour"] = df["timestamp"].dt.hour
df["day"] = df["timestamp"].dt.dayofweek

df["hashtag_count"] = df["hashtags"].fillna("").apply(lambda x: len(x.split()))

# ------------------------------------------------
# SESSION STATE (FOR RESET)
# ------------------------------------------------
def reset_inputs():
    st.session_state.platform = "instagram"
    st.session_state.campaign_phase = "launch"
    st.session_state.sentiment_score = 0.0
    st.session_state.toxicity_score = 0.1
    st.session_state.hashtag_count = 3
    st.session_state.impressions = 1000
    st.session_state.user_past_sentiment_avg = 0.2
    st.session_state.user_engagement_growth = 0.1
    st.session_state.hour = 12
    st.session_state.day = 2

# ------------------------------------------------
# TITLE
# ------------------------------------------------
st.title("📊 Social Media Engagement Level Predictor")
st.markdown("Predict **Low / Medium / High Engagement** and visualize how your post compares with historical data.")
st.markdown("---")

# ------------------------------------------------
# SIDEBAR INPUTS
# ------------------------------------------------
st.sidebar.header("🧾 Post Input")

platform = st.sidebar.selectbox(
    "Platform",
    ["instagram", "twitter", "facebook", "linkedin"],
    key="platform"
)

campaign_phase = st.sidebar.selectbox(
    "Campaign Phase",
    ["pre-launch", "launch", "post-launch"],
    key="campaign_phase"
)

sentiment_score = st.sidebar.slider(
    "Sentiment Score", -1.0, 1.0, 0.0, key="sentiment_score"
)

toxicity_score = st.sidebar.slider(
    "Toxicity Score", 0.0, 1.0, 0.1, key="toxicity_score"
)

hashtag_count = st.sidebar.number_input(
    "Hashtag Count", 0, 30, 3, key="hashtag_count"
)

impressions = st.sidebar.number_input(
    "Impressions", min_value=0, value=1000, key="impressions"
)

user_past_sentiment_avg = st.sidebar.slider(
    "User Past Sentiment Avg", -1.0, 1.0, 0.2, key="user_past_sentiment_avg"
)

user_engagement_growth = st.sidebar.slider(
    "User Engagement Growth", -1.0, 2.0, 0.1, key="user_engagement_growth"
)

hour = st.sidebar.slider("Posting Hour", 0, 23, 12, key="hour")
day = st.sidebar.slider("Day of Week (0=Mon)", 0, 6, 2, key="day")

# ------------------------------------------------
# RESET BUTTON
# ------------------------------------------------
st.sidebar.button("🔄 Reset Inputs", on_click=reset_inputs)

# ------------------------------------------------
# INPUT DATAFRAME
# ------------------------------------------------
input_df = pd.DataFrame({
    "platform": [platform],
    "campaign_phase": [campaign_phase],
    "sentiment_score": [sentiment_score],
    "toxicity_score": [toxicity_score],
    "hashtag_count": [hashtag_count],
    "impressions": [impressions],
    "user_past_sentiment_avg": [user_past_sentiment_avg],
    "user_engagement_growth": [user_engagement_growth],
    "hour": [hour],
    "day": [day]
})

# ------------------------------------------------
# TABS
# ------------------------------------------------
tab1, tab2 = st.tabs(["🔮 Prediction", "📊 Visual Comparison"])

# =================================================
# TAB 1 – PREDICTION
# =================================================
with tab1:
    st.subheader("Prediction Result")

    st.dataframe(input_df, use_container_width=True)

    if st.button("🚀 Predict Engagement"):
        prediction = model.predict(input_df)[0]

        if prediction == "High":
            st.success("🔥 **High Engagement Expected**")
        elif prediction == "Medium":
            st.warning("⚖️ **Medium Engagement Expected**")
        else:
            st.error("⬇️ **Low Engagement Expected**")

# =================================================
# TAB 2 – VISUALIZATIONS (DYNAMIC)
# =================================================
with tab2:
    st.subheader("Your Input vs Historical Data")

    # -----------------------------
    # 1. Engagement Distribution
    # -----------------------------
    st.markdown("### Engagement Distribution")

    fig, ax = plt.subplots()
    ax.hist(df["engagement"], bins=30, alpha=0.7)
    ax.axvline(impressions * 0.05, color="red", linestyle="--", label="Your Approx. Engagement")
    ax.set_xlabel("Engagement")
    ax.set_ylabel("Frequency")
    ax.legend()
    st.pyplot(fig)

    # -----------------------------
    # 2. Engagement vs Sentiment
    # -----------------------------
    st.markdown("### Engagement vs Sentiment")

    fig, ax = plt.subplots()
    ax.scatter(df["sentiment_score"], df["engagement"], alpha=0.3, label="Historical")
    ax.scatter(sentiment_score, impressions * 0.05, color="red", s=120, label="Your Input")
    ax.set_xlabel("Sentiment Score")
    ax.set_ylabel("Engagement")
    ax.legend()
    st.pyplot(fig)

    # -----------------------------
    # 3. Avg Engagement by Platform
    # -----------------------------
    st.markdown("### Average Engagement by Platform")

    platform_avg = df.groupby("platform")["engagement"].mean()

    fig, ax = plt.subplots()
    platform_avg.plot(kind="bar", ax=ax)
    ax.set_ylabel("Avg Engagement")
    ax.set_title("Platform Comparison")

    if platform in platform_avg.index:
        ax.bar(platform, platform_avg[platform], color="red")

    st.pyplot(fig)

# ------------------------------------------------
# FOOTER
# ------------------------------------------------
st.markdown("---")
st.caption("End-to-End Data Science Project | Streamlit Interactive Dashboard")
