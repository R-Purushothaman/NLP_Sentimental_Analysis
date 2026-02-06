import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import pickle

st.set_page_config(page_title="AI Echo – Sentiment Analysis", layout="wide")

# SIDEBAR NAVIGATION

st.sidebar.title("🔍 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🔮 Sentiment Prediction", "📊 EDA Dashboard"]
)

# 🔮 SENTIMENT PREDICTION PAGE

if page == "🔮 Sentiment Prediction":
    
    @st.cache_resource
    def load_model():
        with open("Sentimental.pkl", "rb") as f:
            model = pickle.load(f)
        with open("vectorize.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        return vectorizer,model

    vectorizer,model = load_model()

    st.title("💬 Sentiment Analysis Chatbot")
    st.write("Type a review and get sentiment prediction")

    user_input = st.text_input("You:", placeholder="Enter your review here...")

    if user_input:
        user_vector = vectorizer.transform([user_input])
        prediction = model.predict(user_vector)[0]

        if prediction == "Positive":
            st.success("😊 Sentiment: Positive")
        elif prediction == "Negative":
            st.error("😠 Sentiment: Negative")
        else:
            st.info("😐 Sentiment: Neutral")

# 📊 EDA DASHBOARD PAGE

if page == "📊 EDA Dashboard":

    st.title("📊 AI Echo: Sentiment Analysis - EDA Dashboard")

    @st.cache_data
    def load_data():
        return pd.read_csv("chatgpt_Review_data.csv")

    df = load_data()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["review_length"] = df["review"].astype(str).apply(len)

    # 1️⃣ Overall Sentiment Distribution

    st.subheader("1️⃣ Overall Sentiment Distribution")

    sentiment_counts = df["sentiment"].value_counts()

    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, ax=ax)
    ax.tick_params(labelsize=8)
    ax.title.set_size(10)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
    st.pyplot(fig, clear_figure=True)

    # 2️⃣ Sentiment Variation by Rating

    st.subheader("2️⃣ Sentiment Variation by Rating")

    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    sns.countplot(data=df, x="rating", hue="sentiment", ax=ax)
    ax.tick_params(labelsize=8)
    ax.title.set_size(10)
    ax.legend(fontsize=7, title_fontsize=8)
    st.pyplot(fig, clear_figure=True)

    # 3️⃣ Keywords by Sentiment (WordClouds)

    st.subheader("3️⃣ Keywords by Sentiment")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 😊 Positive")
        text = " ".join(df[df["sentiment"] == "Positive"]["review"].astype(str))
        wc = WordCloud(background_color="white").generate(text)
        st.image(wc.to_array())

    with col2:
        st.markdown("### 😐 Neutral")
        text = " ".join(df[df["sentiment"] == "Neutral"]["review"].astype(str))
        wc = WordCloud(background_color="white").generate(text)
        st.image(wc.to_array())

    with col3:
        st.markdown("### 😠 Negative")
        text = " ".join(df[df["sentiment"] == "Negative"]["review"].astype(str))
        wc = WordCloud(background_color="white").generate(text)
        st.image(wc.to_array())

    # 4️⃣ Sentiment Trend Over Time

    st.subheader("4️⃣ Sentiment Trend Over Time")

    df_time = df.dropna(subset=["date"])
    df_time["month"] = df_time["date"].dt.to_period("M")
    trend = df_time.groupby(["month", "sentiment"]).size().unstack().fillna(0)

    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    trend.plot(ax=ax)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, title_fontsize=8)
    st.pyplot(fig, clear_figure=True)

    # 5️⃣ Sentiment by Verified Purchase

    st.subheader("5️⃣ Sentiment by Verified Purchase")

    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    sns.countplot(data=df, x="verified_purchase", hue="sentiment", ax=ax)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, title_fontsize=8)
    st.pyplot(fig, clear_figure=True)
    
    # 6️⃣ Review Length vs Sentiment
    
    st.subheader("6️⃣ Review Length vs Sentiment")

    fig, ax = plt.subplots(figsize=(4.5, 2.8))

    avg_length = df.groupby("sentiment")["review_length"].mean()

    sns.barplot(x=avg_length.index,y=avg_length.values,ax=ax)

    ax.set_ylabel("Average Review Length")
    ax.tick_params(labelsize=8)
    ax.title.set_size(10)

    st.pyplot(fig, clear_figure=True)

    # 7️⃣ Sentiment by Location
    
    st.subheader("7️⃣ Sentiment by Location")

    loc_sent = df.groupby("location")["sentiment"].value_counts(normalize=True).unstack()

    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    loc_sent.plot(kind="bar", stacked=True, ax=ax)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, title_fontsize=7)
    st.pyplot(fig, clear_figure=True)
    
    # 8️⃣ Sentiment Across Platforms
    
    st.subheader("8️⃣ Sentiment Across Platforms")

    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    sns.countplot(data=df, x="platform", hue="sentiment", ax=ax)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, title_fontsize=8)
    st.pyplot(fig, clear_figure=True)
    
    # 9️⃣ Sentiment by ChatGPT Version
    
    st.subheader("9️⃣ Sentiment by ChatGPT Version")

    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    sns.countplot(data=df, x="version", hue="sentiment", ax=ax)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, title_fontsize=7)
    st.pyplot(fig, clear_figure=True)
  
    # 🔟 Common Negative Feedback Themes
    
    st.subheader("🔟 Common Negative Feedback Themes")

    neg_text = " ".join(df[df["sentiment"] == "Negative"]["review"].astype(str))
    wc_neg = WordCloud(background_color="white").generate(neg_text)
    st.image(wc_neg.to_array(), caption="Most Common Words in Negative Reviews")
