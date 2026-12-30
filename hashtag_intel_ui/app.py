import streamlit as st
import pandas as pd
import joblib
from prophet import Prophet
import matplotlib.pyplot as plt
import re
from collections import Counter
from transformers  import pipeline

# --- TEXT CLEANING FUNCTION -----

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)        
    text = re.sub(r"@\w+", "", text)           
    text = re.sub(r"[^a-zA-Z\s]", " ", text)   
    text = re.sub(r"\s+", " ", text).strip()  
    return text

# --- SUMMARY FUNCTION  ----

def simple_summary(text: str, max_sentences: int = 2, max_words: int = 60) -> str:
    text = text.strip()
    if not text:
        return ""

    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return text

    selected = sentences[:max_sentences]
    summary = " ".join(selected)

    words = summary.split()
    if len(words) > max_words:
        summary = " ".join(words[:max_words]) + "..."

    return summary

# ------ CACHED LOADERS -------

@st.cache_resource
def load_emergency_model():
    model = joblib.load("emergency_model.pkl")
    vec = joblib.load("tfidf_vectorizer.pkl")
    return model, vec

@st.cache_resource
def load_covid_data():
    df = pd.read_csv("Covid-19-dataset.csv")
    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
        df = df.dropna(subset=["created_at"])
    return df

@st.cache_resource
def load_summarizer_model():

    return pipeline("summarization", model="facebook/bart-large-cnn")


# ----- EMERGENCY PREDICTION --------

def predict_emergency(text: str):
    model, vec = load_emergency_model()
    cleaned = clean_text(text)
    X_vec = vec.transform([cleaned])
    proba = model.predict_proba(X_vec)[0][1]  

   
    disaster_keywords = [
        "earthquake", "quake", "flood", "floods", "tsunami", "hurricane",
        "cyclone", "storm", "fire", "explosion", "blast", "bomb",
        "landslide", "avalanche", "collapse", "collapsed", "building",
        "accident", "crash", "derail", "injured", "injury", "dead",
        "killed", "trapped", "rescue", "evacuate", "evacuation",
        "emergency", "disaster"
    ]

    tokens = set(cleaned.split())
    if any(kw in tokens for kw in disaster_keywords):
       
        proba = max(proba, 0.8)

    label = "🚨 Emergency / Disaster" if proba >= 0.5 else "✅ Not Emergency"
    return label, float(proba)



# ------- HASHTAG FORECASTING ---------

def forecast_hashtag(tag: str, periods: int = 7):
    df = load_covid_data()
    if "hashtags" not in df.columns or "created_at" not in df.columns:
        return None, None

    tag_norm = tag.lower().lstrip("#").strip()
    if not tag_norm:
        return None, None

  
    mask = df["hashtags"].astype(str).str.lower().str.contains(tag_norm)
    filtered = df[mask]

    if filtered.empty:
        return None, None

    daily_counts = filtered.groupby(filtered["created_at"].dt.date).size().reset_index(name="y")
    daily_counts.columns = ["ds", "y"]

    if len(daily_counts) < 5:
        
        return None, None

    m = Prophet()
    m.fit(daily_counts)
    future = m.make_future_dataframe(periods=periods)
    forecast = m.predict(future)
    return m, forecast


# ------- HASHTAG SUMMARIZER -------

def summarize_hashtag_from_dataset(tag: str, max_tweets: int = 40) -> str | None:
    """
    Summarize a hashtag by:
    - filtering tweets containing the hashtag
    - cleaning and concatenating them
    - sending to an abstractive summarization model
    """
    df = load_covid_data()
    if "hashtags" not in df.columns or "original_text" not in df.columns:
        return None

    tag_norm = tag.lower().lstrip("#").strip()
    if not tag_norm:
        return None

    
    mask = df["hashtags"].astype(str).str.lower().str.contains(tag_norm)
    filtered = df[mask].dropna(subset=["original_text"])

    if filtered.empty:
        return None

    
    texts = filtered["original_text"].head(max_tweets).tolist()

   
    cleaned_list = []
    for t in texts:
        t = str(t)
        t = re.sub(r"RT\s+@\w+:", "", t)     
        t = re.sub(r"http\S+", "", t)        
        t = re.sub(r"@\w+", "", t)           
        t = re.sub(r"#\w+", "", t)           
        t = re.sub(r"\s+", " ", t).strip()
        cleaned_list.append(t)

    text_block = " ".join(cleaned_list).strip()
    if not text_block:
        return None

    
    words = text_block.split()
    if len(words) > 400:
        text_block = " ".join(words[:400])

    try:
        summarizer = load_summarizer_model()
        result = summarizer(
            text_block,
            max_length=80,
            min_length=25,
            do_sample=False
        )
        return result[0]["summary_text"]
    except Exception:
        
        return simple_summary(text_block, max_sentences=2, max_words=80)

# ------ STREAMLIT UI -------

st.set_page_config(page_title="Hashtag Intelligence System", layout="wide")

st.title("📊 Hashtag Intelligence & Trend Analysis System")
st.write(
    "This app provides three features: "
    "**(1) Emergency Detection**, "
    "**(2) Hashtag Summarizer**, and "
    "**(3) Hashtag Popularity Forecasting**."
)


feature = st.sidebar.selectbox(
    "Choose a feature:",
    ["Emergency Detection", "Hashtag Summarizer", "Hashtag Forecasting"]
)

# ------EMERGENCY DETECTION ------

if feature == "Emergency Detection":
    st.header("🚨 Emergency / Disaster Tweet Detection")

    user_text = st.text_area(
        "Enter a tweet or any text:",
        height=120,
        placeholder="Example: Massive earthquake just hit the city, buildings collapsed..."
    )

    if st.button("Predict Emergency"):
        if not user_text.strip():
            st.warning("Please enter some text first.")
        else:
            label, prob = predict_emergency(user_text)
            st.subheader("Prediction:")
            st.write(label)
            st.write(f"Confidence (probability of disaster): **{prob:.2f}**")


# ----- HASHTAG SUMMARIZER -----

elif feature == "Hashtag Summarizer":
    st.header("🏷️ Hashtag Summarizer")

    st.write(
        "Enter any hashtag (with or without `#`). "
        "The app will try to find matching tweets in the COVID dataset and summarize them. "
        "If no tweets are found, it will ask you to paste text manually."
    )

    tag_input = st.text_input(
        "Hashtag:",
        value="covid19",
        help="Example: covid19, coronavirus, lockdown (no need to include #)"
    )

    if st.button("Summarize Hashtag"):
        if not tag_input.strip():
            st.warning("Please enter a hashtag.")
        else:
            summary = summarize_hashtag_from_dataset(tag_input)
            if summary is not None:
                st.subheader(f"Summary for #{tag_input.lstrip('#')}:")
                st.write(summary)
            else:
                st.warning(
                    "No tweets found for this hashtag in the dataset.\n\n"
                    "You can now paste tweets or text below to summarize."
                )

                manual_text = st.text_area(
                    "Paste tweets or any text to summarize:",
                    height=150,
                    placeholder="Paste multiple tweets or a long paragraph here..."
                )

                if st.button("Summarize Manual Text"):
                    if not manual_text.strip():
                        st.warning("Please paste some text to summarize.")
                    else:
                        text = manual_text.strip()
                        words = text.split()
                        if len(words) > 400:
                            text = " ".join(words[:400])

                        try:
                            summarizer = load_summarizer_model()
                            result = summarizer(
                                text,
                                max_length=80,
                                min_length=25,
                                do_sample=False
                            )
                            manual_summary = result[0]["summary_text"]
                        except Exception:
                            manual_summary = simple_summary(text, max_sentences=2, max_words=80)

                        st.subheader("Summary of your text:")
                        st.write(manual_summary)
                

# -----HASHTAG FORECASTING -----

elif feature == "Hashtag Forecasting":
    st.header("📈 Hashtag Popularity Forecast (from COVID-19 dataset)")

    st.write(
        "This uses the COVID-19 tweets dataset to forecast the future frequency "
        "of a hashtag that appears in the 'hashtags' column."
    )

    tag_input = st.text_input(
        "Hashtag (without #):",
        value="covid19",
        help="Example: covid19, coronavirus, lockdown"
    )

    days_ahead = st.slider("Days to forecast ahead:", min_value=3, max_value=30, value=7)

    if st.button("Generate Forecast"):
        tag_clean = tag_input.strip()
        if not tag_clean:
            st.warning("Please enter a hashtag.")
        else:
            with st.spinner(f"Building forecast for #{tag_clean}..."):
                model, forecast = forecast_hashtag(tag_clean, periods=days_ahead)

            if model is None or forecast is None:
                st.error("Not enough data found for this hashtag in the dataset.")
            else:
                st.subheader(f"Tweet Count Forecast for #{tag_clean}")

                fig1 = model.plot(forecast)
                plt.title(f"Forecasted tweet frequency for #{tag_clean}")
                st.pyplot(fig1)

                st.subheader("Forecast Data (last 10 rows):")
                st.dataframe(
                    forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(10)
                )
