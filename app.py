import streamlit as st
import joblib


def load_vectorizer():
    return joblib.load("vectorizer.pkl")

def load_model():
    return joblib.load("model.pkl")

vectorizer = load_vectorizer()
model = load_model()

st.set_page_config(page_title="Twitter Sentiment Classifier", page_icon="")
st.title("Twitter Sentiment Classifier")
st.write("Enter a tweet below and the model will predict its sentiment.")

user_input = st.text_area("Type a tweet:", height=150, placeholder="e.g., I love this product!")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        
        X = vectorizer.transform([user_input])
        prediction = model.predict(X)[0]
        st.success(f"Prediction: **{prediction}**")
