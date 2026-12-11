
import streamlit as st
import requests
from dotenv import load_dotenv
import os

load_dotenv()


API_URL = os.getenv("API_URL_d")

st.title("Fake News Detection")

news = st.text_area("Enter news")

if st.button("Predict"):

    response = requests.post(
        API_URL,
        json={"text": news}
    )

    if response.status_code == 200:

        result = response.json()

        prediction = result["prediction"]

        if prediction == 0:
            st.error("Fake News")

        elif prediction == 1:
            st.success("Real News")

    else:
        st.error(response.text)
