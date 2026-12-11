
import streamlit as st
import requests
import os

API_URL = os.getenv("API_URL_d")

st.title("Fake News Detection")

news = st.text_area("Enter news")

if st.button("Predict"):

    if not API_URL:
        st.error("API URL not configured")

    elif not news.strip():
        st.warning("Please enter news")

    else:
        try:
            response = requests.post(
                API_URL,
                json={"text": news},
                timeout=60
            )

            if response.status_code == 200:

                result = response.json()

                st.success(
                    f"Prediction: {result['prediction']}"
                )

            else:
                st.error(f"Error: {response.status_code}")
                st.write(response.text)

        except requests.exceptions.RequestException as e:
            st.error(f"Connection error: {e}")
