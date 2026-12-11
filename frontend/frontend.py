
import streamlit as st
import requests

import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/prediction/predict"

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