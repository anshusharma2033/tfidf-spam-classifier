import os
import streamlit as st
import requests

# ---------------- CONFIGURATION ----------------

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Spam Detector",
    page_icon="🛡️",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.title {
    text-align: center;
    color: #1f2937;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #6b7280;
    font-size: 16px;
}
.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown(
    '<div class="title">🛡️ Spam Message Detector</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered SMS Spam Classification using TF-IDF</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- API STATUS ----------------

try:
    response = requests.get(f"{API_URL}/health", timeout=3)

    if response.status_code == 200:
        st.success("Backend API is connected")
    else:
        st.error("Backend API is unavailable")

except requests.RequestException:
    st.error("Cannot connect to FastAPI. Please start the backend.")

# ---------------- MESSAGE INPUT ----------------

st.subheader("Enter your message")

message = st.text_area(
    "Message",
    placeholder="Example: Congratulations! You won a free prize...",
    height=150
)

# ---------------- PREDICTION ----------------

if st.button("🔍 Predict Message", use_container_width=True):

    if not message.strip():
        st.warning("Please enter a message first.")

    else:
        try:
            with st.spinner("Analyzing message..."):

                response = requests.post(
                    f"{API_URL}/predict",
                    json={"text": message},
                    timeout=10
                )

            if response.status_code == 200:

                result = response.json()

                st.divider()
                st.subheader("Prediction Result")

                if result["is_spam"]:
                    st.error("🚨 SPAM MESSAGE")
                else:
                    st.success("✅ HAM — NORMAL MESSAGE")

                st.metric(
                    "Prediction Confidence",
                    f"{result['confidence'] * 100:.2f}%"
                )

            else:
                st.error(f"API Error: {response.text}")

        except requests.RequestException as error:
            st.error(f"Connection error: {error}")

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Built with Python | Streamlit | FastAPI | Scikit-learn"
)