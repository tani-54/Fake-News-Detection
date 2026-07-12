import streamlit as st
from utils.text_analyzer import TextAnalyzer
from utils.image_analyzer import ImageAnalyzer
import tempfile
import os

st.set_page_config(page_title="FakeNews", layout="wide")

# ================= LOAD =================
@st.cache_resource
def load_models():
    return TextAnalyzer(), ImageAnalyzer()

text_analyzer, image_analyzer = load_models()

# ================= HEADER =================
st.markdown("""
# 🛡 FakeGuard — AI Fake News Detector
Detect fake news using Machine Learning
""")

st.info("Model trained on 1500 samples using TF-IDF + ML classifiers")

# ================= TABS =================
tab1, tab2 = st.tabs(["📝 Text Analysis", "🖼 Image Analysis"])

# ================= TEXT =================
with tab1:
    st.subheader("Analyze News Text")

    text = st.text_area("Enter news", height=200)

    # Button click
    if st.button("Analyze Text"):
        if text.strip() == "":
            st.warning("Enter text first")
        else:
            st.session_state["text_result"] = text_analyzer.predict(text)

    # Show result (persistent)
    if "text_result" in st.session_state:
        result = st.session_state["text_result"]

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Verdict", result['verdict'])
            st.metric("Confidence", result['confidence'])

        with col2:
            st.metric("Fake %", result['fake_probability'])
            st.metric("Real %", result['real_probability'])

        # ================= MODEL INFO =================
        st.markdown("### 📊 Model Info")
        col3, col4 = st.columns(2)

        with col3:
            st.metric("Model Accuracy", f"{result.get('model_accuracy', 0)} %")

        with col4:
            st.metric("Dataset Size", result.get("dataset_size", 1500))

        # ================= PROGRESS =================
        st.progress(float(result['fake_probability']))
        st.progress(float(result['real_probability']))

        # ================= FLAGS =================
        st.subheader("Flags")
        for f in result.get("flags", []):
            st.write("⚠", f)


# ================= IMAGE =================
with tab2:
    st.subheader("Analyze Image")

    file = st.file_uploader("Upload Image")

    if file:
        st.image(file)

    if st.button("Analyze Image"):
        if file is None:
            st.warning("Upload image first")
        else:
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                tmp.write(file.read())
                path = tmp.name

            result = image_analyzer.analyse(path)
            os.remove(path)

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Verdict", result['verdict'])
                st.metric("Confidence", result['confidence'])

            with col2:
                st.metric("Fake %", result['fake_probability'])

            st.subheader("Flags")
            for f in result.get("flags", []):
                st.write("⚠", f)

            st.subheader("Details")
            st.json(result['details'])