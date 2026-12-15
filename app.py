import os
import sys

import streamlit as st

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from preprocessing import split_sents
from extractive import lead3, textrank
from abstractive import MODELS, load, summarize_long

NAMES = {
    "Lead-3 (extractive)": "lead3",
    "TextRank (extractive)": "textrank",
    "DistilBART (fastest)": "distilbart",
    "BART-large": "bart",
    "Pegasus": "pegasus",
}


@st.cache_resource
def get_model(key):
    return load(key)


st.title("Article Summarizer")
text = st.text_area("Paste an article", height=250)
choice = st.selectbox("Method", list(NAMES))
max_len = st.slider("Summary length (max tokens, abstractive models only)", 30, 150, 90)

if st.button("Summarize") and text.strip():
    key = NAMES[choice]
    if key == "lead3":
        st.write(lead3(text))
    elif key == "textrank":
        st.write(textrank(text))
    else:
        tok, model = get_model(key)
        st.write(summarize_long(text, tok, model, max_len=max_len, min_len=30, beams=4))
