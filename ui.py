"""Streamlit UI for video ingestion, retrieval, and verification."""

import os

import streamlit as st

from ingest_pipeline import VideoIngestionPipeline
from retrieval_pipeline import VideoRetrievalAndVerification

st.set_page_config(page_title="Video Intelligence AI", page_icon="🎬", layout="wide")
st.title("🎬 AI Multimodal Video Intelligence")
st.write("Search inside a video using natural language and verify the event with Gemini.")

default_video = os.environ.get("VIDEO_PATH", r"E:\15396218_1920_1080_25fps.mp4")


def normalize_video_path(value):
    """Accept paths pasted from terminals, including surrounding quotes."""
    return os.path.expandvars(value.strip().strip('"').strip("'"))

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Gemini API key",
        value=os.environ.get("GEMINI_API_KEY", ""),
        type="password",
    )
    video_path_input = st.text_input("Video file path", value=default_video)
    video_path = normalize_video_path(video_path_input)

    st.divider()
    st.header("1. Index video")
    if st.button("Index video", use_container_width=True):
        if not os.path.isfile(video_path):
            st.error(f"Video not found: {video_path}")
        else:
            try:
                with st.spinner("Indexing video frames..."):
                    with VideoIngestionPipeline() as ingester:
                        count = ingester.process_video(video_path, sample_rate=1.0)
                st.success(f"Indexed {count} unique frames.")
            except Exception as error:
                st.exception(error)

st.header("2. Search and verify")
query = st.text_input("What are you looking for?", placeholder="A person walking")

if st.button("Search video", type="primary"):
    if not api_key.strip():
        st.warning("Enter a Gemini API key first.")
        st.stop()
    elif not query.strip():
        st.warning("Enter a search query first.")
    elif not os.path.isfile(video_path):
        st.error(f"Video not found: {video_path}")
    else:
        try:
            with st.spinner("Searching and verifying the event..."):
                with VideoRetrievalAndVerification(gemini_api_key=api_key) as retriever:
                    result = retriever.run_pipeline(video_path, query)

            if result is None:
                st.info("No indexed frames were found. Index the video first or try another query.")
            else:
                clip_path, llm_text, anchor_time = result
                st.success(f"Best visual match: {anchor_time:.2f} seconds")
                left, right = st.columns(2)
                with left:
                    st.subheader("Extracted context clip")
                    st.video(clip_path)
                with right:
                    st.subheader("AI verification")
                    st.info(llm_text)
        except Exception as error:
            st.exception(error)
