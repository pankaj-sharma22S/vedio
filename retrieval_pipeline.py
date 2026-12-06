"""Hybrid retrieval and Gemini-based temporal verification."""

import os
import time
import uuid

import cv2
import torch
from google import genai
from qdrant_client import QdrantClient
from transformers import CLIPModel, CLIPProcessor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
QDRANT_PATH = os.path.join(BASE_DIR, "local_qdrant_db")
COLLECTION_NAME = "video_frames"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"


class VideoRetrievalAndVerification:
    def __init__(self, gemini_api_key, qdrant_collection_name=COLLECTION_NAME, qdrant_path=QDRANT_PATH):
        gemini_api_key = (gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not gemini_api_key or gemini_api_key == "YOUR_GEMINI_API_KEY_HERE":
            raise ValueError("A valid Gemini API key is required.")
        print("Initializing retrieval pipeline...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        self.clip_model.eval()
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.qdrant = QdrantClient(path=qdrant_path)
        self.collection_name = qdrant_collection_name
        if not self.qdrant.collection_exists(collection_name=self.collection_name):
            raise RuntimeError("Qdrant collection is missing. Index the video before searching.")
        self.genai_client = genai.Client(api_key=gemini_api_key)
        # Gemini 1.5 Flash has been retired from the public Gemini API.
        # Override this with GEMINI_MODEL if your account exposes another model.
        self.gemini_model = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")
        print("Retrieval pipeline ready.")

    def close(self):
        if getattr(self, "qdrant", None) is not None:
            self.qdrant.close()
            self.qdrant = None

    def get_text_embedding(self, text_prompt):
        if not text_prompt or not text_prompt.strip():
            raise ValueError("Search query cannot be empty.")
        inputs = self.clip_processor(text=[text_prompt], return_tensors="pt", padding=True).to(self.device)
        with torch.inference_mode():
            embedding = self.clip_model.get_text_features(**inputs)
        embedding = embedding / embedding.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
        return embedding.cpu().numpy().flatten().tolist()

    def extract_clip(self, original_video_path, center_time_sec, padding=5, output_path=None):
        if not os.path.isfile(original_video_path):
            raise FileNotFoundError(f"Video not found: {original_video_path}")
        if output_path is None:
            output_path = os.path.join(BASE_DIR, f"temp_clip_{uuid.uuid4().hex}.mp4")

        cap = cv2.VideoCapture(original_video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {original_video_path}")

        writer = None
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not fps or fps <= 0 or width <= 0 or height <= 0:
                raise ValueError("Video does not contain valid frame metadata")

            start_frame = max(0, int((center_time_sec - padding) * fps))
            end_frame = min(frame_count - 1, int((center_time_sec + padding) * fps))
            if end_frame < start_frame:
                raise ValueError("The requested clip range is outside the video")

            writer = cv2.VideoWriter(
                output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not create output clip: {output_path}")

            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            for _ in range(start_frame, end_frame + 1):
                success, frame = cap.read()
                if not success:
                    break
                writer.write(frame)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
            raise RuntimeError("Video clip extraction produced an empty file")
        print(f"Clip saved to {output_path}")
        return output_path

    def run_pipeline(self, video_path, query):
        """Return exactly (clip_path, llm_text, anchor_time)."""
        query_vector = self.get_text_embedding(query)
        if hasattr(self.qdrant, "query_points"):
            # Current qdrant-client API.
            search_results = self.qdrant.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=1,
                with_payload=True,
            ).points
        else:
            # Compatibility with older qdrant-client releases.
            search_results = self.qdrant.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=1,
            )
        if not search_results:
            return None

        best_match = search_results[0]
        payload = best_match.payload or {}
        if "timestamp_sec" not in payload:
            raise RuntimeError("Best Qdrant result has no timestamp_sec payload.")
        anchor_time = float(payload["timestamp_sec"])
        clip_path = self.extract_clip(video_path, anchor_time, padding=5)

        uploaded_file = None
        try:
            uploaded_file = self.genai_client.files.upload(file=clip_path)
            while getattr(uploaded_file.state, "name", "") == "PROCESSING":
                time.sleep(2)
                uploaded_file = self.genai_client.files.get(name=uploaded_file.name)
            if getattr(uploaded_file.state, "name", "") == "FAILED":
                raise RuntimeError("Gemini failed to process the uploaded video clip.")

            prompt = (
                f'You are a video surveillance assistant. The user is looking for: "{query}".\n'
                "Watch this clip. Did the event happen? If yes, describe it and give exact "
                "start and end times within this clip. If no, explain the false positive."
            )
            response = self.genai_client.models.generate_content(
                model=self.gemini_model,
                contents=[uploaded_file, prompt],
            )
            llm_text = getattr(response, "text", None) or "Gemini returned no text response."
        finally:
            if uploaded_file is not None:
                try:
                    self.genai_client.files.delete(name=uploaded_file.name)
                except Exception as cleanup_error:
                    print(f"Warning: could not delete Gemini file: {cleanup_error}")

        return clip_path, llm_text, anchor_time

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
