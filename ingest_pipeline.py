"""Video ingestion: sample, deduplicate, track, embed, and index frames."""

import os
import uuid

import cv2
import torch
from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from transformers import CLIPModel, CLIPProcessor
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
QDRANT_PATH = os.path.join(BASE_DIR, "local_qdrant_db")
COLLECTION_NAME = "video_frames"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"


class VideoIngestionPipeline:
    def __init__(self, qdrant_collection_name=COLLECTION_NAME, yolo_weights=None, qdrant_path=QDRANT_PATH):
        print("Initializing ingestion models...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        weights_path = yolo_weights or os.environ.get("YOLO_WEIGHTS", os.path.join(BASE_DIR, "yolov8n.pt"))
        if not os.path.isabs(weights_path):
            weights_path = os.path.join(BASE_DIR, weights_path)
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"YOLO weights not found: {weights_path}. Download yolov8n.pt and place it in the project directory.")

        self.yolo_model = YOLO(weights_path)
        self.clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(self.device)
        self.clip_model.eval()
        self.clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        self.qdrant = QdrantClient(path=qdrant_path)
        self.collection_name = qdrant_collection_name
        if not self.qdrant.collection_exists(collection_name=self.collection_name):
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=512, distance=Distance.COSINE),
            )
        print("Ingestion models ready.")

    def close(self):
        if getattr(self, "qdrant", None) is not None:
            self.qdrant.close()
            self.qdrant = None

    def get_clip_embedding(self, frame_rgb):
        inputs = self.clip_processor(images=Image.fromarray(frame_rgb), return_tensors="pt").to(self.device)
        with torch.inference_mode():
            embedding = self.clip_model.get_image_features(**inputs)
        embedding = embedding / embedding.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
        return embedding.cpu().numpy().flatten().tolist()

    @staticmethod
    def is_significant_change(prev_frame, curr_frame, pixel_threshold=25, min_changed_percent=0.01):
        if prev_frame is None:
            return True
        previous = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        current = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        difference = cv2.absdiff(previous, current)
        _, thresholded = cv2.threshold(difference, pixel_threshold, 255, cv2.THRESH_BINARY)
        total_pixels = curr_frame.shape[0] * curr_frame.shape[1]
        return total_pixels > 0 and cv2.countNonZero(thresholded) / total_pixels > min_changed_percent

    def process_video(self, video_path, sample_rate=1.0):
        if sample_rate <= 0:
            raise ValueError("sample_rate must be greater than zero seconds")
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        points = []
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0:
                raise ValueError("Video does not contain a valid FPS value")
            frame_interval = max(1, round(fps * sample_rate))
            frame_count = 0
            last_saved_frame = None
            print(f"Processing video: {video_path}")

            while True:
                success, frame = cap.read()
                if not success:
                    break
                timestamp_sec = frame_count / fps

                if frame_count % frame_interval == 0 and self.is_significant_change(last_saved_frame, frame):
                    last_saved_frame = frame.copy()
                    results = self.yolo_model.track(frame, persist=True, tracker="botsort.yaml", verbose=False)
                    tracked_entities = []
                    boxes = results[0].boxes
                    if boxes is not None and boxes.id is not None:
                        for box, track_id, class_id in zip(
                            boxes.xyxy.cpu().numpy(), boxes.id.int().cpu().numpy(), boxes.cls.int().cpu().numpy()
                        ):
                            if int(class_id) == 0:
                                tracked_entities.append({"track_id": f"person_{int(track_id)}", "box": box.tolist()})

                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    points.append(PointStruct(
                        id=str(uuid.uuid4()),
                        vector=self.get_clip_embedding(frame_rgb),
                        payload={
                            "timestamp_sec": timestamp_sec,
                            "time_formatted": f"{int(timestamp_sec // 60):02d}:{int(timestamp_sec % 60):02d}",
                            "entities_present": [entity["track_id"] for entity in tracked_entities],
                        },
                    ))
                    print(f"Indexed frame at {timestamp_sec:.2f}s | Entities: {[e['track_id'] for e in tracked_entities]}")
                frame_count += 1
        finally:
            cap.release()

        if points:
            self.qdrant.upsert(collection_name=self.collection_name, points=points)
        print(f"Finished! Indexed {len(points)} unique frames.")
        return len(points)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


if __name__ == "__main__":
    video_path = os.environ.get("VIDEO_PATH", r"E:\15396218_1920_1080_25fps.mp4")
    with VideoIngestionPipeline() as pipeline:
        pipeline.process_video(video_path, sample_rate=1.0)
