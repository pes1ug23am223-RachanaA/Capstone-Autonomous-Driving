"""
yolo_detector.py
----------------
Single-camera obstacle detector using YOLOv8n (ultralytics).

Filtered classes (COCO IDs):
  0  – person
  2  – car
  3  – motorcycle
  5  – bus
  7  – truck

Each detection dict:
  {
    'bbox':       [x1, y1, x2, y2],   # pixel coords, float
    'confidence': float,
    'class_id':   int,
  }
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ultralytics import YOLO


# Default COCO class IDs to keep (persons + vehicles)
_DEFAULT_OBSTACLE_CLASSES: frozenset[int] = frozenset({0, 2, 3, 5, 7})


class YOLODetector:
    """Wraps YOLOv8n and filters detections to obstacle classes."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.4,
        device: str = "cuda",
        imgsz: int = 640,
        obstacle_classes: list[int] | None = None,
    ) -> None:
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.imgsz = imgsz
        self.obstacle_classes: frozenset[int] = (
            frozenset(obstacle_classes)
            if obstacle_classes is not None
            else _DEFAULT_OBSTACLE_CLASSES
        )

    # ------------------------------------------------------------------
    def detect(self, image: np.ndarray) -> list[dict[str, Any]]:
        """Run YOLOv8n detection on a single RGB image.

        Args:
            image: (H, W, 3) uint8 RGB array.

        Returns:
            List of detection dicts, each with keys:
              'bbox'       – [x1, y1, x2, y2] pixel coordinates (float)
              'confidence' – detection confidence (float)
              'class_id'   – COCO class ID (int)
        """
        results = self.model(
            image,
            conf=self.confidence_threshold,
            device=self.device,
            imgsz=self.imgsz,
            verbose=False,
        )

        detections: list[dict[str, Any]] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0].item())
                if class_id not in self.obstacle_classes:
                    continue
                confidence = float(box.conf[0].item())
                if confidence < self.confidence_threshold:
                    continue
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                detections.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "confidence": confidence,
                        "class_id": class_id,
                    }
                )

        return detections
