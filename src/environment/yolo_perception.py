"""
YOLO-Based Perception Module

Thread-safe async inference with frame skipping and distance estimation
from focal length (no CARLA ground truth used).
"""

import numpy as np
import math
import threading
from typing import List, Optional, Dict
import torch


VEHICLE_CLASS_IDS = {2, 7}   # COCO: car=2, truck=7

N_VEHICLES      = 5
MAX_DISTANCE    = 50.0
MAX_REL_VEL     = 10.0
REAL_CAR_HEIGHT = 1.5        # metres — average passenger car
VALUES_PER_SLOT = 5
PERCEPTION_DIM  = N_VEHICLES * VALUES_PER_SLOT   # 25
INFER_EVERY_N   = 2          # run YOLO every 2nd call to reduce latency


def _compute_focal_length(image_height: int, fov_degrees: float) -> float:
    vfov_rad = math.radians(fov_degrees)
    return (image_height / 2.0) / math.tan(vfov_rad / 2.0)


def _estimate_distance(bbox_height_px: float, focal_length: float,
                       real_height_m: float = REAL_CAR_HEIGHT) -> float:
    if bbox_height_px < 1.0:
        return MAX_DISTANCE
    distance = (real_height_m * focal_length) / bbox_height_px
    return float(np.clip(distance, 1.0, MAX_DISTANCE))


class YOLOPerception:

    def __init__(self, config: dict):
        cam_cfg          = config['sensors']['camera']
        self.img_height  = cam_cfg['height']
        self.img_width   = cam_cfg['width']
        self.fov         = cam_cfg['fov']

        yolo_cfg         = config['yolo']
        self.model_name  = yolo_cfg.get('model', 'yolov8n.pt')
        self.conf_thresh = yolo_cfg.get('conf_threshold', 0.4)
        self.device      = yolo_cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.imgsz       = int(yolo_cfg.get('imgsz', 320))

        self.focal_length = _compute_focal_length(self.img_height, self.fov)
        self.img_cx       = self.img_width / 2.0

        # All shared mutable state protected by _lock
        self._prev_distances: Dict[int, Optional[float]] = {i: None for i in range(N_VEHICLES)}
        self._latest_vec  = np.zeros(PERCEPTION_DIM, dtype=np.float32)
        self._lock        = threading.Lock()
        self._infer_thread: Optional[threading.Thread] = None
        self._call_count  = 0

        self._model = None
        self._load_model()

    def _load_model(self):
        try:
            from ultralytics import YOLO
            print(f"Loading YOLO model: {self.model_name} on {self.device} (imgsz={self.imgsz})")
            self._model = YOLO(self.model_name)
            self._model.to(self.device)
            # Warm-up
            dummy = np.zeros((self.img_height, self.img_width, 3), dtype=np.uint8)
            self._model(dummy, imgsz=self.imgsz, verbose=False)
            print(f"YOLO model loaded: {self.model_name}")
        except ImportError:
            raise ImportError("ultralytics not installed. Run: pip install ultralytics")
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model '{self.model_name}': {e}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_frame_async(self, rgb_frame: np.ndarray, dt: float = 0.04) -> np.ndarray:
        """Non-blocking. Returns last completed result. Fully thread-safe."""
        if rgb_frame is None:
            with self._lock:
                self._prev_distances = {i: None for i in range(N_VEHICLES)}
            return self._empty_vec()

        self._call_count += 1

        if self._call_count % INFER_EVERY_N == 0:
            if self._infer_thread is None or not self._infer_thread.is_alive():
                frame_copy = rgb_frame.copy()
                self._infer_thread = threading.Thread(
                    target=self._infer_and_store,
                    args=(frame_copy, dt),
                    daemon=True
                )
                self._infer_thread.start()

        with self._lock:
            return self._latest_vec.copy()

    def process_frame(self, rgb_frame: np.ndarray, dt: float = 0.04) -> np.ndarray:
        """Blocking version for testing / debug."""
        if rgb_frame is None:
            with self._lock:
                self._prev_distances = {i: None for i in range(N_VEHICLES)}
            return self._empty_vec()
        detections = self._run_yolo(rgb_frame)
        vehicles   = self._filter_vehicles(detections)
        vehicles   = self._sort_by_distance(vehicles)
        with self._lock:
            vec = self._encode(vehicles, dt)
            self._latest_vec = vec
            return vec.copy()

    def reset(self):
        if self._infer_thread is not None and self._infer_thread.is_alive():
            self._infer_thread.join(timeout=1.0)
        self._call_count = 0
        with self._lock:
            self._prev_distances = {i: None for i in range(N_VEHICLES)}
            self._latest_vec     = np.zeros(PERCEPTION_DIM, dtype=np.float32)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _infer_and_store(self, rgb_frame: np.ndarray, dt: float):
        try:
            detections = self._run_yolo(rgb_frame)
            vehicles   = self._filter_vehicles(detections)
            vehicles   = self._sort_by_distance(vehicles)
            with self._lock:
                self._latest_vec = self._encode(vehicles, dt)
        except Exception:
            pass

    def _run_yolo(self, rgb_frame: np.ndarray) -> List[dict]:
        if self._model is None:
            return []
        try:
            results = self._model(
                rgb_frame,
                imgsz=self.imgsz,
                conf=self.conf_thresh,
                verbose=False,
                device=self.device
            )
        except Exception:
            return []

        detections = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for i in range(len(boxes)):
                    xyxy   = boxes.xyxy[i].cpu().numpy()
                    conf   = float(boxes.conf[i].cpu().numpy())
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    detections.append({
                        'x1': float(xyxy[0]), 'y1': float(xyxy[1]),
                        'x2': float(xyxy[2]), 'y2': float(xyxy[3]),
                        'conf': conf, 'cls_id': cls_id
                    })
        return detections

    def _filter_vehicles(self, detections: List[dict]) -> List[dict]:
        vehicles = []
        for det in detections:
            if det['cls_id'] not in VEHICLE_CLASS_IDS:
                continue
            bbox_height    = det['y2'] - det['y1']
            bbox_cx        = (det['x1'] + det['x2']) / 2.0
            distance       = _estimate_distance(bbox_height, self.focal_length)
            lateral_offset = (bbox_cx - self.img_cx) / self.img_width
            vehicles.append({**det, 'distance': distance, 'lateral_offset': lateral_offset})
        return vehicles

    def _sort_by_distance(self, vehicles: List[dict]) -> List[dict]:
        return sorted(vehicles, key=lambda d: d['distance'])

    def _encode(self, vehicles: List[dict], dt: float) -> np.ndarray:
        """
        Must be called while holding self._lock.
        Slot encoding (5 values per vehicle):
          [0] distance normalised to [0,1]
          [1] lateral offset in [-0.5, 0.5]
          [2] detection confidence
          [3] occupancy flag (1 = slot used)
          [4] relative velocity normalised (positive = approaching)
        """
        vec = np.zeros(PERCEPTION_DIM, dtype=np.float32)
        new_distances: Dict[int, Optional[float]] = {i: None for i in range(N_VEHICLES)}

        for i, det in enumerate(vehicles[:N_VEHICLES]):
            base      = i * VALUES_PER_SLOT
            curr_dist = float(det['distance'])
            dist_norm = float(np.clip(curr_dist / MAX_DISTANCE, 0.0, 1.0))

            prev_dist = self._prev_distances.get(i)
            if prev_dist is not None and dt > 0:
                rel_vel      = (prev_dist - curr_dist) / dt
                rel_vel_norm = float(np.clip(rel_vel / MAX_REL_VEL, -1.0, 1.0))
            else:
                rel_vel_norm = 0.0

            vec[base + 0] = dist_norm
            vec[base + 1] = float(np.clip(det['lateral_offset'], -0.5, 0.5))
            vec[base + 2] = float(np.clip(det['conf'], 0.0, 1.0))
            vec[base + 3] = 1.0
            vec[base + 4] = rel_vel_norm

            new_distances[i] = curr_dist

        self._prev_distances = new_distances
        return vec

    def _empty_vec(self) -> np.ndarray:
        return np.zeros(PERCEPTION_DIM, dtype=np.float32)

    def get_detection_summary(self, rgb_frame: np.ndarray) -> dict:
        detections = self._run_yolo(rgb_frame)
        vehicles   = self._filter_vehicles(detections)
        vehicles   = self._sort_by_distance(vehicles)
        return {
            'n_vehicles':       len(vehicles),
            'nearest_distance': vehicles[0]['distance'] if vehicles else None,
            'nearest_lateral':  vehicles[0]['lateral_offset'] if vehicles else None,
            'detections': [
                {'distance': v['distance'], 'lateral': v['lateral_offset'], 'conf': v['conf']}
                for v in vehicles[:N_VEHICLES]
            ]
        }