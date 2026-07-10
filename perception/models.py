import os
import importlib.util
import torch
import cv2
import numpy as np
from ultralytics import YOLO

try:
    from config import (
        DEVICE,
        DETECTION_NMS_CLASSWISE,
        DETECTION_NMS_ENABLE,
        DETECTION_NMS_IOU,
        MIDAS_MODEL_TYPE,
        YOLO_CONF,
        YOLO_IMGSZ,
        YOLO_WEIGHTS,
        MIN_BOX_AREA,
        OBSTACLE_CLASSES,
        YOLO_NATIVE_TRACKING,
        YOLO_TRACKER,
    )
except ImportError:  # pragma: no cover - package fallback
    from ..config import (
        DEVICE,
        DETECTION_NMS_CLASSWISE,
        DETECTION_NMS_ENABLE,
        DETECTION_NMS_IOU,
        MIDAS_MODEL_TYPE,
        YOLO_CONF,
        YOLO_IMGSZ,
        YOLO_WEIGHTS,
        MIN_BOX_AREA,
        OBSTACLE_CLASSES,
        YOLO_NATIVE_TRACKING,
        YOLO_TRACKER,
    )


class YOLODetector:
    def __init__(self, weights=YOLO_WEIGHTS):
        self.model = YOLO(weights)
        self.native_tracking_enabled = bool(
            YOLO_NATIVE_TRACKING
            and hasattr(self.model, "track")
            and importlib.util.find_spec("lap") is not None
        )

    def _parse_results(self, results, det_conf, include_track_ids=False):
        detections = []

        if not results or len(results) == 0:
            return detections

        names = results[0].names

        for box in results[0].boxes:
            conf = float(box.conf[0])
            if conf < det_conf:
                continue

            cls_id = int(box.cls[0])
            cls_name = names.get(cls_id, str(cls_id))

            if OBSTACLE_CLASSES is not None and cls_name not in OBSTACLE_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area < MIN_BOX_AREA:
                continue

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            det = {
                "bbox": [x1, y1, x2, y2],
                "center": (cx, cy),
                "class_id": cls_id,
                "class_name": cls_name,
                "conf": conf,
                "area": area,
            }

            if include_track_ids:
                track_id = getattr(box, "id", None)
                if track_id is not None:
                    try:
                        det["track_id"] = int(track_id[0])
                    except Exception:
                        pass

            detections.append(det)

        return self._deduplicate_detections(detections)

    @staticmethod
    def _bbox_iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
        bx1, by1, bx2, by2 = [float(v) for v in box_b]
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        if inter_area <= 0.0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        return float(inter_area / max(area_a + area_b - inter_area, 1e-6))

    def _deduplicate_detections(self, detections):
        if not DETECTION_NMS_ENABLE or len(detections) <= 1:
            return detections

        ordered = sorted(detections, key=lambda det: float(det.get("conf", 0.0)), reverse=True)
        kept = []
        for det in ordered:
            duplicate = False
            for keep in kept:
                same_class = int(det.get("class_id", -1)) == int(keep.get("class_id", -2))
                if DETECTION_NMS_CLASSWISE and not same_class:
                    continue
                if self._bbox_iou(det["bbox"], keep["bbox"]) >= DETECTION_NMS_IOU:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(det)
        return kept

    def detect(self, frame):
        det_conf = YOLO_CONF
        results = self.model.predict(
            source=frame,
            imgsz=YOLO_IMGSZ,
            conf=det_conf,
            device=DEVICE,
            verbose=False
        )
        return self._parse_results(results, det_conf, include_track_ids=False)

    def track(self, frame):
        det_conf = YOLO_CONF
        if not self.native_tracking_enabled:
            return self.detect(frame)

        try:
            results = self.model.track(
                source=frame,
                imgsz=YOLO_IMGSZ,
                conf=det_conf,
                device=DEVICE,
                tracker=YOLO_TRACKER,
                persist=True,
                verbose=False,
            )
            detections = self._parse_results(results, det_conf, include_track_ids=True)
            if any(det.get("track_id") is not None for det in detections):
                return detections
        except Exception:
            self.native_tracking_enabled = False
            return self.detect(frame)

        self.native_tracking_enabled = False
        return self.detect(frame)


class MiDaSEstimator:
    def __init__(self, model_type=MIDAS_MODEL_TYPE):
        self.device = torch.device(DEVICE)
        self.model_type = model_type

        mids_repo = r"C:\Users\danie\Desktop\COE-595_submission\Submision\COE595_252_Project_Code_202526010\COE595_252_Project_Code_202526010\robomaster\.cache\torch\hub\Intel_isl_MIDas_master"

        if not os.path.isdir(mids_repo):
            raise RuntimeError(
                f"Local MiDaS repo not found at: {mids_repo}\n"
                "Download/cache MiDaS once, or place the repo there."
            )

        # load model from LOCAL cache
        self.model = torch.hub.load(
            mids_repo,
            model_type,
            source="local"
        )
        self.model.to(self.device)
        self.model.eval()

        # load transforms from LOCAL cache
        mids_transforms = torch.hub.load(
            mids_repo,
            "transforms",
            source="local"
        )

        if model_type in ["DPT_Large", "DPT_Hybrid", "MiDaS_small"]:
            self.transform = mids_transforms.small_transform if model_type == "MiDaS_small" else mids_transforms.dpt_transform
        else:
            self.transform = mids_transforms.dpt_transform

    def estimate_full_depth(self, frame):
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_batch = self.transform(img_rgb).to(self.device)

        with torch.no_grad():
            prediction = self.model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img_rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth_map = prediction.cpu().numpy().astype(np.float32)
        return depth_map
