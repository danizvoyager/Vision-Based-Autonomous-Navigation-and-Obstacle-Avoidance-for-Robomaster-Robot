import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from config import (
        BYTE_TRACK_ENABLE,
        BYTE_TRACK_HIGH_CONF,
        BYTE_TRACK_LOW_CONF,
        BYTE_TRACK_MATCH_IOU,
        BYTE_TRACK_NEW_TRACK_CONF,
        BYTE_TRACK_SECOND_MATCH_IOU,
        DISPLAY_BBOX_ENABLE,
        DISPLAY_BBOX_SMOOTHING_ALPHA,
        MATCH_DISTANCE_PX,
        MAX_TRACK_MISSES,
        TRACK_CONFIDENCE_DEC,
        TRACK_CONFIDENCE_INC,
        TRACK_CONFIDENCE_KEEP,
        TRACK_CONFIDENCE_MAX,
        TRACK_CONFIDENCE_MIN,
    )
except ImportError:  # pragma: no cover - package fallback
    from ..config import (
        BYTE_TRACK_ENABLE,
        BYTE_TRACK_HIGH_CONF,
        BYTE_TRACK_LOW_CONF,
        BYTE_TRACK_MATCH_IOU,
        BYTE_TRACK_NEW_TRACK_CONF,
        BYTE_TRACK_SECOND_MATCH_IOU,
        DISPLAY_BBOX_ENABLE,
        DISPLAY_BBOX_SMOOTHING_ALPHA,
        MATCH_DISTANCE_PX,
        MAX_TRACK_MISSES,
        TRACK_CONFIDENCE_DEC,
        TRACK_CONFIDENCE_INC,
        TRACK_CONFIDENCE_KEEP,
        TRACK_CONFIDENCE_MAX,
        TRACK_CONFIDENCE_MIN,
    )


class TrackManager:
    def __init__(self):
        self.tracks = {}
        self.misses = {}
        self.confidence = {}
        self.next_id = 0

    def _update_with_external_ids(self, detections):
        updated = {}
        seen_ids = set()

        for det in detections:
            track_id = det.get("track_id")
            if track_id is None:
                continue
            tid = int(track_id)
            seen_ids.add(tid)
            self.next_id = max(self.next_id, tid + 1)
            self._update_track(tid, det)
            updated[tid] = self.tracks[tid]

        for tid in list(self.tracks.keys()):
            if tid in seen_ids:
                continue
            self._carry_unmatched(updated, tid)

        self.tracks = updated
        return self.tracks

    @staticmethod
    def _bbox_iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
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
        union = max(area_a + area_b - inter_area, 1e-6)
        return float(inter_area / union)

    @staticmethod
    def _det_match_bbox(det):
        return det.get("match_bbox", det["bbox"])

    @staticmethod
    def _det_match_center(det):
        return det.get("match_center", det["center"])

    @staticmethod
    def _bbox_center(bbox):
        x1, y1, x2, y2 = [int(v) for v in bbox]
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @staticmethod
    def _valid_bbox(bbox):
        return bbox is not None and len(bbox) == 4

    def _display_bbox(self, tid, bbox):
        if not self._valid_bbox(bbox):
            return bbox
        cur = np.asarray(bbox, dtype=np.float64)
        prev = self.tracks.get(tid, {}).get("display_bbox")
        if not DISPLAY_BBOX_ENABLE or not self._valid_bbox(prev):
            return [int(round(v)) for v in cur]

        alpha = float(np.clip(DISPLAY_BBOX_SMOOTHING_ALPHA, 0.0, 1.0))
        smoothed = alpha * cur + (1.0 - alpha) * np.asarray(prev, dtype=np.float64)
        x1, y1, x2, y2 = [int(round(v)) for v in smoothed]
        if x2 <= x1:
            x2 = x1 + 1
        if y2 <= y1:
            y2 = y1 + 1
        return [x1, y1, x2, y2]

    def _track_object(self, tid, det):
        obj = det.copy()
        obj["track_id"] = tid
        if self._valid_bbox(obj.get("bbox")):
            obj["display_bbox"] = self._display_bbox(tid, obj["bbox"])
            obj["display_center"] = self._bbox_center(obj["display_bbox"])
        return obj

    def _match_iou(self, track_ids, detections, iou_thresh):
        if not track_ids or not detections:
            return {}, set(track_ids), set(range(len(detections)))

        cost = np.ones((len(track_ids), len(detections)), dtype=np.float32)
        for i, tid in enumerate(track_ids):
            track_box = self.tracks[tid]["bbox"]
            for j, det in enumerate(detections):
                iou = self._bbox_iou(track_box, self._det_match_bbox(det))
                if iou >= iou_thresh:
                    cost[i, j] = 1.0 - iou

        row_ind, col_ind = linear_sum_assignment(cost)
        matches = {}
        matched_tracks = set()
        matched_dets = set()
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] >= 1.0:
                continue
            tid = track_ids[r]
            matches[tid] = detections[c]
            matched_tracks.add(tid)
            matched_dets.add(c)

        return matches, set(track_ids) - matched_tracks, set(range(len(detections))) - matched_dets

    def _update_track(self, tid, det):
        obj = self._track_object(tid, det)
        prev_conf = self.confidence.get(tid, 0.5)
        self.tracks[tid] = obj
        self.misses[tid] = 0
        self.confidence[tid] = min(TRACK_CONFIDENCE_MAX, max(prev_conf, float(det.get("conf", 0.0))) + TRACK_CONFIDENCE_INC)

    def _carry_unmatched(self, updated, tid):
        miss = self.misses.get(tid, 0) + 1
        prev_conf = self.confidence.get(tid, 0.5)
        conf = max(TRACK_CONFIDENCE_MIN, prev_conf - TRACK_CONFIDENCE_DEC)
        if miss <= MAX_TRACK_MISSES and conf >= TRACK_CONFIDENCE_KEEP:
            updated[tid] = self.tracks[tid]
            self.misses[tid] = miss
            self.confidence[tid] = conf
        else:
            self.misses.pop(tid, None)
            self.confidence.pop(tid, None)

    def _legacy_update(self, detections):
        updated = {}
        new_misses = {}
        new_conf = {}

        unmatched = set(self.tracks.keys())

        for det in detections:
            cx, cy = self._det_match_center(det)
            best_id = None
            best_dist = float("inf")

            for tid, tr in self.tracks.items():
                tx, ty = tr["center"]
                dist = float(np.hypot(cx - tx, cy - ty))
                if dist < MATCH_DISTANCE_PX and dist < best_dist:
                    best_dist = dist
                    best_id = tid

            if best_id is not None:
                obj = self._track_object(best_id, det)
                updated[best_id] = obj
                new_misses[best_id] = 0
                prev_conf = self.confidence.get(best_id, 0.5)
                new_conf[best_id] = min(TRACK_CONFIDENCE_MAX, prev_conf + TRACK_CONFIDENCE_INC)
                unmatched.discard(best_id)
            else:
                tid = self.next_id
                self.next_id += 1
                obj = self._track_object(tid, det)
                updated[tid] = obj
                new_misses[tid] = 0
                new_conf[tid] = 0.4

        for tid in unmatched:
            miss = self.misses.get(tid, 0) + 1
            prev_conf = self.confidence.get(tid, 0.5)
            conf = max(TRACK_CONFIDENCE_MIN, prev_conf - TRACK_CONFIDENCE_DEC)

            if miss <= MAX_TRACK_MISSES and conf >= TRACK_CONFIDENCE_KEEP:
                updated[tid] = self.tracks[tid]
                new_misses[tid] = miss
                new_conf[tid] = conf

        self.tracks = updated
        self.misses = new_misses
        self.confidence = new_conf

        return self.tracks

    def update_with_detections(self, detections):
        if any(det.get("track_id") is not None for det in detections):
            return self._update_with_external_ids(detections)

        if not BYTE_TRACK_ENABLE:
            return self._legacy_update(detections)

        updated = {}
        high_conf = [det for det in detections if float(det.get("conf", 0.0)) >= BYTE_TRACK_HIGH_CONF]
        low_conf = [det for det in detections if BYTE_TRACK_LOW_CONF <= float(det.get("conf", 0.0)) < BYTE_TRACK_HIGH_CONF]

        track_ids = list(self.tracks.keys())
        primary_matches, unmatched_tracks, unmatched_high = self._match_iou(track_ids, high_conf, BYTE_TRACK_MATCH_IOU)

        for tid, det in primary_matches.items():
            self._update_track(tid, det)
            updated[tid] = self.tracks[tid]

        secondary_track_ids = list(unmatched_tracks)
        remaining_high = [high_conf[i] for i in sorted(unmatched_high)]
        secondary_candidates = remaining_high + low_conf
        secondary_matches, still_unmatched_tracks, unmatched_secondary = self._match_iou(
            secondary_track_ids,
            secondary_candidates,
            BYTE_TRACK_SECOND_MATCH_IOU,
        )

        for tid, det in secondary_matches.items():
            self._update_track(tid, det)
            updated[tid] = self.tracks[tid]

        unmatched_high_after_primary = [high_conf[i] for i in sorted(unmatched_high)]
        matched_secondary_ids = {id(det) for det in secondary_matches.values()}
        new_track_dets = [
            det
            for det in unmatched_high_after_primary
            if id(det) not in matched_secondary_ids and float(det.get("conf", 0.0)) >= BYTE_TRACK_NEW_TRACK_CONF
        ]

        for det in new_track_dets:
            tid = self.next_id
            self.next_id += 1
            obj = self._track_object(tid, det)
            self.tracks[tid] = obj
            self.misses[tid] = 0
            self.confidence[tid] = max(0.4, float(det.get("conf", 0.0)))
            updated[tid] = obj

        for tid in still_unmatched_tracks:
            self._carry_unmatched(updated, tid)

        self.tracks = updated
        return self.tracks
