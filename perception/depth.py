import numpy as np

try:
    from config import DEPTH_BOX_INNER_FRACTION
except ImportError:  # pragma: no cover - package fallback
    from ..config import DEPTH_BOX_INNER_FRACTION


class DepthManager:
    def __init__(self):
        self.depth_map = None
        self.depth_scale = 1.0

    def update_depth_map(self, depth_map):
        self.depth_map = depth_map

    def update_scale(self, scale):
        self.depth_scale = float(scale)

    def sample_object_depth(self, bbox):
        if self.depth_map is None:
            return None

        x1, y1, x2, y2 = map(int, bbox)
        h, w = self.depth_map.shape[:2]

        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))

        if x2 <= x1 or y2 <= y1:
            return None

        # Ignore the box border and use the median of the inner crop for
        # robustness against loose boxes and depth flicker.
        inner_fraction = float(np.clip(DEPTH_BOX_INNER_FRACTION, 0.2, 1.0))
        cx = 0.5 * float(x1 + x2)
        cy = 0.5 * float(y1 + y2)
        inner_w = max(4, int(round((x2 - x1) * inner_fraction)))
        inner_h = max(4, int(round((y2 - y1) * inner_fraction)))

        xa = max(0, int(round(cx - inner_w * 0.5)))
        xb = min(w, int(round(cx + inner_w * 0.5)))
        ya = max(0, int(round(cy - inner_h * 0.5)))
        yb = min(h, int(round(cy + inner_h * 0.5)))

        patch = self.depth_map[ya:yb, xa:xb]
        if patch.size == 0:
            return None

        vals = patch[np.isfinite(patch)]
        if vals.size == 0:
            return None

        depth = float(np.median(vals))
        return depth
