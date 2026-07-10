from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from config import (
        MAP_RESOLUTION_M,
        MAP_XMAX_M,
        MAP_XMIN_M,
        MAP_YMAX_M,
        MAP_YMIN_M,
    )
except ImportError:  # pragma: no cover - package fallback
    from ..config import (
        MAP_RESOLUTION_M,
        MAP_XMAX_M,
        MAP_XMIN_M,
        MAP_YMAX_M,
        MAP_YMIN_M,
    )

from .global_costmap import GlobalCostmap, GridBounds
from .local_dynamic_costmap import LocalDynamicCostmap, LocalDynamicCostmapBuilder


@dataclass
class FusedCostmapUpdate:
    fused_grid: np.ndarray
    dynamic_layer: LocalDynamicCostmap
    changed_cells: List[Tuple[int, int]]
    previous_values: List[float]
    current_values: List[float]


class PerceptionMapFusion:
    """
    Maintains a static planning grid and fuses the current local dynamic obstacle
    layer from perception into a composite planning grid.
    """

    def __init__(
        self,
        bounds: Optional[GridBounds] = None,
        occupied_cost: float = 1.0,
    ):
        self.bounds = bounds or GridBounds(
            xmin=MAP_XMIN_M,
            xmax=MAP_XMAX_M,
            ymin=MAP_YMIN_M,
            ymax=MAP_YMAX_M,
            resolution_m=MAP_RESOLUTION_M,
        )
        self.static_costmap = GlobalCostmap(self.bounds, default_cost=0.0)
        self.planning_costmap = GlobalCostmap(self.bounds, default_cost=0.0)
        self.dynamic_builder = LocalDynamicCostmapBuilder(
            self.bounds,
            default_cost=0.0,
            occupied_cost=occupied_cost,
        )

    def set_static_obstacles(self, circles: Sequence[Dict[str, float]]) -> None:
        self.static_costmap.clear(0.0)
        for circle in circles:
            self.static_costmap.set_static_circle(
                x_world=float(circle.get("x", 0.0)),
                y_world=float(circle.get("y", 0.0)),
                radius_m=float(circle.get("r", 0.0)),
                cost=float(circle.get("cost", 1.0)),
            )
        self.planning_costmap.grid = self.static_costmap.grid.copy()

    def fuse_obstacles(self, obstacles: Sequence[Dict[str, float]]) -> FusedCostmapUpdate:
        dynamic_layer = self.dynamic_builder.build(obstacles, self.static_costmap)
        fused_grid = np.maximum(self.static_costmap.grid, dynamic_layer.grid)
        changes = self.planning_costmap.fuse_dynamic_layer(fused_grid)
        return FusedCostmapUpdate(
            fused_grid=self.planning_costmap.grid.copy(),
            dynamic_layer=dynamic_layer,
            changed_cells=list(changes.changed_cells),
            previous_values=list(changes.previous_values),
            current_values=list(changes.current_values),
        )
