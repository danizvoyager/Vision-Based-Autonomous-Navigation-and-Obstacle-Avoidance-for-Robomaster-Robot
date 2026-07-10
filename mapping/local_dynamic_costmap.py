from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

try:
    from config import COSTMAP_INFLATION_RADIUS_M, DYNAMIC_COSTMAP_INFLATION_RADIUS_M
except ImportError:  # pragma: no cover - package fallback
    from ..config import COSTMAP_INFLATION_RADIUS_M, DYNAMIC_COSTMAP_INFLATION_RADIUS_M

from .global_costmap import GlobalCostmap, GridBounds, GridIndex


@dataclass
class LocalDynamicCostmap:
    grid: np.ndarray
    occupied_cells: List[GridIndex]
    source_obstacles: List[Dict[str, float]]


class LocalDynamicCostmapBuilder:
    """
    Converts tracked world-space obstacles into a local dynamic occupancy layer
    using the same global-grid geometry.
    """

    def __init__(self, bounds: GridBounds, default_cost: float = 0.0, occupied_cost: float = 1.0):
        self.bounds = bounds
        self.default_cost = float(default_cost)
        self.occupied_cost = float(occupied_cost)

    def empty_grid(self) -> np.ndarray:
        return np.full((self.bounds.height, self.bounds.width), self.default_cost, dtype=np.float32)

    def obstacle_radius(self, obstacle: Dict[str, float]) -> float:
        raw_radius = float(obstacle.get("r", obstacle.get("field_r", 0.10)))
        inflation_radius = (
            DYNAMIC_COSTMAP_INFLATION_RADIUS_M
            if bool(obstacle.get("dynamic", False))
            else COSTMAP_INFLATION_RADIUS_M
        )
        return float(raw_radius + inflation_radius)

    def stamp_obstacle(self, grid: np.ndarray, costmap: GlobalCostmap, obstacle: Dict[str, float]) -> List[GridIndex]:
        x_world = float(obstacle.get("x", 0.0))
        y_world = float(obstacle.get("y", 0.0))
        radius_m = self.obstacle_radius(obstacle)
        risk_cost = float(obstacle.get("risk_cost", self.occupied_cost))
        cells = costmap.circle_cells(x_world, y_world, radius_m)
        for row, col in cells:
            grid[row, col] = max(float(grid[row, col]), risk_cost)
        return cells

    def build(self, obstacles: Sequence[Dict[str, float]], global_costmap: GlobalCostmap) -> LocalDynamicCostmap:
        grid = self.empty_grid()
        occupied_cells: List[GridIndex] = []
        for obstacle in obstacles:
            occupied_cells.extend(self.stamp_obstacle(grid, global_costmap, obstacle))
        return LocalDynamicCostmap(
            grid=grid,
            occupied_cells=occupied_cells,
            source_obstacles=[dict(obstacle) for obstacle in obstacles],
        )
