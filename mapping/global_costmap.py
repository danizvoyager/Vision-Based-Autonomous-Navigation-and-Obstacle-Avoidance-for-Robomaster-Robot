from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np


GridIndex = Tuple[int, int]


@dataclass(frozen=True)
class GridBounds:
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    resolution_m: float

    @property
    def width(self) -> int:
        return int(np.ceil((self.xmax - self.xmin) / self.resolution_m))

    @property
    def height(self) -> int:
        return int(np.ceil((self.ymax - self.ymin) / self.resolution_m))


@dataclass
class GridChangeSet:
    changed_cells: List[GridIndex]
    previous_values: List[float]
    current_values: List[float]


class GlobalCostmap:
    """
    Occupancy grid stored as float cost values in [0, 1].
    Intended to serve as the shared global planning map for future D* Lite work.
    """

    def __init__(self, bounds: GridBounds, default_cost: float = 0.0):
        self.bounds = bounds
        self.grid = np.full((bounds.height, bounds.width), float(default_cost), dtype=np.float32)

    def copy(self) -> "GlobalCostmap":
        new_map = GlobalCostmap(self.bounds)
        new_map.grid = self.grid.copy()
        return new_map

    def clear(self, value: float = 0.0) -> None:
        self.grid.fill(float(value))

    def world_to_grid(self, x_world: float, y_world: float) -> GridIndex:
        col = int(np.floor((x_world - self.bounds.xmin) / self.bounds.resolution_m))
        row = int(np.floor((y_world - self.bounds.ymin) / self.bounds.resolution_m))
        return row, col

    def grid_to_world(self, row: int, col: int) -> Tuple[float, float]:
        x = self.bounds.xmin + (col + 0.5) * self.bounds.resolution_m
        y = self.bounds.ymin + (row + 0.5) * self.bounds.resolution_m
        return float(x), float(y)

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.grid.shape[0] and 0 <= col < self.grid.shape[1]

    def set_cell(self, row: int, col: int, cost: float) -> None:
        if self.in_bounds(row, col):
            self.grid[row, col] = float(np.clip(cost, 0.0, 1.0))

    def set_static_circle(self, x_world: float, y_world: float, radius_m: float, cost: float = 1.0) -> None:
        for row, col in self.circle_cells(x_world, y_world, radius_m):
            self.grid[row, col] = float(np.clip(cost, 0.0, 1.0))

    def circle_cells(self, x_world: float, y_world: float, radius_m: float) -> List[GridIndex]:
        row_c, col_c = self.world_to_grid(x_world, y_world)
        cell_r = max(1, int(np.ceil(radius_m / self.bounds.resolution_m)))
        cells: List[GridIndex] = []
        for row in range(row_c - cell_r, row_c + cell_r + 1):
            for col in range(col_c - cell_r, col_c + cell_r + 1):
                if not self.in_bounds(row, col):
                    continue
                cell_x, cell_y = self.grid_to_world(row, col)
                if np.hypot(cell_x - x_world, cell_y - y_world) <= radius_m:
                    cells.append((row, col))
        return cells

    def apply_costs(self, cells: Iterable[GridIndex], cost: float) -> GridChangeSet:
        changed: List[GridIndex] = []
        prev: List[float] = []
        cur: List[float] = []
        clipped_cost = float(np.clip(cost, 0.0, 1.0))
        for row, col in cells:
            if not self.in_bounds(row, col):
                continue
            old = float(self.grid[row, col])
            if old == clipped_cost:
                continue
            self.grid[row, col] = clipped_cost
            changed.append((row, col))
            prev.append(old)
            cur.append(clipped_cost)
        return GridChangeSet(changed_cells=changed, previous_values=prev, current_values=cur)

    def fuse_dynamic_layer(self, dynamic_grid: np.ndarray) -> GridChangeSet:
        if dynamic_grid.shape != self.grid.shape:
            raise ValueError("Dynamic grid shape must match the global costmap shape.")

        changed: List[GridIndex] = []
        prev: List[float] = []
        cur: List[float] = []
        for row, col in zip(*np.nonzero(np.abs(dynamic_grid - self.grid) > 1e-6)):
            old = float(self.grid[row, col])
            new = float(dynamic_grid[row, col])
            self.grid[row, col] = new
            changed.append((int(row), int(col)))
            prev.append(old)
            cur.append(new)
        return GridChangeSet(changed_cells=changed, previous_values=prev, current_values=cur)
