from dataclasses import dataclass
import heapq
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from mapping.global_costmap import GlobalCostmap, GridIndex
except ImportError:  # pragma: no cover - package fallback
    from ..mapping.global_costmap import GlobalCostmap, GridIndex


INF = float("inf")


@dataclass
class DStarLiteResult:
    path_cells: List[GridIndex]
    path_world: List[Tuple[float, float]]
    expanded: int
    reachable: bool


class DStarLitePlanner:
    """
    Grid-based D* Lite planner over a fused occupancy/cost map.
    This is the incremental global planner substrate for the perception-map loop.
    """

    def __init__(self, costmap: GlobalCostmap, obstacle_threshold: float = 0.5):
        self.costmap = costmap
        self.obstacle_threshold = float(obstacle_threshold)
        self.rows, self.cols = self.costmap.grid.shape

        self.g = np.full((self.rows, self.cols), INF, dtype=np.float64)
        self.rhs = np.full((self.rows, self.cols), INF, dtype=np.float64)
        self.queue: List[Tuple[Tuple[float, float], int, GridIndex]] = []
        self._queue_counter = 0
        self.queue_keys: Dict[GridIndex, Tuple[float, float]] = {}

        self.start: Optional[GridIndex] = None
        self.goal: Optional[GridIndex] = None
        self.km = 0.0
        self._last_start: Optional[GridIndex] = None

    def reset(self) -> None:
        self.g.fill(INF)
        self.rhs.fill(INF)
        self.queue.clear()
        self.queue_keys.clear()
        self._queue_counter = 0
        self.km = 0.0
        self._last_start = None

    def _heuristic(self, a: GridIndex, b: GridIndex) -> float:
        dr = abs(a[0] - b[0])
        dc = abs(a[1] - b[1])
        diag = min(dr, dc)
        straight = max(dr, dc) - diag
        return float(diag * math.sqrt(2.0) + straight)

    def _blocked(self, cell: GridIndex) -> bool:
        row, col = cell
        if row < 0 or row >= self.rows or col < 0 or col >= self.cols:
            return True
        return bool(self.costmap.grid[row, col] >= self.obstacle_threshold)

    def _neighbors(self, cell: GridIndex) -> List[GridIndex]:
        row, col = cell
        neigh: List[GridIndex] = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    neigh.append((nr, nc))
        return neigh

    def _transition_cost(self, a: GridIndex, b: GridIndex) -> float:
        if self._blocked(a) or self._blocked(b):
            return INF
        diagonal = (a[0] != b[0]) and (a[1] != b[1])
        base = math.sqrt(2.0) if diagonal else 1.0
        occupancy_penalty = 0.5 * (float(self.costmap.grid[a]) + float(self.costmap.grid[b]))
        return float(base * (1.0 + occupancy_penalty))

    def _key(self, cell: GridIndex) -> Tuple[float, float]:
        if self.start is None:
            raise ValueError("Planner start is not set.")
        g_rhs = min(self.g[cell], self.rhs[cell])
        return (
            float(g_rhs + self._heuristic(self.start, cell) + self.km),
            float(g_rhs),
        )

    def _push(self, cell: GridIndex) -> None:
        key = self._key(cell)
        self._queue_counter += 1
        heapq.heappush(self.queue, (key, self._queue_counter, cell))
        self.queue_keys[cell] = key

    def _top_key(self) -> Tuple[float, float]:
        while self.queue:
            key, _, cell = self.queue[0]
            if self.queue_keys.get(cell) == key:
                return key
            heapq.heappop(self.queue)
        return (INF, INF)

    def _pop(self) -> Optional[Tuple[Tuple[float, float], GridIndex]]:
        while self.queue:
            key, _, cell = heapq.heappop(self.queue)
            if self.queue_keys.get(cell) == key:
                self.queue_keys.pop(cell, None)
                return key, cell
        return None

    def _update_vertex(self, cell: GridIndex) -> None:
        if self.goal is None:
            raise ValueError("Planner goal is not set.")
        if cell != self.goal:
            best = INF
            for succ in self._neighbors(cell):
                cost = self._transition_cost(cell, succ)
                if cost >= INF:
                    continue
                best = min(best, cost + self.g[succ])
            self.rhs[cell] = best

        if cell in self.queue_keys:
            self.queue_keys.pop(cell, None)
        if not math.isclose(self.g[cell], self.rhs[cell], rel_tol=0.0, abs_tol=1e-9):
            self._push(cell)

    def initialize(self, start: GridIndex, goal: GridIndex) -> None:
        self.reset()
        self.start = tuple(start)
        self.goal = tuple(goal)
        self._last_start = tuple(start)
        self.rhs[self.goal] = 0.0
        self._push(self.goal)

    def set_start(self, start: GridIndex) -> None:
        start = tuple(start)
        if self.start is None:
            self.start = start
            self._last_start = start
            return
        if self._last_start is not None:
            self.km += self._heuristic(self._last_start, start)
        self.start = start
        self._last_start = start

    def compute_shortest_path(self, max_expansions: int = 200000) -> int:
        if self.start is None or self.goal is None:
            raise ValueError("Planner must be initialized with start and goal first.")

        expansions = 0
        while (
            self._top_key() < self._key(self.start)
            or not math.isclose(self.rhs[self.start], self.g[self.start], rel_tol=0.0, abs_tol=1e-9)
        ):
            popped = self._pop()
            if popped is None:
                break
            old_key, u = popped
            new_key = self._key(u)

            if old_key < new_key:
                self._push(u)
            elif self.g[u] > self.rhs[u]:
                self.g[u] = self.rhs[u]
                for pred in self._neighbors(u):
                    self._update_vertex(pred)
            else:
                self.g[u] = INF
                self._update_vertex(u)
                for pred in self._neighbors(u):
                    self._update_vertex(pred)

            expansions += 1
            if expansions >= max_expansions:
                break

        return expansions

    def update_changed_cells(self, changed_cells: Iterable[GridIndex]) -> None:
        touched = set()
        for cell in changed_cells:
            touched.add(tuple(cell))
            for nbr in self._neighbors(tuple(cell)):
                touched.add(nbr)
        for cell in touched:
            self._update_vertex(cell)

    def extract_path(self, max_steps: Optional[int] = None) -> DStarLiteResult:
        if self.start is None or self.goal is None:
            raise ValueError("Planner must be initialized with start and goal first.")

        if self._blocked(self.start) or self._blocked(self.goal):
            return DStarLiteResult(path_cells=[], path_world=[], expanded=0, reachable=False)

        current = self.start
        path_cells = [current]
        visited = {current}
        limit = max_steps or (self.rows * self.cols)

        for _ in range(limit):
            if current == self.goal:
                break
            candidates = []
            for succ in self._neighbors(current):
                cost = self._transition_cost(current, succ)
                if cost >= INF:
                    continue
                total = cost + self.g[succ]
                candidates.append((total, self._heuristic(succ, self.goal), succ))
            if not candidates:
                return DStarLiteResult(path_cells=path_cells, path_world=[], expanded=0, reachable=False)
            _, _, best = min(candidates, key=lambda item: (item[0], item[1]))
            if best in visited:
                return DStarLiteResult(path_cells=path_cells, path_world=[], expanded=0, reachable=False)
            current = best
            visited.add(current)
            path_cells.append(current)

        reachable = current == self.goal
        path_world = [self.costmap.grid_to_world(row, col) for row, col in path_cells] if reachable else []
        return DStarLiteResult(path_cells=path_cells, path_world=path_world, expanded=0, reachable=reachable)

    def plan(self, start: GridIndex, goal: GridIndex, changed_cells: Optional[Iterable[GridIndex]] = None) -> DStarLiteResult:
        if self.start is None or self.goal is None or goal != self.goal:
            self.initialize(start, goal)
        else:
            self.set_start(start)
            if changed_cells is not None:
                self.update_changed_cells(changed_cells)
        expanded = self.compute_shortest_path()
        result = self.extract_path()
        result.expanded = expanded
        return result

    def plan_world(
        self,
        start_xy: Sequence[float],
        goal_xy: Sequence[float],
        changed_cells: Optional[Iterable[GridIndex]] = None,
    ) -> DStarLiteResult:
        start = self.costmap.world_to_grid(float(start_xy[0]), float(start_xy[1]))
        goal = self.costmap.world_to_grid(float(goal_xy[0]), float(goal_xy[1]))
        return self.plan(start, goal, changed_cells=changed_cells)
