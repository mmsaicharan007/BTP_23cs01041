"""Graph representations: static routing networks, 2D grids, and MovingAI parsers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Hashable, Iterable, List, Optional, Tuple

from .costs import AffineCost, ConstantCost, CostFunction

Node = Hashable
Edge = Tuple[Node, Node]


@dataclass
class StaticGraph:
    """Directed graph with per-edge latency functions."""

    adjacency: Dict[Node, List[Node]] = field(default_factory=dict)
    edge_costs: Dict[Edge, CostFunction] = field(default_factory=dict)
    coords: Dict[Node, Tuple[float, float]] = field(default_factory=dict)

    def add_node(self, u: Node, coord: Optional[Tuple[float, float]] = None) -> None:
        if u not in self.adjacency:
            self.adjacency[u] = []
        if coord is not None:
            self.coords[u] = coord

    def add_edge(self, u: Node, v: Node, cost_fn: CostFunction) -> None:
        self.add_node(u)
        self.add_node(v)
        if v not in self.adjacency[u]:
            self.adjacency[u].append(v)
        self.edge_costs[(u, v)] = cost_fn

    def add_undirected_edge(self, u: Node, v: Node, cost_fn: CostFunction) -> None:
        self.add_edge(u, v, cost_fn)
        self.add_edge(v, u, cost_fn)

    def neighbors(self, u: Node) -> List[Node]:
        return self.adjacency.get(u, [])

    def edges(self) -> Iterable[Edge]:
        return self.edge_costs.keys()

    def min_unit_cost(self) -> float:
        if not self.edge_costs:
            return 1.0
        return min(fn.min_cost() for fn in self.edge_costs.values())

    def heuristic(self, u: Node, v: Node) -> float:
        """Admissible Manhattan/Euclidean-scaled heuristic if coordinates exist."""
        if u in self.coords and v in self.coords:
            x1, y1 = self.coords[u]
            x2, y2 = self.coords[v]
            return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5 * 0.0  # safe 0 unless scaled
        return 0.0


def build_pigou_network(num_agents: int = 20) -> StaticGraph:
    """Classic Pigou two-link parallel network: top link c(x)=1, bottom link c(x)=x/N."""
    g = StaticGraph()
    g.add_edge("s", "t_top", ConstantCost(1.0))
    g.add_edge("t_top", "t", ConstantCost(0.0))
    g.add_edge("s", "t", AffineCost(a=1.0 / max(1, num_agents), b=0.0))
    return g


def build_braess_network(num_agents: int = 20, include_shortcut: bool = True) -> StaticGraph:
    """Classic Braess's Paradox 4-node diamond network.

    s -> u: x/N,   u -> t: 1
    s -> v: 1,     v -> t: x/N
    Optional shortcut u -> v with cost 0.
    """
    g = StaticGraph()
    scale = 1.0 / max(1, num_agents)
    g.add_edge("s", "u", AffineCost(a=scale, b=0.0))
    g.add_edge("u", "t", ConstantCost(1.0))
    g.add_edge("s", "v", ConstantCost(1.0))
    g.add_edge("v", "t", AffineCost(a=scale, b=0.0))
    if include_shortcut:
        g.add_edge("u", "v", ConstantCost(0.0))
    return g


@dataclass
class GridMap:
    """4-connected 2D grid map supporting obstacles, MovingAI format, and congestion games."""

    width: int
    height: int
    obstacles: set[Tuple[int, int]] = field(default_factory=set)

    def in_bounds(self, pos: Tuple[int, int]) -> bool:
        r, c = pos
        return 0 <= r < self.height and 0 <= c < self.width

    def passable(self, pos: Tuple[int, int]) -> bool:
        return self.in_bounds(pos) and pos not in self.obstacles

    def neighbors(self, pos: Tuple[int, int], allow_wait: bool = False) -> List[Tuple[int, int]]:
        r, c = pos
        candidates = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        result = [p for p in candidates if self.passable(p)]
        if allow_wait:
            result.append(pos)
        return result

    @staticmethod
    def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def to_static_graph(self, cost_fn: CostFunction) -> StaticGraph:
        """Convert 2D grid into a directed StaticGraph with uniform edge cost model."""
        g = StaticGraph()
        for r in range(self.height):
            for c in range(self.width):
                u = (r, c)
                if not self.passable(u):
                    continue
                g.add_node(u, coord=(float(r), float(c)))
                for v in self.neighbors(u, allow_wait=False):
                    g.add_edge(u, v, cost_fn)
        return g

    @classmethod
    def warehouse_map(
        cls,
        width: int = 15,
        height: int = 11,
        shelf_rows: int = 2,
        shelf_cols: int = 3,
    ) -> "GridMap":
        """Generate a symmetric warehouse grid with aisles and shelf blocks."""
        obstacles: set[Tuple[int, int]] = set()
        row_step = max(3, height // (shelf_rows + 1))
        col_step = max(3, width // (shelf_cols + 1))
        for sr in range(1, shelf_rows + 1):
            r0 = sr * row_step - 1
            for sc in range(1, shelf_cols + 1):
                c0 = sc * col_step - 1
                for dr in range(2):
                    for dc in range(2):
                        rr, cc = r0 + dr, c0 + dc
                        if 1 <= rr < height - 1 and 1 <= cc < width - 1:
                            obstacles.add((rr, cc))
        return cls(width=width, height=height, obstacles=obstacles)

    @classmethod
    def from_movingai(cls, map_path: str | Path) -> "GridMap":
        """Parse a MovingAI `.map` file."""
        lines = Path(map_path).read_text(encoding="utf-8").splitlines()
        height = int(lines[1].split()[1])
        width = int(lines[2].split()[1])
        grid_lines = lines[4 : 4 + height]
        obstacles: set[Tuple[int, int]] = set()
        for r, row_str in enumerate(grid_lines):
            for c, ch in enumerate(row_str[:width]):
                if ch in ("@", "O", "T", "W"):
                    obstacles.add((r, c))
        return cls(width=width, height=height, obstacles=obstacles)
