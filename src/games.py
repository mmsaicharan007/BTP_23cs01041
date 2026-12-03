"""Routing games and Best-Response Dynamics (Static & Time-Expanded)."""

from __future__ import annotations

import heapq
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

from .costs import CostFunction
from .graphs import Edge, GridMap, Node, StaticGraph

Coord = Tuple[int, int]
ScheduleMode = Literal["round_robin", "random", "regret"]


@dataclass
class BRDHistory:
    """Per-iteration telemetry for Best-Response Dynamics."""

    potentials: List[float]
    social_costs: List[float]
    nash_gaps: List[float]
    accepted_moves: int
    converged: bool
    runtime_sec: float


@dataclass
class StaticGameResult:
    """Result of solving a static atomic congestion game."""

    paths: List[List[Node]]
    edge_loads: Dict[Edge, int]
    agent_costs: List[float]
    social_cost: float
    potential: float
    nash_gap: float
    history: BRDHistory


def _dijkstra_static(
    graph: StaticGraph,
    start: Node,
    goal: Node,
    edge_weights: Dict[Edge, float],
) -> Tuple[List[Node], float]:
    """Shortest path on StaticGraph given non-negative edge weights."""
    heap: List[Tuple[float, int, Node]] = [(0.0, 0, start)]
    dist: Dict[Node, float] = {start: 0.0}
    parent: Dict[Node, Optional[Node]] = {start: None}
    tie = 0

    while heap:
        d, _, u = heapq.heappop(heap)
        if u == goal:
            path: List[Node] = []
            curr: Optional[Node] = u
            while curr is not None:
                path.append(curr)
                curr = parent[curr]
            path.reverse()
            return path, d
        if d > dist.get(u, float("inf")):
            continue
        for v in graph.neighbors(u):
            w = edge_weights[(u, v)]
            nd = d + w
            if nd < dist.get(v, float("inf")) - 1e-12:
                dist[v] = nd
                parent[v] = u
                tie += 1
                heapq.heappush(heap, (nd, tie, v))
    raise ValueError(f"No path from {start} to {goal}")


class StaticCongestionGame:
    """Atomic unweighted congestion game on a StaticGraph."""

    def __init__(
        self,
        graph: StaticGraph,
        od_pairs: List[Tuple[Node, Node]],
        cost_override: Optional[Dict[Edge, CostFunction]] = None,
    ) -> None:
        self.graph = graph
        self.od_pairs = od_pairs
        self.num_agents = len(od_pairs)
        self.cost_map = cost_override if cost_override is not None else graph.edge_costs

    def compute_loads(self, paths: List[List[Node]]) -> Dict[Edge, int]:
        loads: Dict[Edge, int] = {e: 0 for e in self.graph.edges()}
        for p in paths:
            for u, v in zip(p[:-1], p[1:]):
                loads[(u, v)] = loads.get((u, v), 0) + 1
        return loads

    def agent_cost(self, path: List[Node], loads: Dict[Edge, int]) -> float:
        return sum(self.cost_map[(u, v)](loads[(u, v)]) for u, v in zip(path[:-1], path[1:]))

    def social_cost(self, paths: List[List[Node]], loads: Optional[Dict[Edge, int]] = None) -> float:
        ld = loads if loads is not None else self.compute_loads(paths)
        return sum(ld[e] * self.cost_map[e](ld[e]) for e, cnt in ld.items() if cnt > 0)

    def potential(self, loads: Dict[Edge, int]) -> float:
        """Exact Rosenthal potential function Phi(P) = sum_e sum_{j=1}^{x_e} c_e(j)."""
        total = 0.0
        for e, cnt in loads.items():
            fn = self.cost_map[e]
            for j in range(1, cnt + 1):
                total += fn(j)
        return total

    def best_response_for_agent(
        self, agent_idx: int, paths: List[List[Node]], loads: Dict[Edge, int]
    ) -> Tuple[List[Node], float, float]:
        """Return (best_path, new_cost, current_cost) for agent_idx."""
        curr_path = paths[agent_idx]
        curr_cost = self.agent_cost(curr_path, loads)

        # Residual loads excluding agent_idx
        res_loads = dict(loads)
        for u, v in zip(curr_path[:-1], curr_path[1:]):
            res_loads[(u, v)] -= 1

        eff_weights = {
            e: self.cost_map[e](res_loads[e] + 1) for e in self.graph.edges()
        }
        s, t = self.od_pairs[agent_idx]
        best_path, best_cost = _dijkstra_static(self.graph, s, t, eff_weights)
        return best_path, best_cost, curr_cost

    def compute_nash_gap(self, paths: List[List[Node]], loads: Dict[Edge, int]) -> float:
        max_gain = 0.0
        for i in range(self.num_agents):
            _, best_c, curr_c = self.best_response_for_agent(i, paths, loads)
            max_gain = max(max_gain, curr_c - best_c)
        return max(0.0, max_gain)

    def initial_free_flow_paths(self) -> List[List[Node]]:
        """Each agent picks shortest path on empty network (load=1 everywhere)."""
        base_weights = {e: self.cost_map[e](1) for e in self.graph.edges()}
        return [_dijkstra_static(self.graph, s, t, base_weights)[0] for s, t in self.od_pairs]

    def solve_brd(
        self,
        schedule: ScheduleMode = "round_robin",
        max_iters: int = 500,
        tol: float = 1e-9,
        seed: int = 42,
        init_paths: Optional[List[List[Node]]] = None,
    ) -> StaticGameResult:
        """Run Best-Response Dynamics until Pure Nash Equilibrium or max_iters."""
        t0 = time.perf_counter()
        rng = random.Random(seed)
        paths = [list(p) for p in init_paths] if init_paths is not None else self.initial_free_flow_paths()
        loads = self.compute_loads(paths)

        potentials = [self.potential(loads)]
        social_costs = [self.social_cost(paths, loads)]
        nash_gaps = [self.compute_nash_gap(paths, loads)]

        accepted_moves = 0
        converged = False
        no_improve_streak = 0

        for step in range(max_iters):
            if schedule == "round_robin":
                agent_idx = step % self.num_agents
                candidates = [agent_idx]
            elif schedule == "random":
                candidates = [rng.randrange(self.num_agents)]
            elif schedule == "regret":
                candidates = list(range(self.num_agents))
            else:
                raise ValueError(f"Unknown schedule: {schedule}")

            best_agent = -1
            best_new_path: List[Node] = []
            best_gain = tol

            for idx in candidates:
                new_p, new_c, curr_c = self.best_response_for_agent(idx, paths, loads)
                gain = curr_c - new_c
                if gain > best_gain:
                    best_gain = gain
                    best_agent = idx
                    best_new_path = new_p

            if best_agent != -1:
                old_p = paths[best_agent]
                for u, v in zip(old_p[:-1], old_p[1:]):
                    loads[(u, v)] -= 1
                for u, v in zip(best_new_path[:-1], best_new_path[1:]):
                    loads[(u, v)] += 1
                paths[best_agent] = best_new_path
                accepted_moves += 1
                no_improve_streak = 0

                potentials.append(self.potential(loads))
                social_costs.append(self.social_cost(paths, loads))
                nash_gaps.append(self.compute_nash_gap(paths, loads))
            else:
                no_improve_streak += 1
                if schedule == "regret" or no_improve_streak >= self.num_agents:
                    if self.compute_nash_gap(paths, loads) <= tol:
                        converged = True
                        break

        if not converged and self.compute_nash_gap(paths, loads) <= tol:
            converged = True

        agent_costs = [self.agent_cost(paths[i], loads) for i in range(self.num_agents)]
        history = BRDHistory(
            potentials=potentials,
            social_costs=social_costs,
            nash_gaps=nash_gaps,
            accepted_moves=accepted_moves,
            converged=converged,
            runtime_sec=time.perf_counter() - t0,
        )
        return StaticGameResult(
            paths=paths,
            edge_loads=loads,
            agent_costs=agent_costs,
            social_cost=social_costs[-1],
            potential=potentials[-1],
            nash_gap=nash_gaps[-1],
            history=history,
        )


@dataclass
class TimedGameResult:
    """Result of a Time-Expanded Grid Congestion Game."""

    paths: List[List[Coord]]
    social_cost: float
    makespan: int
    potential: float
    collisions: int
    accepted_moves: int
    converged: bool
    potentials: List[float]
    social_costs: List[float]
    runtime_sec: float


class TimeExpandedCongestionGame:
    """Spatio-temporal congestion game on a 2D GridMap.

    Agents select timed paths (r, c, t) with `wait` actions.
    Congestion is charged on vertex occupancy (v, t) for t >= 1, directly
    bridging MAPF (where load > 1 is a vertex collision) and Congestion Games.
    """

    def __init__(
        self,
        grid: GridMap,
        starts: List[Coord],
        goals: List[Coord],
        cost_fn: CostFunction,
        max_time: int = 60,
    ) -> None:
        self.grid = grid
        self.starts = starts
        self.goals = goals
        self.num_agents = len(starts)
        self.cost_fn = cost_fn
        self.max_time = max_time

    def _compute_vertex_loads(self, paths: List[List[Coord]]) -> Dict[Tuple[Coord, int], int]:
        loads: Dict[Tuple[Coord, int], int] = {}
        for p in paths:
            for t in range(1, len(p)):
                key = (p[t], t)
                loads[key] = loads.get(key, 0) + 1
        return loads

    def _agent_cost(self, path: List[Coord], loads: Dict[Tuple[Coord, int], int]) -> float:
        return sum(self.cost_fn(loads[(path[t], t)]) for t in range(1, len(path)))

    def _social_cost(self, loads: Dict[Tuple[Coord, int], int]) -> float:
        return sum(cnt * self.cost_fn(cnt) for cnt in loads.values() if cnt > 0)

    def _potential(self, loads: Dict[Tuple[Coord, int], int]) -> float:
        total = 0.0
        for cnt in loads.values():
            for j in range(1, cnt + 1):
                total += self.cost_fn(j)
        return total

    def _best_response_timed_astar(
        self, start: Coord, goal: Coord, res_loads: Dict[Tuple[Coord, int], int]
    ) -> Tuple[List[Coord], float]:
        min_unit = self.cost_fn.min_cost()
        h0 = self.grid.manhattan(start, goal) * min_unit
        heap: List[Tuple[float, float, int, Coord, int]] = [(h0, 0.0, 0, start, 0)]
        g_score: Dict[Tuple[Coord, int], float] = {(start, 0): 0.0}
        parent: Dict[Tuple[Coord, int], Optional[Tuple[Coord, int]]] = {(start, 0): None}
        tie = 0

        while heap:
            _, g, _, u, t = heapq.heappop(heap)
            if u == goal:
                path: List[Coord] = []
                curr: Optional[Tuple[Coord, int]] = (u, t)
                while curr is not None:
                    path.append(curr[0])
                    curr = parent[curr]
                path.reverse()
                return path, g
            if g > g_score.get((u, t), float("inf")) + 1e-12 or t >= self.max_time:
                continue
            nt = t + 1
            for v in self.grid.neighbors(u, allow_wait=True):
                step_cost = self.cost_fn(res_loads.get((v, nt), 0) + 1)
                ng = g + step_cost
                state = (v, nt)
                if ng < g_score.get(state, float("inf")) - 1e-12:
                    g_score[state] = ng
                    parent[state] = (u, t)
                    tie += 1
                    f = ng + self.grid.manhattan(v, goal) * min_unit
                    heapq.heappush(heap, (f, ng, tie, v, nt))
        raise ValueError(f"No timed path from {start} to {goal} within T={self.max_time}")

    def solve_brd(self, max_rounds: int = 30, tol: float = 1e-9) -> TimedGameResult:
        t0 = time.perf_counter()
        # Initialize with free-flow shortest timed paths
        empty: Dict[Tuple[Coord, int], int] = {}
        paths = [
            self._best_response_timed_astar(s, g, empty)[0]
            for s, g in zip(self.starts, self.goals)
        ]
        loads = self._compute_vertex_loads(paths)
        potentials = [self._potential(loads)]
        social_costs = [self._social_cost(loads)]
        accepted_moves = 0
        converged = False

        for _ in range(max_rounds):
            moved_in_round = False
            for i in range(self.num_agents):
                old_p = paths[i]
                curr_cost = self._agent_cost(old_p, loads)
                for t in range(1, len(old_p)):
                    loads[(old_p[t], t)] -= 1

                new_p, new_cost = self._best_response_timed_astar(
                    self.starts[i], self.goals[i], loads
                )
                if curr_cost - new_cost > tol:
                    paths[i] = new_p
                    for t in range(1, len(new_p)):
                        key = (new_p[t], t)
                        loads[key] = loads.get(key, 0) + 1
                    accepted_moves += 1
                    moved_in_round = True
                    potentials.append(self._potential(loads))
                    social_costs.append(self._social_cost(loads))
                else:
                    # Restore old path
                    for t in range(1, len(old_p)):
                        key = (old_p[t], t)
                        loads[key] = loads.get(key, 0) + 1

            if not moved_in_round:
                converged = True
                break

        collisions = sum(max(0, cnt - 1) for cnt in loads.values())
        makespan = max(max(0, len(p) - 1) for p in paths) if paths else 0
        return TimedGameResult(
            paths=paths,
            social_cost=social_costs[-1],
            makespan=makespan,
            potential=potentials[-1],
            collisions=collisions,
            accepted_moves=accepted_moves,
            converged=converged,
            potentials=potentials,
            social_costs=social_costs,
            runtime_sec=time.perf_counter() - t0,
        )
