"""MAPF baseline planners: Independent A*, Prioritized Planning, and Conflict-Based Search (CBS)."""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .graphs import GridMap

Coord = Tuple[int, int]
TimedPath = List[Coord]
VertexConstraint = Tuple[Coord, int]
EdgeConstraint = Tuple[Coord, Coord, int]  # (u, v, t) moving u->v from t to t+1


@dataclass
class MAPFResult:
    """Unified output for MAPF baseline planners."""

    algorithm: str
    paths: List[TimedPath]
    success: bool
    sum_of_costs: int
    makespan: int
    collisions: int
    runtime_sec: float


def count_collisions(paths: List[TimedPath]) -> int:
    """Count total vertex and edge-swap collisions across timed paths (stay-at-goal)."""
    if not paths:
        return 0
    max_t = max(len(p) for p in paths)
    collisions = 0
    for t in range(max_t):
        occ: Dict[Coord, int] = {}
        for p in paths:
            pos = p[min(t, len(p) - 1)]
            occ[pos] = occ.get(pos, 0) + 1
        for cnt in occ.values():
            if cnt > 1:
                collisions += cnt - 1
        if t + 1 < max_t:
            moves: Dict[Tuple[Coord, Coord], int] = {}
            for p in paths:
                u = p[min(t, len(p) - 1)]
                v = p[min(t + 1, len(p) - 1)]
                if u != v and (v, u) in moves:
                    collisions += 1
                moves[(u, v)] = moves.get((u, v), 0) + 1
    return collisions


def compute_soc_and_makespan(paths: List[TimedPath]) -> Tuple[int, int]:
    """Sum-of-Costs (number of steps until reaching goal) and Makespan."""
    if not paths:
        return 0, 0
    soc = sum(max(0, len(p) - 1) for p in paths)
    makespan = max(max(0, len(p) - 1) for p in paths)
    return soc, makespan


def space_time_astar(
    grid: GridMap,
    start: Coord,
    goal: Coord,
    vertex_constraints: Optional[Set[VertexConstraint]] = None,
    edge_constraints: Optional[Set[EdgeConstraint]] = None,
    min_goal_time: int = 0,
    max_time: int = 120,
) -> Optional[TimedPath]:
    """Space-Time A* avoiding hard vertex and edge constraints."""
    v_cons = vertex_constraints or set()
    e_cons = edge_constraints or set()

    if (start, 0) in v_cons:
        return None

    h0 = grid.manhattan(start, goal)
    # Heap entries: (f, g, node, t)
    heap: List[Tuple[int, int, Coord, int]] = [(h0, 0, start, 0)]
    came_from: Dict[Tuple[Coord, int], Optional[Tuple[Coord, int]]] = {(start, 0): None}
    g_score: Dict[Tuple[Coord, int], int] = {(start, 0): 0}

    while heap:
        _, g, u, t = heapq.heappop(heap)
        if u == goal and t >= min_goal_time:
            # Verify agent can remain at goal without violating future vertex constraints
            blocked_later = any(
                pos == goal and tc > t for (pos, tc) in v_cons
            )
            if not blocked_later:
                path: TimedPath = []
                curr: Optional[Tuple[Coord, int]] = (u, t)
                while curr is not None:
                    path.append(curr[0])
                    curr = came_from[curr]
                path.reverse()
                return path

        if t >= max_time:
            continue

        nt = t + 1
        for v in grid.neighbors(u, allow_wait=True):
            if (v, nt) in v_cons:
                continue
            if (u, v, t) in e_cons:
                continue
            state = (v, nt)
            ng = g + 1
            if ng < g_score.get(state, 10**9):
                g_score[state] = ng
                came_from[state] = (u, t)
                f = ng + grid.manhattan(v, goal)
                heapq.heappush(heap, (f, ng, v, nt))

    return None


def independent_astar(
    grid: GridMap, starts: List[Coord], goals: List[Coord], max_time: int = 120
) -> MAPFResult:
    """Each agent plans independently ignoring all other agents."""
    t0 = time.perf_counter()
    paths: List[TimedPath] = []
    success = True
    for s, g in zip(starts, goals):
        p = space_time_astar(grid, s, g, max_time=max_time)
        if p is None:
            success = False
            paths.append([s])
        else:
            paths.append(p)
    soc, ms = compute_soc_and_makespan(paths)
    cols = count_collisions(paths)
    return MAPFResult(
        algorithm="Independent A*",
        paths=paths,
        success=success,
        sum_of_costs=soc,
        makespan=ms,
        collisions=cols,
        runtime_sec=time.perf_counter() - t0,
    )


def prioritized_planning(
    grid: GridMap,
    starts: List[Coord],
    goals: List[Coord],
    order: Optional[List[int]] = None,
    max_time: int = 120,
) -> MAPFResult:
    """Sequential Space-Time A* with a shared reservation table."""
    t0 = time.perf_counter()
    n = len(starts)
    agent_order = order if order is not None else list(range(n))
    paths: List[Optional[TimedPath]] = [None] * n
    v_res: Set[VertexConstraint] = set()
    e_res: Set[EdgeConstraint] = set()
    # Track static goal reservations (agent stays at goal forever after arrival)
    goal_blocks: Dict[Coord, int] = {}

    success = True
    for idx in agent_order:
        s, g = starts[idx], goals[idx]
        # Build effective vertex constraints including settled goal positions
        eff_v = set(v_res)
        min_gt = 0
        for g_pos, arr_t in goal_blocks.items():
            for tt in range(arr_t, max_time + 1):
                eff_v.add((g_pos, tt))
            if g_pos == g:
                min_gt = max(min_gt, arr_t + 1)

        p = space_time_astar(
            grid,
            s,
            g,
            vertex_constraints=eff_v,
            edge_constraints=e_res,
            min_goal_time=min_gt,
            max_time=max_time,
        )
        if p is None:
            success = False
            paths[idx] = [s]
            continue

        paths[idx] = p
        for t, pos in enumerate(p):
            v_res.add((pos, t))
            if t + 1 < len(p):
                # Prevent swap conflict: other agent moving p[t+1] -> p[t] at t
                e_res.add((p[t + 1], pos, t))
        arr_t = len(p) - 1
        if g not in goal_blocks or arr_t < goal_blocks[g]:
            goal_blocks[g] = arr_t

    final_paths = [p if p is not None else [starts[i]] for i, p in enumerate(paths)]
    soc, ms = compute_soc_and_makespan(final_paths)
    cols = count_collisions(final_paths) if not success else 0
    return MAPFResult(
        algorithm="Prioritized Planning",
        paths=final_paths,
        success=success,
        sum_of_costs=soc,
        makespan=ms,
        collisions=cols,
        runtime_sec=time.perf_counter() - t0,
    )


@dataclass(order=True)
class _CTNode:
    cost: int
    tie: int
    paths: List[TimedPath] = field(compare=False)
    v_cons: List[Set[VertexConstraint]] = field(compare=False)
    e_cons: List[Set[EdgeConstraint]] = field(compare=False)


def _find_first_conflict(
    paths: List[TimedPath],
) -> Optional[Tuple[str, int, int, Coord, Optional[Coord], int]]:
    """Return first (type, a1, a2, u, v, t) conflict or None if valid."""
    max_t = max(len(p) for p in paths)
    n = len(paths)
    for t in range(max_t):
        for i in range(n):
            ui = paths[i][min(t, len(paths[i]) - 1)]
            for j in range(i + 1, n):
                uj = paths[j][min(t, len(paths[j]) - 1)]
                if ui == uj:
                    return ("vertex", i, j, ui, None, t)
                if t + 1 < max_t:
                    vi = paths[i][min(t + 1, len(paths[i]) - 1)]
                    vj = paths[j][min(t + 1, len(paths[j]) - 1)]
                    if ui == vj and vi == uj and ui != vi:
                        return ("edge", i, j, ui, vi, t)
    return None


def cbs_solve(
    grid: GridMap,
    starts: List[Coord],
    goals: List[Coord],
    max_expansions: int = 3000,
    max_time: int = 80,
) -> MAPFResult:
    """Conflict-Based Search (optimal centralized MAPF baseline)."""
    t0 = time.perf_counter()
    n = len(starts)
    init_v = [set() for _ in range(n)]
    init_e = [set() for _ in range(n)]
    init_paths: List[TimedPath] = []
    for i in range(n):
        p = space_time_astar(grid, starts[i], goals[i], max_time=max_time)
        if p is None:
            return MAPFResult("CBS", [[s] for s in starts], False, 0, 0, 0, time.perf_counter() - t0)
        init_paths.append(p)

    tie = 0
    root_cost, _ = compute_soc_and_makespan(init_paths)
    open_list: List[_CTNode] = [_CTNode(root_cost, tie, init_paths, init_v, init_e)]

    expansions = 0
    while open_list and expansions < max_expansions:
        node = heapq.heappop(open_list)
        expansions += 1

        conflict = _find_first_conflict(node.paths)
        if conflict is None:
            soc, ms = compute_soc_and_makespan(node.paths)
            return MAPFResult(
                algorithm="CBS",
                paths=node.paths,
                success=True,
                sum_of_costs=soc,
                makespan=ms,
                collisions=0,
                runtime_sec=time.perf_counter() - t0,
            )

        ctype, a1, a2, u, v, ct = conflict
        for agent, other_u, other_v in ((a1, u, v), (a2, v, u)):
            new_v = [set(s) for s in node.v_cons]
            new_e = [set(s) for s in node.e_cons]
            if ctype == "vertex":
                new_v[agent].add((u, ct))
            else:
                # Edge conflict: a1 moved u->v at ct, a2 moved v->u at ct
                assert other_v is not None
                new_e[agent].add((other_u, other_v, ct))

            new_path = space_time_astar(
                grid,
                starts[agent],
                goals[agent],
                vertex_constraints=new_v[agent],
                edge_constraints=new_e[agent],
                max_time=max_time,
            )
            if new_path is not None:
                child_paths = list(node.paths)
                child_paths[agent] = new_path
                child_cost, _ = compute_soc_and_makespan(child_paths)
                tie += 1
                heapq.heappush(open_list, _CTNode(child_cost, tie, child_paths, new_v, new_e))

    # Fallback if expansion limit reached
    soc, ms = compute_soc_and_makespan(init_paths)
    return MAPFResult(
        algorithm="CBS",
        paths=init_paths,
        success=False,
        sum_of_costs=soc,
        makespan=ms,
        collisions=count_collisions(init_paths),
        runtime_sec=time.perf_counter() - t0,
    )
