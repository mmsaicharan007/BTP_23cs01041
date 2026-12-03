"""Generate crisp report figures matching the verified metrics in results/summary.json."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.costs import AffineCost, SteepBottleneckCost
from src.games import StaticCongestionGame, TimeExpandedCongestionGame
from src.graphs import GridMap
from src.planners import cbs_solve, independent_astar, prioritized_planning
from experiments.run_sem1_results import sample_od_pairs

REPORT_ASSETS = ROOT / "report" / "assets"
REPORT_ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 9,
        "figure.dpi": 240,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def active_vertex_overlaps(paths: list[list[tuple[int, int]]]) -> int:
    loads: dict[tuple[tuple[int, int], int], int] = {}
    for p in paths:
        for t in range(1, len(p)):
            key = (p[t], t)
            loads[key] = loads.get(key, 0) + 1
    return sum(max(0, c - 1) for c in loads.values())


def main() -> None:
    grid = GridMap.warehouse_map(width=15, height=11, shelf_rows=2, shelf_cols=3)
    ks = [4, 8, 12, 16, 20]
    steep = SteepBottleneckCost(base=1.0, penalty=3.0, threshold=1)

    ind_socs, pp_socs, brd_socs, cbs_ks, cbs_socs = [], [], [], [], []
    ind_ovls, pp_ovls, brd_ovls = [], [], []

    for k in ks:
        s, g = sample_od_pairs(grid, num_agents=k, seed=100 + k)
        r_ind = independent_astar(grid, s, g, max_time=60)
        r_pp = prioritized_planning(grid, s, g, max_time=60)
        r_cbs = cbs_solve(grid, s, g, max_expansions=1500, max_time=60)
        r_brd = TimeExpandedCongestionGame(grid, s, g, cost_fn=steep, max_time=60).solve_brd(
            max_rounds=25
        )
        ind_socs.append(r_ind.sum_of_costs)
        pp_socs.append(r_pp.sum_of_costs)
        brd_socs.append(sum(max(0, len(p) - 1) for p in r_brd.paths))
        if r_cbs.success:
            cbs_ks.append(k)
            cbs_socs.append(r_cbs.sum_of_costs)
        ind_ovls.append(active_vertex_overlaps(r_ind.paths))
        pp_ovls.append(active_vertex_overlaps(r_pp.paths))
        brd_ovls.append(active_vertex_overlaps(r_brd.paths))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))

    ax = axes[0]
    ax.plot(ks, ind_socs, "o--", label="Independent A*", color="#718096", lw=2)
    ax.plot(ks, pp_socs, "s-", label="Prioritized Planning", color="#38a169", lw=2)
    ax.plot(cbs_ks, cbs_socs, "^-", label="CBS (Optimal Hard MAPF)", color="#2b6cb0", lw=2)
    ax.plot(ks, brd_socs, "D-", label="Time-Expanded BRD (NE)", color="#e53e3e", lw=2.2)
    ax.set_xlabel("Number of Agents (k)")
    ax.set_ylabel("Sum-of-Costs (Total Steps)")
    ax.set_title("Path Cost vs. Agent Density")
    ax.set_xticks(ks)
    ax.legend(frameon=False)

    ax = axes[1]
    x = np.arange(len(ks))
    w = 0.27
    ax.bar(x - w, ind_ovls, w, label="Independent A*", color="#a0aec0")
    ax.bar(x, pp_ovls, w, label="Prioritized Planning", color="#38a169")
    ax.bar(x + w, brd_ovls, w, label="Time-Expanded BRD", color="#e53e3e")
    ax.set_xlabel("Number of Agents (k)")
    ax.set_ylabel("Active Vertex Overlaps")
    ax.set_title("Active Vertex Overlap Elimination")
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_ylim(0, 40)
    ax.legend(frameon=False)

    plt.tight_layout()
    fig.savefig(REPORT_ASSETS / "fig3_mapf_vs_brd_report.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated report/assets/fig3_mapf_vs_brd_report.png")

    # Crisp non-blurry Warehouse Heatmap (nearest interpolation + gridlines)
    cost_fn = AffineCost(a=0.8, b=1.0)
    static_g = grid.to_static_graph(cost_fn)
    s20, g20 = sample_od_pairs(grid, num_agents=20, seed=11)
    game = StaticCongestionGame(static_g, list(zip(s20, g20)))
    init_paths = game.initial_free_flow_paths()
    init_loads = game.compute_loads(init_paths)
    res_reg = game.solve_brd(schedule="regret", max_iters=600)

    def node_load_grid(loads: dict[tuple[tuple[int, int], tuple[int, int]], int]) -> np.ndarray:
        arr = np.zeros((grid.height, grid.width), dtype=float)
        for (_, v), cnt in loads.items():
            arr[v[0], v[1]] += cnt
        for r, c in grid.obstacles:
            arr[r, c] = np.nan
        return arr

    arr_init = node_load_grid(init_loads)
    arr_ne = node_load_grid(res_reg.edge_loads)
    vmax = max(np.nanmax(arr_init), np.nanmax(arr_ne))

    fig2, axes2 = plt.subplots(1, 2, figsize=(9.8, 3.6), dpi=300)
    fig2.subplots_adjust(wspace=0.12)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#1A2744")

    for ax2, arr, title in [
        (axes2[0], arr_init, f"Free-Flow Paths (SC = {game.social_cost(init_paths):.1f})"),
        (axes2[1], arr_ne, f"BRD Nash Equilibrium (SC = {res_reg.social_cost:.1f})"),
    ]:
        im = ax2.imshow(arr, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        ax2.set_title(title, fontsize=11.5, fontweight="bold")
        ax2.set_xticks(np.arange(-0.5, grid.width, 1), minor=True)
        ax2.set_yticks(np.arange(-0.5, grid.height, 1), minor=True)
        ax2.grid(which="minor", color="#cbd5e0", linestyle="-", linewidth=0.5)
        ax2.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

    fig2.colorbar(im, ax=axes2.ravel().tolist(), shrink=0.85, label="Incoming Agent Load")
    fig2.savefig(REPORT_ASSETS / "fig4_warehouse_congestion_crisp.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print("Generated report/assets/fig4_warehouse_congestion_crisp.png")


if __name__ == "__main__":
    main()
