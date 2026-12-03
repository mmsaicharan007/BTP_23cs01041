"""Run Semester 1 verification & benchmark experiments and export poster-ready figures."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.costs import AffineCost, MarginalCostWrapper, SteepBottleneckCost
from src.games import StaticCongestionGame, TimeExpandedCongestionGame
from src.graphs import GridMap, build_braess_network, build_pigou_network
from src.planners import cbs_solve, independent_astar, prioritized_planning

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.fontsize": 9.5,
        "figure.dpi": 240,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def sample_od_pairs(
    grid: GridMap, num_agents: int, seed: int = 7
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    rng = random.Random(seed)
    free_cells = [
        (r, c)
        for r in range(grid.height)
        for c in range(grid.width)
        if grid.passable((r, c))
    ]
    # Left-side starts -> Right-side goals to induce realistic central aisle congestion
    left_cells = [p for p in free_cells if p[1] <= 3]
    right_cells = [p for p in free_cells if p[1] >= grid.width - 4]
    rng.shuffle(left_cells)
    rng.shuffle(right_cells)
    if num_agents <= len(left_cells) and num_agents <= len(right_cells):
        return left_cells[:num_agents], right_cells[:num_agents]
    chosen = rng.sample(free_cells, 2 * num_agents)
    return chosen[:num_agents], chosen[num_agents:]


def run_pigou_and_braess() -> Dict[str, object]:
    n = 40
    # 1. Pigou
    pigou_g = build_pigou_network(num_agents=n)
    pigou_od = [("s", "t")] * n
    pigou_ne = StaticCongestionGame(pigou_g, pigou_od).solve_brd(schedule="round_robin")
    pigou_mc = {e: MarginalCostWrapper(fn) for e, fn in pigou_g.edge_costs.items()}
    pigou_so_res = StaticCongestionGame(pigou_g, pigou_od, cost_override=pigou_mc).solve_brd(
        schedule="round_robin"
    )
    # Evaluate true social cost of SO paths under original cost_map
    pigou_base = StaticCongestionGame(pigou_g, pigou_od)
    pigou_so_cost = pigou_base.social_cost(pigou_so_res.paths)
    pigou_poa = pigou_ne.social_cost / pigou_so_cost

    # 2. Braess
    braess_no = build_braess_network(num_agents=n, include_shortcut=False)
    braess_yes = build_braess_network(num_agents=n, include_shortcut=True)
    braess_od = [("s", "t")] * n
    ne_no = StaticCongestionGame(braess_no, braess_od).solve_brd(schedule="round_robin")
    ne_yes = StaticCongestionGame(braess_yes, braess_od).solve_brd(schedule="round_robin")

    # Social optimum with shortcut (marginal cost)
    braess_mc = {e: MarginalCostWrapper(fn) for e, fn in braess_yes.edge_costs.items()}
    so_yes_res = StaticCongestionGame(braess_yes, braess_od, cost_override=braess_mc).solve_brd(
        schedule="round_robin"
    )
    so_yes_cost = StaticCongestionGame(braess_yes, braess_od).social_cost(so_yes_res.paths)

    # Plot Fig 1
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))

    # Left: Pigou
    ax = axes[0]
    labels = ["Social Optimum\n(Marginal Pricing)", "Nash Equilibrium\n(Selfish BRD)"]
    vals = [pigou_so_cost / n, pigou_ne.social_cost / n]
    bars = ax.bar(labels, vals, color=["#2b6cb0", "#e53e3e"], width=0.52)
    ax.set_ylabel("Avg. Per-Agent Cost")
    ax.set_title(f"Pigou's Network (N={n}, PoA={pigou_poa:.3f})")
    ax.set_ylim(0, max(vals) * 1.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", fontweight="bold")

    # Right: Braess
    ax = axes[1]
    labels2 = ["No Shortcut\n(NE)", "With Shortcut\n(SO)", "With Shortcut\n(NE - Paradox)"]
    vals2 = [ne_no.social_cost / n, so_yes_cost / n, ne_yes.social_cost / n]
    bars2 = ax.bar(labels2, vals2, color=["#38a169", "#2b6cb0", "#dd6b20"], width=0.55)
    ax.set_ylabel("Avg. Per-Agent Cost")
    ax.set_title(f"Braess's Paradox (N={n}, PoA={ne_yes.social_cost / so_yes_cost:.3f})")
    ax.set_ylim(0, max(vals2) * 1.22)
    for b, v in zip(bars2, vals2):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.3f}", ha="center", fontweight="bold")

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "fig1_braess_pigou.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "pigou_ne_avg": pigou_ne.social_cost / n,
        "pigou_so_avg": pigou_so_cost / n,
        "pigou_poa": pigou_poa,
        "braess_no_shortcut_ne_avg": ne_no.social_cost / n,
        "braess_with_shortcut_ne_avg": ne_yes.social_cost / n,
        "braess_with_shortcut_so_avg": so_yes_cost / n,
        "braess_poa": ne_yes.social_cost / so_yes_cost,
    }


def run_potential_convergence() -> Dict[str, object]:
    grid = GridMap.warehouse_map(width=15, height=11, shelf_rows=2, shelf_cols=3)
    cost_fn = AffineCost(a=0.8, b=1.0)
    static_g = grid.to_static_graph(cost_fn)
    starts, goals = sample_od_pairs(grid, num_agents=20, seed=11)
    od_pairs = list(zip(starts, goals))

    game = StaticCongestionGame(static_g, od_pairs)
    res_rr = game.solve_brd(schedule="round_robin", max_iters=600)
    res_rand = game.solve_brd(schedule="random", max_iters=600, seed=42)
    res_reg = game.solve_brd(schedule="regret", max_iters=600)

    # Marginal-cost Social Optimum estimate
    mc_map = {e: MarginalCostWrapper(fn) for e, fn in static_g.edge_costs.items()}
    so_res = StaticCongestionGame(static_g, od_pairs, cost_override=mc_map).solve_brd(
        schedule="regret", max_iters=600
    )
    so_cost = game.social_cost(so_res.paths)

    # Plot Fig 2: Potential & Social Cost convergence
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))

    ax = axes[0]
    ax.plot(res_rr.history.potentials, label=f"Round-Robin ({res_rr.history.accepted_moves} moves)", lw=2.2, color="#2b6cb0")
    ax.plot(res_rand.history.potentials, label=f"Random ({res_rand.history.accepted_moves} moves)", lw=2.0, ls="--", color="#805ad5")
    ax.plot(res_reg.history.potentials, label=f"Regret-Ordered ({res_reg.history.accepted_moves} moves)", lw=2.2, color="#38a169")
    ax.set_xlabel("Accepted Best-Response Moves")
    ax.set_ylabel("Rosenthal Potential $\\Phi(P)$")
    ax.set_title("Monotonic Descent of Potential $\\Phi(P)$")
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(res_rr.history.social_costs, label="Round-Robin SC", lw=2.2, color="#e53e3e")
    ax.plot(res_reg.history.social_costs, label="Regret-Ordered SC", lw=2.2, color="#dd6b20")
    ax.axhline(so_cost, color="#2b6cb0", ls=":", lw=1.8, label=f"Social Opt. ({so_cost:.1f})")
    ax.set_xlabel("Accepted Best-Response Moves")
    ax.set_ylabel("Social Cost $SC(P)$")
    ax.set_title("Social Cost Trajectory ($N=20$, Warehouse)")
    ax.legend(frameon=False)

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "fig2_potential_convergence.png", bbox_inches="tight")
    plt.close(fig)

    # Plot Fig 4: Warehouse Congestion Heatmap (Free-Flow vs BRD NE)
    init_paths = game.initial_free_flow_paths()
    init_loads = game.compute_loads(init_paths)

    def node_load_grid(loads: Dict[Tuple[Tuple[int, int], Tuple[int, int]], int]) -> np.ndarray:
        arr = np.zeros((grid.height, grid.width), dtype=float)
        for (_, v), cnt in loads.items():
            arr[v[0], v[1]] += cnt
        for r, c in grid.obstacles:
            arr[r, c] = np.nan
        return arr

    arr_init = node_load_grid(init_loads)
    arr_ne = node_load_grid(res_reg.edge_loads)
    vmax = max(np.nanmax(arr_init), np.nanmax(arr_ne))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
    fig.subplots_adjust(wspace=0.16)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#2d3748")

    for ax, arr, title in [
        (axes[0], arr_init, f"Free-Flow Paths\n(Social Cost = {game.social_cost(init_paths):.1f})"),
        (axes[1], arr_ne, f"BRD Nash Equilibrium\n(Social Cost = {res_reg.social_cost:.1f})"),
    ]:
        im = ax.imshow(arr, cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=11.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Incoming Agent Load")
    fig.savefig(RESULTS_DIR / "fig4_warehouse_congestion.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "warehouse_agents": 20,
        "initial_sc": game.social_cost(init_paths),
        "ne_rr_sc": res_rr.social_cost,
        "ne_regret_sc": res_reg.social_cost,
        "so_est_sc": so_cost,
        "empirical_poa": res_reg.social_cost / so_cost,
        "moves_rr": res_rr.history.accepted_moves,
        "moves_rand": res_rand.history.accepted_moves,
        "moves_regret": res_reg.history.accepted_moves,
        "all_converged": res_rr.history.converged and res_rand.history.converged and res_reg.history.converged,
    }


def run_mapf_vs_brd_benchmark() -> Dict[str, object]:
    grid = GridMap.warehouse_map(width=15, height=11, shelf_rows=2, shelf_cols=3)
    agent_counts = [4, 8, 12, 16, 20]
    cost_fn = SteepBottleneckCost(base=1.0, penalty=3.0, threshold=1)

    records: List[Dict[str, object]] = []
    for k in agent_counts:
        starts, goals = sample_od_pairs(grid, num_agents=k, seed=100 + k)
        res_ind = independent_astar(grid, starts, goals, max_time=60)
        res_pp = prioritized_planning(grid, starts, goals, max_time=60)
        res_cbs = cbs_solve(grid, starts, goals, max_expansions=1500, max_time=60)
        res_brd = TimeExpandedCongestionGame(
            grid, starts, goals, cost_fn=cost_fn, max_time=60
        ).solve_brd(max_rounds=25)

        brd_soc = sum(max(0, len(p) - 1) for p in res_brd.paths)
        records.append(
            {
                "k": k,
                "ind_soc": res_ind.sum_of_costs,
                "ind_col": res_ind.collisions,
                "pp_soc": res_pp.sum_of_costs,
                "pp_col": res_pp.collisions,
                "pp_ms": res_pp.runtime_sec * 1000,
                "cbs_success": res_cbs.success,
                "cbs_soc": res_cbs.sum_of_costs if res_cbs.success else None,
                "cbs_ms": res_cbs.runtime_sec * 1000,
                "brd_soc": brd_soc,
                "brd_col": res_brd.collisions,
                "brd_ms": res_brd.runtime_sec * 1000,
            }
        )

    # Plot Fig 3
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
    ks = [r["k"] for r in records]

    ax = axes[0]
    ax.plot(ks, [r["ind_soc"] for r in records], "o--", label="Independent A*", color="#718096", lw=2)
    ax.plot(ks, [r["pp_soc"] for r in records], "s-", label="Prioritized Planning", color="#38a169", lw=2)
    cbs_ks = [r["k"] for r in records if r["cbs_success"]]
    cbs_socs = [r["cbs_soc"] for r in records if r["cbs_success"]]
    ax.plot(cbs_ks, cbs_socs, "^-", label="CBS (Optimal Hard MAPF)", color="#2b6cb0", lw=2)
    ax.plot(ks, [r["brd_soc"] for r in records], "D-", label="Time-Expanded BRD (NE)", color="#e53e3e", lw=2.2)
    ax.set_xlabel("Number of Agents ($k$)")
    ax.set_ylabel("Sum-of-Costs (Total Steps)")
    ax.set_title("Path Cost vs. Agent Density")
    ax.set_xticks(ks)
    ax.legend(frameon=False)

    ax = axes[1]
    width = 0.28
    x = np.arange(len(ks))
    ax.bar(x - width, [r["ind_col"] for r in records], width, label="Independent A*", color="#a0aec0")
    ax.bar(x, [r["brd_col"] for r in records], width, label="Time-Expanded BRD", color="#e53e3e")
    ax.bar(x + width, [r["pp_col"] for r in records], width, label="Prioritized Planning", color="#38a169")
    ax.set_xlabel("Number of Agents ($k$)")
    ax.set_ylabel("Vertex/Edge Overlaps")
    ax.set_title("Congestion / Collision Reduction via BRD")
    ax.set_xticks(x)
    ax.set_xticklabels(ks)
    ax.legend(frameon=False)

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "fig3_mapf_vs_brd.png", bbox_inches="tight")
    plt.close(fig)

    return {"sweep": records}


def main() -> None:
    summary = {
        "exp1_theory": run_pigou_and_braess(),
        "exp2_warehouse_static": run_potential_convergence(),
        "exp3_mapf_vs_brd": run_mapf_vs_brd_benchmark(),
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
