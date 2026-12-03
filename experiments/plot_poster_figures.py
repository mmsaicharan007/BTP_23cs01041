"""Generate strictly 3-color (#1A2744, #F5F7FA, #4A90D9) vector SVG figures for the 42x21 poster."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.costs import AffineCost, MarginalCostWrapper, SteepBottleneckCost
from src.games import StaticCongestionGame, TimeExpandedCongestionGame
from src.graphs import GridMap, build_braess_network, build_pigou_network
from src.planners import cbs_solve, independent_astar, prioritized_planning
from experiments.run_sem1_results import sample_od_pairs

BURGUNDY = "#1A2744"
WARM_WHITE = "#F5F7FA"
MUTED_ROSE = "#4A90D9"

POSTER_ASSETS = ROOT / "poster" / "assets"
POSTER_ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": BURGUNDY,
        "axes.labelcolor": BURGUNDY,
        "axes.edgecolor": BURGUNDY,
        "xtick.color": BURGUNDY,
        "ytick.color": BURGUNDY,
        "axes.facecolor": WARM_WHITE,
        "figure.facecolor": WARM_WHITE,
        "savefig.facecolor": WARM_WHITE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.1,
        "svg.fonttype": "path",
    }
)


def make_theory_figure() -> None:
    n = 40
    pigou_g = build_pigou_network(num_agents=n)
    pigou_od = [("s", "t")] * n
    pigou_ne = StaticCongestionGame(pigou_g, pigou_od).solve_brd(schedule="round_robin")
    pigou_mc = {e: MarginalCostWrapper(fn) for e, fn in pigou_g.edge_costs.items()}
    pigou_so = StaticCongestionGame(pigou_g, pigou_od).social_cost(
        StaticCongestionGame(pigou_g, pigou_od, cost_override=pigou_mc).solve_brd("round_robin").paths
    )

    braess_no = build_braess_network(num_agents=n, include_shortcut=False)
    braess_yes = build_braess_network(num_agents=n, include_shortcut=True)
    braess_od = [("s", "t")] * n
    ne_no = StaticCongestionGame(braess_no, braess_od).solve_brd("round_robin")
    ne_yes = StaticCongestionGame(braess_yes, braess_od).solve_brd("round_robin")
    braess_mc = {e: MarginalCostWrapper(fn) for e, fn in braess_yes.edge_costs.items()}
    so_yes = StaticCongestionGame(braess_yes, braess_od).social_cost(
        StaticCongestionGame(braess_yes, braess_od, cost_override=braess_mc).solve_brd("round_robin").paths
    )

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.25))

    # Pigou
    ax = axes[0]
    vals1 = [pigou_so / n, pigou_ne.social_cost / n]
    bars1 = ax.bar(
        ["Social Opt.\n(Tolled)", "Nash Eq.\n(Selfish)"],
        vals1,
        color=[BURGUNDY, MUTED_ROSE],
        edgecolor=BURGUNDY,
        linewidth=1.1,
        width=0.52,
    )
    ax.set_ylabel("Avg. Agent Cost")
    ax.set_title("Pigou's Network (PoA = 1.333)", fontsize=11, fontweight="bold", pad=8)
    ax.set_ylim(0, 1.32)
    for b, v in zip(bars1, vals1):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.04,
            f"{v:.3f}",
            ha="center",
            fontsize=10,
            fontweight="bold",
            color=BURGUNDY,
        )

    # Braess
    ax = axes[1]
    vals2 = [ne_no.social_cost / n, so_yes / n, ne_yes.social_cost / n]
    bars2 = ax.bar(
        ["No Shortcut\n(NE)", "Shortcut\n(SO)", "Shortcut\n(NE Paradox)"],
        vals2,
        color=[BURGUNDY, BURGUNDY, MUTED_ROSE],
        edgecolor=BURGUNDY,
        linewidth=1.1,
        hatch=["", "//", ""],
        width=0.54,
    )
    ax.set_ylabel("Avg. Agent Cost")
    ax.set_title("Braess's Paradox (N = 40, +33.3% Cost)", fontsize=11, fontweight="bold", pad=8)
    ax.set_ylim(0, 2.48)
    for b, v in zip(bars2, vals2):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.05,
            f"{v:.3f}",
            ha="center",
            fontsize=10,
            fontweight="bold",
            color=BURGUNDY,
        )

    plt.tight_layout(w_pad=2.2)
    fig.savefig(POSTER_ASSETS / "poster_fig_theory.svg", format="svg", bbox_inches="tight")
    plt.close(fig)


def _active_vertex_overlaps(paths: list[list[tuple[int, int]]]) -> int:
    loads: dict[tuple[tuple[int, int], int], int] = {}
    for p in paths:
        for t in range(1, len(p)):
            key = (p[t], t)
            loads[key] = loads.get(key, 0) + 1
    return sum(max(0, c - 1) for c in loads.values())


def make_convergence_and_mapf_figure() -> None:
    grid = GridMap.warehouse_map(width=15, height=11, shelf_rows=2, shelf_cols=3)
    cost_fn = AffineCost(a=0.8, b=1.0)
    static_g = grid.to_static_graph(cost_fn)
    starts, goals = sample_od_pairs(grid, num_agents=20, seed=11)
    game = StaticCongestionGame(static_g, list(zip(starts, goals)))

    res_rr = game.solve_brd(schedule="round_robin", max_iters=600)
    res_rand = game.solve_brd(schedule="random", max_iters=600, seed=42)
    res_reg = game.solve_brd(schedule="regret", max_iters=600)

    agent_counts = [4, 8, 12, 16, 20]
    steep = SteepBottleneckCost(base=1.0, penalty=3.0, threshold=1)
    ind_cols, pp_cols, brd_cols = [], [], []
    ind_socs, pp_socs, brd_socs, cbs_ks, cbs_socs = [], [], [], [], []
    for k in agent_counts:
        s_k, g_k = sample_od_pairs(grid, num_agents=k, seed=100 + k)
        r_ind = independent_astar(grid, s_k, g_k, max_time=60)
        r_pp = prioritized_planning(grid, s_k, g_k, max_time=60)
        r_cbs = cbs_solve(grid, s_k, g_k, max_expansions=1500, max_time=60)
        r_brd = TimeExpandedCongestionGame(grid, s_k, g_k, cost_fn=steep, max_time=60).solve_brd(
            max_rounds=25
        )
        ind_cols.append(_active_vertex_overlaps(r_ind.paths))
        pp_cols.append(_active_vertex_overlaps(r_pp.paths))
        brd_cols.append(_active_vertex_overlaps(r_brd.paths))
        ind_socs.append(r_ind.sum_of_costs)
        pp_socs.append(r_pp.sum_of_costs)
        brd_socs.append(sum(max(0, len(p) - 1) for p in r_brd.paths))
        if r_cbs.success:
            cbs_ks.append(k)
            cbs_socs.append(r_cbs.sum_of_costs)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.3))

    # Left: Rosenthal Potential descent
    ax = axes[0]
    ax.plot(
        res_reg.history.potentials,
        color=BURGUNDY,
        lw=2.3,
        marker="o",
        markersize=4,
        label=f"Regret-Ordered ({res_reg.history.accepted_moves} moves)",
    )
    ax.plot(
        res_rr.history.potentials,
        color=MUTED_ROSE,
        lw=2.3,
        marker="s",
        markersize=4,
        label=f"Round-Robin ({res_rr.history.accepted_moves} moves)",
    )
    ax.plot(
        res_rand.history.potentials,
        color=BURGUNDY,
        lw=1.7,
        ls="--",
        label=f"Random ({res_rand.history.accepted_moves} moves)",
    )
    ax.set_xlabel("Accepted Best-Response Moves")
    ax.set_ylabel("Rosenthal Potential Φ(P)")
    ax.set_title("Monotonic Potential Descent (N = 20)", fontsize=11, fontweight="bold", pad=8)
    leg = ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    for txt in leg.get_texts():
        txt.set_color(BURGUNDY)

    # Right: Vertex/Edge Overlaps across agent counts
    ax = axes[1]
    x = np.arange(len(agent_counts))
    w = 0.27
    ax.bar(
        x - w,
        ind_cols,
        width=w,
        color=MUTED_ROSE,
        edgecolor=BURGUNDY,
        linewidth=1.0,
        label="Independent A*",
    )
    ax.bar(
        x,
        pp_cols,
        width=w,
        color=WARM_WHITE,
        edgecolor=BURGUNDY,
        linewidth=1.1,
        hatch="///",
        label="Prioritized Plan.",
    )
    ax.bar(
        x + w,
        brd_cols,
        width=w,
        color=BURGUNDY,
        edgecolor=BURGUNDY,
        linewidth=1.0,
        label="Time-Exp. BRD (0)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in agent_counts])
    ax.set_xlabel("Number of Agents (k)")
    ax.set_ylabel("Active Vertex Overlaps")
    ax.set_title("Warehouse Vertex Overlap Elimination", fontsize=11, fontweight="bold", pad=8)
    ax.set_ylim(0, 40)
    leg2 = ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for txt in leg2.get_texts():
        txt.set_color(BURGUNDY)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(POSTER_ASSETS / "poster_fig_results.svg", format="svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_theory_figure()
    make_convergence_and_mapf_figure()
    print("Generated strict 3-color SVG figures in", POSTER_ASSETS)
