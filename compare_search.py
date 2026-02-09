"""Compare UCS vs A* on randomized warehouse configurations."""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Dict, Iterable, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.colors import ListedColormap

from ucs_pathfinder import ucs_path
from astar_pathfinder import astar_path
from warehouse_env import WarehouseEnv

Position = Tuple[int, int]

@dataclass
class TrialStats:
    """Aggregated statistics for one trial."""
    path_len: int
    nodes_expanded: int
    frontier_max: int
    time_sec: float


@dataclass(frozen=True)
class TraceResult:
    path: List[Position]
    nodes_expanded: int
    frontier_max: int
    expanded_counts: Dict[Position, int]

def run_trials(num_trials: int = 10) -> Dict[str, List[TrialStats]]:
    """
    Run both algorithms on randomized warehouse layouts.
    
    Returns:
        Dictionary with 'ucs' and 'astar' keys, each containing list of TrialStats
    """
    env = WarehouseEnv()
    stats: Dict[str, List[TrialStats]] = {"ucs": [], "astar": []}
    
    for trial in range(num_trials):
        # Generate random layout
        obs = env.reset(randomize=True)
        start = obs["robot_pos"]
        pickup = obs["pickup_pos"]
        dropoff = obs["dropoff_pos"]
        
        if pickup is None or dropoff is None:
            print(f"Trial {trial + 1}: Skipping (no pickup/dropoff)")
            continue
        
        # Run UCS
        ucs_seg1 = ucs_path(env.grid, start, pickup)
        ucs_seg2 = ucs_path(env.grid, pickup, dropoff)
        
        # Run A*
        astar_seg1 = astar_path(env.grid, start, pickup)
        astar_seg2 = astar_path(env.grid, pickup, dropoff)
        
        # Verify path optimality
        ucs_total_len = (len(ucs_seg1.path) - 1) + (len(ucs_seg2.path) - 1)
        astar_total_len = (len(astar_seg1.path) - 1) + (len(astar_seg2.path) - 1)
        
        if ucs_total_len != astar_total_len:
            print(f"WARNING Trial {trial + 1}: Path lengths differ! "
                  f"UCS={ucs_total_len}, A*={astar_total_len}")
        
        # Aggregate statistics
        stats["ucs"].append(TrialStats(
            path_len=ucs_total_len,
            nodes_expanded=ucs_seg1.nodes_expanded + ucs_seg2.nodes_expanded,
            frontier_max=max(ucs_seg1.frontier_max, ucs_seg2.frontier_max),
            time_sec=ucs_seg1.time_sec + ucs_seg2.time_sec,
        ))
        
        stats["astar"].append(TrialStats(
            path_len=astar_total_len,
            nodes_expanded=astar_seg1.nodes_expanded + astar_seg2.nodes_expanded,
            frontier_max=max(astar_seg1.frontier_max, astar_seg2.frontier_max),
            time_sec=astar_seg1.time_sec + astar_seg2.time_sec,
        ))
        
        print(f"Trial {trial + 1}/{num_trials} complete")
    
    return stats

def summary_table(stats: Dict[str, List[TrialStats]]) -> None:
    """Print summary statistics table."""
    print("\n" + "="*70)
    print(f"{'Algorithm':<12} {'Path Length':<15} {'Nodes Expanded':<18} "
          f"{'Max Frontier':<15} {'Time (ms)':<12}")
    print("="*70)
    
    for algo in ["ucs", "astar"]:
        if not stats[algo]:
            continue
            
        path_lens = [s.path_len for s in stats[algo]]
        nodes = [s.nodes_expanded for s in stats[algo]]
        frontiers = [s.frontier_max for s in stats[algo]]
        times = [s.time_sec * 1000 for s in stats[algo]]  # Convert to ms
        
        print(f"{algo.upper():<12} "
              f"{np.mean(path_lens):>7.2f} ± {np.std(path_lens):>5.2f}  "
              f"{np.mean(nodes):>9.2f} ± {np.std(nodes):>6.2f}  "
              f"{np.mean(frontiers):>7.2f} ± {np.std(frontiers):>5.2f}  "
              f"{np.mean(times):>6.3f} ± {np.std(times):>5.3f}")
    
    print("="*70)

def plot_comparison(stats: Dict[str, List[TrialStats]]) -> None:
    """Create bar chart comparing nodes expanded."""
    ucs_nodes = [s.nodes_expanded for s in stats["ucs"]]
    astar_nodes = [s.nodes_expanded for s in stats["astar"]]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    x = np.arange(2)
    means = [np.mean(ucs_nodes), np.mean(astar_nodes)]
    stds = [np.std(ucs_nodes), np.std(astar_nodes)]
    
    bars = ax.bar(x, means, yerr=stds, capsize=5, 
                  color=['#4e79a7', '#f28e2b'], alpha=0.8)
    
    ax.set_ylabel('Nodes Expanded', fontsize=12)
    ax.set_title(f'UCS vs A* Performance ({len(stats["ucs"])} trials)', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['UCS', 'A*'])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mean:.1f}',
                ha='center', va='bottom', fontsize=11)
    
    plt.tight_layout()
    plt.show()


def plot_nodes(stats: Dict[str, List[TrialStats]]) -> None:
    """Bar chart comparing mean nodes expanded between UCS and A*."""
    ucs_nodes = [s.nodes_expanded for s in stats["ucs"]]
    astar_nodes = [s.nodes_expanded for s in stats["astar"]]

    means = [np.mean(ucs_nodes), np.mean(astar_nodes)]
    stds = [np.std(ucs_nodes), np.std(astar_nodes)]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars = ax.bar([0, 1], means, yerr=stds, capsize=5,
                  color=["#4e79a7", "#f28e2b"], alpha=0.85)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["UCS", "A*"])
    ax.set_ylabel("Nodes Expanded", fontsize=12)
    ax.set_title("Mean Nodes Expanded", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    for bar, mean in zip(bars, means):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, height,
                f"{mean:.1f}", ha="center", va="bottom", fontsize=11)

    plt.tight_layout()
    plt.show()


def _neighbors(grid: List[str], pos: Position) -> Iterable[Position]:
    r, c = pos
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if nr < 0 or nc < 0 or nr >= len(grid) or nc >= len(grid[0]):
            continue
        if grid[nr][nc] != "#":
            yield (nr, nc)


def _reconstruct(came_from: Dict[Position, Optional[Position]],
                 goal: Position) -> List[Position]:
    path = [goal]
    current = goal
    while came_from[current] is not None:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def _ucs_trace(grid: List[str], start: Position, goal: Position) -> TraceResult:
    from heapq import heappop, heappush

    frontier: List[Tuple[int, int, Position]] = []
    heappush(frontier, (0, 0, start))

    came_from: Dict[Position, Optional[Position]] = {start: None}
    cost_so_far: Dict[Position, int] = {start: 0}

    nodes_expanded = 0
    frontier_max = 1
    tie = 0
    expanded_counts: Dict[Position, int] = {}

    while frontier:
        frontier_max = max(frontier_max, len(frontier))
        cost, _, current = heappop(frontier)
        nodes_expanded += 1
        expanded_counts[current] = expanded_counts.get(current, 0) + 1

        if current == goal:
            return TraceResult(
                path=_reconstruct(came_from, goal),
                nodes_expanded=nodes_expanded,
                frontier_max=frontier_max,
                expanded_counts=expanded_counts,
            )

        if cost > cost_so_far.get(current, float("inf")):
            continue

        for nxt in _neighbors(grid, current):
            new_cost = cost + 1
            if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                cost_so_far[nxt] = new_cost
                came_from[nxt] = current
                tie += 1
                heappush(frontier, (new_cost, tie, nxt))

    return TraceResult(
        path=[],
        nodes_expanded=nodes_expanded,
        frontier_max=frontier_max,
        expanded_counts=expanded_counts,
    )


def _manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _astar_trace(grid: List[str], start: Position, goal: Position) -> TraceResult:
    from heapq import heappop, heappush

    frontier: List[Tuple[int, int, int, Position]] = []
    h_start = _manhattan(start, goal)
    heappush(frontier, (h_start, 0, 0, start))

    came_from: Dict[Position, Optional[Position]] = {start: None}
    cost_so_far: Dict[Position, int] = {start: 0}

    nodes_expanded = 0
    frontier_max = 1
    tie = 0
    expanded_counts: Dict[Position, int] = {}

    while frontier:
        frontier_max = max(frontier_max, len(frontier))
        _, cost, _, current = heappop(frontier)
        nodes_expanded += 1
        expanded_counts[current] = expanded_counts.get(current, 0) + 1

        if current == goal:
            return TraceResult(
                path=_reconstruct(came_from, goal),
                nodes_expanded=nodes_expanded,
                frontier_max=frontier_max,
                expanded_counts=expanded_counts,
            )

        if cost > cost_so_far.get(current, float("inf")):
            continue

        for nxt in _neighbors(grid, current):
            new_cost = cost + 1
            if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                cost_so_far[nxt] = new_cost
                came_from[nxt] = current
                tie += 1
                priority = new_cost + _manhattan(nxt, goal)
                heappush(frontier, (priority, new_cost, tie, nxt))

    return TraceResult(
        path=[],
        nodes_expanded=nodes_expanded,
        frontier_max=frontier_max,
        expanded_counts=expanded_counts,
    )


def _grid_to_array(grid: List[str]) -> np.ndarray:
    mapping = {"#": 0, ".": 1, "P": 2, "D": 3}
    arr = np.zeros((len(grid), len(grid[0])), dtype=int)
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            arr[r, c] = mapping.get(ch, 1)
    return arr


def _combine_paths(seg1: List[Position], seg2: List[Position]) -> List[Position]:
    if not seg1:
        return seg2
    if not seg2:
        return seg1
    return seg1 + seg2[1:]


def _sum_counts(a: Dict[Position, int], b: Dict[Position, int]) -> Dict[Position, int]:
    merged = dict(a)
    for key, val in b.items():
        merged[key] = merged.get(key, 0) + val
    return merged


def _draw_heatmap(ax: plt.Axes, grid: List[str], counts: Dict[Position, int], title: str) -> None:
    heat = np.full((len(grid), len(grid[0])), np.nan)
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch != "#":
                heat[r, c] = counts.get((r, c), 0)
    im = ax.imshow(heat, cmap="magma", interpolation="nearest")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _setup_grid_axes(ax: plt.Axes, grid: List[str], title: str) -> Tuple[plt.Axes, plt.Line2D, plt.Line2D]:
    arr = _grid_to_array(grid)
    cmap = ListedColormap(["#3b3b3b", "#f7f7f2", "#59a14f", "#e15759"])
    ax.imshow(arr, cmap=cmap, interpolation="nearest")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    path_line, = ax.plot([], [], color="#4e79a7", linewidth=2)
    robot_dot, = ax.plot([], [], "o", color="#f28e2b", markersize=7)
    return ax, path_line, robot_dot


def visualize_sample(seed: int = 7, interval_ms: int = 120) -> None:
    """Animate a single warehouse delivery using UCS pathfinding."""
    env = WarehouseEnv()
    random.seed(seed)
    np.random.seed(seed)
    obs = env.reset(randomize=True)

    start = obs["robot_pos"]
    pickup = obs["pickup_pos"]
    dropoff = obs["dropoff_pos"]

    if pickup is None or dropoff is None:
        print("No pickup or dropoff found in layout.")
        return

    seg1 = ucs_path(env.grid, start, pickup).path
    seg2 = ucs_path(env.grid, pickup, dropoff).path
    path = _combine_paths(seg1, seg2)

    if not path:
        print("UCS could not find a path.")
        return

    fig, ax = plt.subplots(figsize=(6, 5))
    ax, path_line, robot_dot = _setup_grid_axes(ax, env.grid, "UCS Delivery")

    xs, ys = [], []

    def init():
        path_line.set_data([], [])
        robot_dot.set_data([], [])
        return path_line, robot_dot

    def update(frame: int):
        r, c = path[frame]
        ys.append(r)
        xs.append(c)
        path_line.set_data(xs, ys)
        robot_dot.set_data([c], [r])
        return path_line, robot_dot

    animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=len(path),
        interval=interval_ms,
        blit=True,
        repeat=False,
    )

    plt.tight_layout()
    plt.show()


def example_ucs_then_astar(seed: int = 9, interval_ms: int = 120) -> None:
    """Compare UCS and A* on the same layout with heatmaps and animations."""
    env = WarehouseEnv()
    random.seed(seed)
    np.random.seed(seed)
    obs = env.reset(randomize=True)

    start = obs["robot_pos"]
    pickup = obs["pickup_pos"]
    dropoff = obs["dropoff_pos"]

    if pickup is None or dropoff is None:
        print("No pickup or dropoff found in layout.")
        return

    ucs1 = _ucs_trace(env.grid, start, pickup)
    ucs2 = _ucs_trace(env.grid, pickup, dropoff)
    ucs_path_full = _combine_paths(ucs1.path, ucs2.path)
    ucs_counts = _sum_counts(ucs1.expanded_counts, ucs2.expanded_counts)

    astar1 = _astar_trace(env.grid, start, pickup)
    astar2 = _astar_trace(env.grid, pickup, dropoff)
    astar_path_full = _combine_paths(astar1.path, astar2.path)
    astar_counts = _sum_counts(astar1.expanded_counts, astar2.expanded_counts)

    if not ucs_path_full or not astar_path_full:
        print("No path found for one of the algorithms.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    _draw_heatmap(axes[0, 0], env.grid, ucs_counts, "UCS Expansion Heatmap")
    _draw_heatmap(axes[0, 1], env.grid, astar_counts, "A* Expansion Heatmap")

    _, ucs_line, ucs_dot = _setup_grid_axes(axes[1, 0], env.grid, "UCS Path")
    _, astar_line, astar_dot = _setup_grid_axes(axes[1, 1], env.grid, "A* Path")

    ucs_xs, ucs_ys = [], []
    astar_xs, astar_ys = [], []
    max_frames = max(len(ucs_path_full), len(astar_path_full))

    def init():
        ucs_line.set_data([], [])
        ucs_dot.set_data([], [])
        astar_line.set_data([], [])
        astar_dot.set_data([], [])
        return ucs_line, ucs_dot, astar_line, astar_dot

    def update(frame: int):
        if frame < len(ucs_path_full):
            r, c = ucs_path_full[frame]
            ucs_ys.append(r)
            ucs_xs.append(c)
            ucs_line.set_data(ucs_xs, ucs_ys)
            ucs_dot.set_data([c], [r])
        if frame < len(astar_path_full):
            r, c = astar_path_full[frame]
            astar_ys.append(r)
            astar_xs.append(c)
            astar_line.set_data(astar_xs, astar_ys)
            astar_dot.set_data([c], [r])
        return ucs_line, ucs_dot, astar_line, astar_dot

    animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=max_frames,
        interval=interval_ms,
        blit=True,
        repeat=False,
    )

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    print("Running UCS vs A* Comparison...")
    stats = run_trials(num_trials=10)
    summary_table(stats)
    plot_comparison(stats)