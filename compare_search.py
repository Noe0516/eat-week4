
import pandas as pd
import matplotlib.pyplot as plt
from warehouse_env import WarehouseEnv
from ucs_pathfinder import UCSPathfinder
from astar_pathfinder import AStarPathfinder

N_TRIALS = 10


def run_pathfinder(pathfinder, start, pickup, dropoff):
    """
    Run start->pickup and pickup->dropoff.
    Returns combined statistics.
    """

    r1 = pathfinder.search(start, pickup)
    r2 = pathfinder.search(pickup, dropoff)

    if not r1["success"] or not r2["success"]:
        return None

    total_path = r1["path_length"] + r2["path_length"]

    stats = {
        "path_length": total_path,
        "nodes_expanded": r1["nodes_expanded"] + r2["nodes_expanded"],
        "max_frontier": max(r1["max_frontier_size"], r2["max_frontier_size"]),
        "time": r1["computation_time"] + r2["computation_time"],
    }

    return stats


def main():
    env = WarehouseEnv()

    ucs_results = []
    astar_results = []

    for i in range(N_TRIALS):
        obs = env.reset(randomize=True)

        start = obs["robot_pos"]
        pickup = obs["pickup_pos"]
        dropoff = obs["dropoff_pos"]

        ucs = UCSPathfinder(env)
        astar = AStarPathfinder(env)

        ucs_stats = run_pathfinder(ucs, start, pickup, dropoff)
        astar_stats = run_pathfinder(astar, start, pickup, dropoff)

        if ucs_stats is None or astar_stats is None:
            print(f"Trial {i+1}: failed")
            continue

        # Verify optimality
        if ucs_stats["path_length"] != astar_stats["path_length"]:
            print("WARNING: Path lengths differ!")

        ucs_results.append(ucs_stats)
        astar_results.append(astar_stats)

        print(f"Trial {i+1} complete")

    # Convert to DataFrames
    df_ucs = pd.DataFrame(ucs_results)
    df_astar = pd.DataFrame(astar_results)

    print("\n=== UCS Summary ===")
    print(df_ucs.describe())

    print("\n=== A* Summary ===")
    print(df_astar.describe())

    # Bar chart: mean nodes expanded
    means = [
        df_ucs["nodes_expanded"].mean(),
        df_astar["nodes_expanded"].mean()
    ]

    plt.figure()
    plt.bar(["UCS", "A*"], means)
    plt.ylabel("Mean Nodes Expanded")
    plt.title("Mean Nodes Expanded Across 10 Trials")
    plt.tight_layout()
    plt.show()

    # Combined table
    summary = pd.DataFrame({
        "UCS_mean": df_ucs.mean(),
        "A*_mean": df_astar.mean()
    })

    print("\n=== Mean Comparison Table ===")
    print(summary)


if __name__ == "__main__":
    main()
