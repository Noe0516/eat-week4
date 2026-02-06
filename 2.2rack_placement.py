import numpy as np
import matplotlib.pyplot as plt

from rack_placement import RackPlacement

N_RUNS = 20


def pad_histories(histories):
    """
    Pad histories to same length for averaging
    """
    max_len = max(len(h) for h in histories)
    padded = []

    for h in histories:
        last = h[-1]
        padded.append(h + [last] * (max_len - len(h)))

    return np.array(padded)


def run_algorithm(problem, algo_name):
    histories = []
    best_value = float("inf")
    best_state = None

    for i in range(N_RUNS):
        if algo_name == "hc":
            result = problem.hill_climbing()
        elif algo_name == "sa":
            result = problem.simulated_annealing()
        elif algo_name == "ga":
            result = problem.genetic_algorithm()
        else:
            raise ValueError("Unknown algorithm")

        histories.append(result["history"])

        if result["best_value"] < best_value:
            best_value = result["best_value"]
            best_state = result["best_state"]

        print(f"{algo_name.upper()} run {i+1}/{N_RUNS} complete")

    histories = pad_histories(histories)
    mean_history = histories.mean(axis=0)

    return mean_history, best_state, best_value


def main():
    problem = RackPlacement()

    print("Running 20 trials per algorithm...\n")

    hc_hist, hc_state, hc_val = run_algorithm(problem, "hc")
    sa_hist, sa_state, sa_val = run_algorithm(problem, "sa")
    ga_hist, ga_state, ga_val = run_algorithm(problem, "ga")

    # Convergence plot
    plt.figure()
    plt.plot(hc_hist, label="Hill Climbing")
    plt.plot(sa_hist, label="Simulated Annealing")
    plt.plot(ga_hist, label="Genetic Algorithm")
    plt.xlabel("Iteration / Generation")
    plt.ylabel("Objective Value")
    plt.title("Average Convergence Over 20 Runs")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\nBest Objective Values:")
    print(f"Hill Climbing: {hc_val:.2f}")
    print(f"Simulated Annealing: {sa_val:.2f}")
    print(f"Genetic Algorithm: {ga_val:.2f}")

    # Visualize best layouts
    problem.visualize_layout(hc_state, "Hill Climbing Best Layout")
    plt.show()

    problem.visualize_layout(sa_state, "Simulated Annealing Best Layout")
    plt.show()

    problem.visualize_layout(ga_state, "Genetic Algorithm Best Layout")
    plt.show()


if __name__ == "__main__":
    main()
