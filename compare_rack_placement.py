"""Compare local search algorithms on warehouse rack placement."""
import random
import numpy as np
from typing import Dict, List
import matplotlib.pyplot as plt

from warehouse_env_racks import RackState
from local_search_agents import HillClimber, SimulatedAnnealing, GeneticAlgorithm

def run_comparison(num_runs: int = 20, seed: int = 42) -> Dict:
    """
    Run all algorithms on multiple random initial states.
    
    Returns:
        Dictionary with results from all algorithms.
    """
    random.seed(seed)
    np.random.seed(seed)
    
    results = {
        'hill_climbing': {
            'best_values': [],
            'convergence_histories': [],
            'best_state': None,
        },
        'simulated_annealing': {
            'best_values': [],
            'convergence_histories': [],
            'best_state': None,
        },
        'genetic_algorithm': {
            'best_values': [],
            'convergence_histories': [],
            'best_state': None,
        },
    }
    
    print(f"Running {num_runs} trials with 3 algorithms...")
    print("-" * 70)
    
    for trial in range(num_runs):
        # Random initial state
        initial_state = RackState()
        
        # Hill Climbing
        hc = HillClimber(initial_state.copy(), max_iterations=200)
        hc_best, hc_history = hc.optimize()
        results['hill_climbing']['best_values'].append(hc_best.objective_function())
        results['hill_climbing']['convergence_histories'].append(hc_history)
        
        if (results['hill_climbing']['best_state'] is None or
            hc_best.objective_function() < results['hill_climbing']['best_state'].objective_function()):
            results['hill_climbing']['best_state'] = hc_best.copy()
        
        # Simulated Annealing
        sa = SimulatedAnnealing(initial_state.copy(),
                               initial_temp=250.0,
                               cooling_rate=0.995,
                               max_iterations=2200)
        sa_best, sa_history = sa.optimize()
        results['simulated_annealing']['best_values'].append(sa_best.objective_function())
        results['simulated_annealing']['convergence_histories'].append(sa_history)
        
        if (results['simulated_annealing']['best_state'] is None or
            sa_best.objective_function() < results['simulated_annealing']['best_state'].objective_function()):
            results['simulated_annealing']['best_state'] = sa_best.copy()
        
        # Genetic Algorithm
        ga = GeneticAlgorithm(population_size=30,
                            mutation_rate=0.2,
                            max_generations=60)
        ga_best, ga_history = ga.optimize()
        results['genetic_algorithm']['best_values'].append(ga_best.objective_function())
        results['genetic_algorithm']['convergence_histories'].append(ga_history)
        
        if (results['genetic_algorithm']['best_state'] is None or
            ga_best.objective_function() < results['genetic_algorithm']['best_state'].objective_function()):
            results['genetic_algorithm']['best_state'] = ga_best.copy()
        
        if (trial + 1) % 5 == 0:
            print(f"Completed {trial + 1}/{num_runs} trials")
    
    print("-" * 70)
    return results

def print_summary_statistics(results: Dict) -> None:
    """Print summary statistics for all algorithms."""
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    
    for algorithm_name, data in results.items():
        best_values = np.array(data['best_values'])
        print(f"\n{algorithm_name.replace('_', ' ').title()}:")
        print(f"  Mean objective value:    {best_values.mean():.4f}")
        print(f"  Std deviation:           {best_values.std():.4f}")
        print(f"  Min (best) objective:    {best_values.min():.4f}")
        print(f"  Max (worst) objective:   {best_values.max():.4f}")
        print(f"  Best solution found:     {data['best_state'].objective_function():.4f}")

def average_convergence_history(convergence_histories: List[List[float]]) -> List[float]:
    """Average convergence histories, padding shorter ones."""
    max_length = max(len(h) for h in convergence_histories)
    
    # Pad histories with last value
    padded = []
    for history in convergence_histories:
        if len(history) < max_length:
            padded.append(history + [history[-1]] * (max_length - len(history)))
        else:
            padded.append(history)
    
    return np.mean(padded, axis=0).tolist()

def plot_convergence(results: Dict) -> None:
    """Plot averaged convergence curves."""
    plt.figure(figsize=(10, 6))
    
    colors = {'hill_climbing': '#1f77b4', 'simulated_annealing': '#ff7f0e', 'genetic_algorithm': '#2ca02c'}
    
    for algo_name, data in results.items():
        avg_history = average_convergence_history(data['convergence_histories'])
        label = algo_name.replace('_', ' ').title()
        plt.plot(avg_history, linewidth=2, label=label, alpha=0.8, color=colors[algo_name])
    
    plt.xlabel('Iteration / Generation', fontsize=12)
    plt.ylabel('Objective Function Value', fontsize=12)
    plt.title('Average Convergence Curves (20 runs)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_final_comparison(results: Dict) -> None:
    """Bar chart comparing final objective values."""
    algo_names = [name.replace('_', ' ').title() for name in results.keys()]
    means = [np.mean(data['best_values']) for data in results.values()]
    stds = [np.std(data['best_values']) for data in results.values()]
    
    plt.figure(figsize=(8, 5))
    bars = plt.bar(algo_names, means, yerr=stds, capsize=5, 
                   color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.8)
    
    plt.ylabel('Objective Value (Lower is Better)', fontsize=12)
    plt.title('Algorithm Comparison (20 runs)', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{mean:.2f}', ha='center', va='bottom', fontsize=11)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    results = run_comparison(num_runs=20, seed=42)
    print_summary_statistics(results)
    plot_convergence(results)
    plot_final_comparison(results)
    
    print("\n" + "=" * 70)
    print("BEST SOLUTIONS FOUND")
    print("=" * 70)
    for algo_name, data in results.items():
        print(f"{algo_name.replace('_', ' ').title()}: {data['best_state'].objective_function():.4f}")