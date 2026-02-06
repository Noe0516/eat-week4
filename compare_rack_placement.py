"""
Compare Local Search Algorithms for Rack Placement
Runs hill-climbing, simulated annealing, and genetic algorithm
with 20 random initial states and visualizes results
"""

import numpy as np
import matplotlib.pyplot as plt
from rack_placement import RackPlacement
import pandas as pd
from matplotlib.gridspec import GridSpec


def run_comparison(num_trials: int = 20):
    """
    Run all three algorithms with multiple random initial states
    
    Args:
        num_trials: Number of random initial states to test
        
    Returns:
        Dictionary with all results
    """
    problem = RackPlacement(grid_size=20, num_racks=20, depot_pos=(0, 0), 
                           congestion_weight=2.0)
    
    results = {
        'trial': [],
        'algorithm': [],
        'initial_value': [],
        'final_value': [],
        'improvement': [],
        'iterations': [],
        'history': []
    }
    
    # Store best runs for visualization
    best_runs = {
        'Hill Climbing': None,
        'Simulated Annealing': None,
        'Genetic Algorithm': None
    }
    best_values = {
        'Hill Climbing': float('inf'),
        'Simulated Annealing': float('inf'),
        'Genetic Algorithm': float('inf')
    }
    
    print("Running Local Search Algorithm Comparison")
    print("=" * 70)
    print("Problem: Place 20 storage racks in 20x20 grid")
    print("Depot at (0,0), Congestion weight: 2.0")
    print(f"Running {num_trials} trials with random initial states")
    print("=" * 70)
    
    for trial in range(num_trials):
        print(f"\nTrial {trial + 1}/{num_trials}")
        print("-" * 70)
        
        # Generate random initial state (same for all algorithms)
        initial_state = problem.generate_random_state()
        initial_value = problem.objective_function(initial_state)
        
        print(f"Initial objective value: {initial_value:.2f}")
        
        # 1. Hill Climbing
        print("  Running Hill Climbing...")
        result_hc = problem.hill_climbing(max_iterations=1000, 
                                         initial_state=initial_state)
        
        results['trial'].append(trial)
        results['algorithm'].append('Hill Climbing')
        results['initial_value'].append(initial_value)
        results['final_value'].append(result_hc['best_value'])
        results['improvement'].append(initial_value - result_hc['best_value'])
        results['iterations'].append(result_hc['iterations'])
        results['history'].append(result_hc['history'])
        
        print(f"    Final: {result_hc['best_value']:.2f}, " +
              f"Improvement: {initial_value - result_hc['best_value']:.2f}, " +
              f"Iterations: {result_hc['iterations']}")
        
        # Track best run
        if result_hc['best_value'] < best_values['Hill Climbing']:
            best_values['Hill Climbing'] = result_hc['best_value']
            best_runs['Hill Climbing'] = result_hc
        
        # 2. Simulated Annealing
        print("  Running Simulated Annealing...")
        result_sa = problem.simulated_annealing(max_iterations=5000,
                                               initial_temp=100.0,
                                               cooling_rate=0.995,
                                               initial_state=initial_state)
        
        results['trial'].append(trial)
        results['algorithm'].append('Simulated Annealing')
        results['initial_value'].append(initial_value)
        results['final_value'].append(result_sa['best_value'])
        results['improvement'].append(initial_value - result_sa['best_value'])
        results['iterations'].append(result_sa['iterations'])
        results['history'].append(result_sa['history'])
        
        print(f"    Final: {result_sa['best_value']:.2f}, " +
              f"Improvement: {initial_value - result_sa['best_value']:.2f}, " +
              f"Iterations: {result_sa['iterations']}")
        
        if result_sa['best_value'] < best_values['Simulated Annealing']:
            best_values['Simulated Annealing'] = result_sa['best_value']
            best_runs['Simulated Annealing'] = result_sa
        
        # 3. Genetic Algorithm (doesn't use initial state)
        print("  Running Genetic Algorithm...")
        result_ga = problem.genetic_algorithm(max_generations=200,
                                             population_size=50,
                                             mutation_rate=0.2)
        
        results['trial'].append(trial)
        results['algorithm'].append('Genetic Algorithm')
        results['initial_value'].append(initial_value)
        results['final_value'].append(result_ga['best_value'])
        results['improvement'].append(initial_value - result_ga['best_value'])
        results['iterations'].append(result_ga['iterations'])
        results['history'].append(result_ga['history'])
        
        print(f"    Final: {result_ga['best_value']:.2f}, " +
              f"Improvement: {initial_value - result_ga['best_value']:.2f}, " +
              f"Generations: {result_ga['iterations']}")
        
        if result_ga['best_value'] < best_values['Genetic Algorithm']:
            best_values['Genetic Algorithm'] = result_ga['best_value']
            best_runs['Genetic Algorithm'] = result_ga
    
    print("\n" + "=" * 70)
    print("Comparison Complete!")
    print("=" * 70)
    
    return results, best_runs


def create_visualizations(results: dict, best_runs: dict):
    """
    Create comprehensive visualizations
    
    Args:
        results: Dictionary of all results
        best_runs: Dictionary of best runs for each algorithm
    """
    df = pd.DataFrame(results)
    
    # Print summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    
    summary = df.groupby('algorithm').agg({
        'final_value': ['mean', 'std', 'min', 'max'],
        'improvement': ['mean', 'std', 'min', 'max'],
        'iterations': ['mean', 'std', 'min', 'max']
    }).round(2)
    
    print("\n", summary)
    
    # Create main comparison figure
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. Convergence curves (all trials)
    ax1 = fig.add_subplot(gs[0, :])
    
    colors = {'Hill Climbing': '#3498db', 
              'Simulated Annealing': '#e74c3c', 
              'Genetic Algorithm': '#2ecc71'}
    
    for algo in df['algorithm'].unique():
        algo_data = df[df['algorithm'] == algo]
        
        # Plot mean convergence
        max_len = max(len(h) for h in algo_data['history'])
        padded_histories = []
        
        for history in algo_data['history']:
            # Pad with final value
            padded = list(history) + [history[-1]] * (max_len - len(history))
            padded_histories.append(padded)
        
        mean_history = np.mean(padded_histories, axis=0)
        std_history = np.std(padded_histories, axis=0)
        
        iterations = range(len(mean_history))
        ax1.plot(iterations, mean_history, label=algo, color=colors[algo], 
                linewidth=2.5, alpha=0.9)
        ax1.fill_between(iterations, 
                        mean_history - std_history, 
                        mean_history + std_history,
                        color=colors[algo], alpha=0.2)
    
    ax1.set_xlabel('Iteration/Generation', fontsize=12)
    ax1.set_ylabel('Objective Value', fontsize=12)
    ax1.set_title('Convergence Curves (Mean ± Std across 20 trials)', 
                 fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # 2. Final objective value comparison
    ax2 = fig.add_subplot(gs[1, 0])
    
    final_means = df.groupby('algorithm')['final_value'].mean()
    final_stds = df.groupby('algorithm')['final_value'].std()
    
    bars = ax2.bar(range(len(final_means)), final_means.values, 
                   yerr=final_stds.values, capsize=5,
                   color=[colors[algo] for algo in final_means.index],
                   alpha=0.8)
    
    ax2.set_xticks(range(len(final_means)))
    ax2.set_xticklabels(final_means.index, rotation=15, ha='right')
    ax2.set_ylabel('Final Objective Value', fontsize=11)
    ax2.set_title('Mean Final Objective (Lower is Better)', 
                 fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, (bar, val, std) in enumerate(zip(bars, final_means.values, final_stds.values)):
        ax2.text(bar.get_x() + bar.get_width()/2, val + std + 0.5,
                f'{val:.1f}±{std:.1f}',
                ha='center', va='bottom', fontsize=10)
    
    # 3. Improvement comparison
    ax3 = fig.add_subplot(gs[1, 1])
    
    improvement_means = df.groupby('algorithm')['improvement'].mean()
    improvement_stds = df.groupby('algorithm')['improvement'].std()
    
    bars = ax3.bar(range(len(improvement_means)), improvement_means.values,
                   yerr=improvement_stds.values, capsize=5,
                   color=[colors[algo] for algo in improvement_means.index],
                   alpha=0.8)
    
    ax3.set_xticks(range(len(improvement_means)))
    ax3.set_xticklabels(improvement_means.index, rotation=15, ha='right')
    ax3.set_ylabel('Improvement from Initial', fontsize=11)
    ax3.set_title('Mean Improvement (Higher is Better)', 
                 fontsize=12, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)
    
    for i, (bar, val, std) in enumerate(zip(bars, improvement_means.values, 
                                            improvement_stds.values)):
        ax3.text(bar.get_x() + bar.get_width()/2, val + std + 0.2,
                f'{val:.1f}±{std:.1f}',
                ha='center', va='bottom', fontsize=10)
    
    # 4. Box plots of final values
    ax4 = fig.add_subplot(gs[2, 0])
    
    data_for_box = [df[df['algorithm'] == algo]['final_value'].values 
                    for algo in df['algorithm'].unique()]
    
    bp = ax4.boxplot(data_for_box, labels=df['algorithm'].unique(),
                     patch_artist=True, showmeans=True)
    
    for patch, algo in zip(bp['boxes'], df['algorithm'].unique()):
        patch.set_facecolor(colors[algo])
        patch.set_alpha(0.6)
    
    ax4.set_xticklabels(df['algorithm'].unique(), rotation=15, ha='right')
    ax4.set_ylabel('Final Objective Value', fontsize=11)
    ax4.set_title('Distribution of Final Objectives', fontsize=12, fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)
    
    # 5. Iterations/Generations comparison
    ax5 = fig.add_subplot(gs[2, 1])
    
    iter_means = df.groupby('algorithm')['iterations'].mean()
    
    bars = ax5.bar(range(len(iter_means)), iter_means.values,
                   color=[colors[algo] for algo in iter_means.index],
                   alpha=0.8)
    
    ax5.set_xticks(range(len(iter_means)))
    ax5.set_xticklabels(iter_means.index, rotation=15, ha='right')
    ax5.set_ylabel('Mean Iterations/Generations', fontsize=11)
    ax5.set_title('Convergence Speed', fontsize=12, fontweight='bold')
    ax5.grid(axis='y', alpha=0.3)
    
    for bar, val in zip(bars, iter_means.values):
        ax5.text(bar.get_x() + bar.get_width()/2, val + 10,
                f'{val:.0f}',
                ha='center', va='bottom', fontsize=10)
    
    plt.suptitle('Local Search Algorithm Comparison: Warehouse Rack Placement\n' +
                '20 Racks, 20×20 Grid, Depot at (0,0), Congestion Weight = 2.0',
                fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig('/mnt/user-data/outputs/rack_placement_comparison.png', 
               dpi=300, bbox_inches='tight')
    print("\n✓ Saved comparison plot: rack_placement_comparison.png")
    
    # Create layout visualizations for best runs
    create_layout_visualizations(best_runs)


def create_layout_visualizations(best_runs: dict):
    """
    Create visualizations of best rack layouts for each algorithm
    
    Args:
        best_runs: Dictionary of best runs
    """
    problem = RackPlacement()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    colors_algo = ['#3498db', '#e74c3c', '#2ecc71']
    
    for idx, (algo_name, result) in enumerate(best_runs.items()):
        ax = axes[idx]
        
        # Create grid
        grid = np.zeros((20, 20))
        
        # Mark racks
        for rack in result['best_state']:
            grid[rack] = 1
        
        # Mark depot
        grid[0, 0] = 2
        
        # Mark congestion zone
        congestion_mask = np.zeros((20, 20))
        for i in range(20):
            for j in range(20):
                if abs(i - 0) + abs(j - 0) <= 5:
                    congestion_mask[i, j] = 1
        
        # Plot congestion zone
        ax.imshow(congestion_mask, cmap='Reds', alpha=0.2, vmin=0, vmax=1)
        
        # Plot racks
        rack_mask = (grid == 1).astype(float)
        ax.imshow(rack_mask, cmap='Blues', alpha=0.7, vmin=0, vmax=1)
        
        # Mark depot
        ax.plot(0, 0, 'r*', markersize=25, label='Depot', markeredgecolor='black',
               markeredgewidth=1.5)
        
        # Add grid
        ax.set_xticks(np.arange(-0.5, 20, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 20, 1), minor=True)
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.3)
        
        # Calculate statistics
        avg_dist = sum(abs(r[0]) + abs(r[1]) for r in result['best_state']) / 20
        congestion = sum(1 for r in result['best_state'] if abs(r[0]) + abs(r[1]) <= 5)
        
        ax.set_title(f'{algo_name}\nObjective: {result["best_value"]:.2f}\n' +
                    f'Avg Distance: {avg_dist:.1f}, Congestion: {congestion}',
                    fontsize=12, fontweight='bold')
        ax.legend(loc='upper right')
        
        # Set axis labels
        ax.set_xlabel('Column', fontsize=10)
        ax.set_ylabel('Row', fontsize=10)
    
    plt.suptitle('Best Rack Layouts from 20 Random Initial States\n' +
                'Red zone: congestion area (within distance 5 of depot)',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig('/mnt/user-data/outputs/best_rack_layouts.png', 
               dpi=300, bbox_inches='tight')
    print("✓ Saved best layouts: best_rack_layouts.png")
    
    plt.close()


def main():
    """Main execution"""
    print("\n" + "=" * 70)
    print("WAREHOUSE STORAGE RACK PLACEMENT OPTIMIZATION")
    print("=" * 70)
    print("\nProblem Setup:")
    print("  - Grid size: 20×20")
    print("  - Number of racks: 20")
    print("  - Depot position: (0, 0)")
    print("  - Congestion weight: 2.0")
    print("  - Objective: minimize avg_distance + 2.0 * congestion")
    print("  - Congestion = number of racks within distance 5 of depot")
    print("\nAlgorithms:")
    print("  1. Hill Climbing (steepest ascent, max 1000 iterations)")
    print("  2. Simulated Annealing (T=100, cooling=0.995, max 5000 iterations)")
    print("  3. Genetic Algorithm (pop=50, generations=200, mutation=0.2)")
    
    # Run comparison
    results, best_runs = run_comparison(num_trials=20)
    
    # Create visualizations
    create_visualizations(results, best_runs)
    
    # Save results
    df = pd.DataFrame(results)
    # Remove history column for CSV (too complex)
    df_save = df.drop('history', axis=1)
    df_save.to_csv('/mnt/user-data/outputs/rack_placement_results.csv', index=False)
    print("✓ Saved results: rack_placement_results.csv")
    
    print("\n" + "=" * 70)
    print("KEY FINDINGS:")
    print("=" * 70)
    
    # Best algorithm
    mean_finals = df.groupby('algorithm')['final_value'].mean()
    best_algo = mean_finals.idxmin()
    best_value = mean_finals.min()
    
    print(f"\n1. BEST ALGORITHM: {best_algo}")
    print(f"   - Mean final objective: {best_value:.2f}")
    
    # All algorithm statistics
    print("\n2. ALGORITHM PERFORMANCE:")
    for algo in df['algorithm'].unique():
        algo_data = df[df['algorithm'] == algo]
        print(f"\n   {algo}:")
        print(f"     - Mean final: {algo_data['final_value'].mean():.2f} ± {algo_data['final_value'].std():.2f}")
        print(f"     - Best found: {algo_data['final_value'].min():.2f}")
        print(f"     - Worst found: {algo_data['final_value'].max():.2f}")
        print(f"     - Mean improvement: {algo_data['improvement'].mean():.2f}")
    
    print("\n" + "=" * 70)
    print("All results saved to /mnt/user-data/outputs/")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()