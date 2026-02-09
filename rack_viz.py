"""
Animation utilities for warehouse rack placement optimization.
Visualizes the optimization process step-by-step, showing how racks move
during the search process.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
import numpy as np
from typing import List
from warehouse_env_racks import RackState


def _frame_from_state(state: RackState, title: str = "") -> np.ndarray:
    """
    Create a visual frame showing the current rack placement.
    
    Args:
        state: RackState object to visualize.
        title: Optional title for the frame.
        
    Returns:
        2D numpy array representing the grid (0=empty, 1=rack, 2=depot).
    """
    grid = np.zeros((RackState.GRID_SIZE, RackState.GRID_SIZE), dtype=int)
    
    # Mark racks
    for x, y in state.positions:
        grid[y, x] = 1
    
    # Mark depot
    grid[RackState.DEPOT[1], RackState.DEPOT[0]] = 2
    
    return grid


def visualize_optimization_sample(algorithm_name: str = "hill_climbing") -> None:
    """
    Replay a single optimization run as an animation.
    Shows how the algorithm moves racks to improve the objective function.
    
    Args:
        algorithm_name: One of 'hill_climbing', 'simulated_annealing', 'genetic_algorithm'
    """
    
    # Create initial state
    initial_state = RackState()
    
    # Store frames (states) during optimization
    frames: List[RackState] = [initial_state.copy()]
    objectives: List[float] = [initial_state.objective_function()]
    
    # Run the selected algorithm with state tracking
    if algorithm_name == "hill_climbing":
        current_state = initial_state.copy()
        
        for iteration in range(50):  # Limited iterations for visualization
            neighbors = current_state.get_neighbors()
            
            if not neighbors:
                break
            
            best_neighbor = min(neighbors, key=lambda s: s.objective_function())
            best_value = best_neighbor.objective_function()
            current_value = current_state.objective_function()
            
            if best_value < current_value:
                current_state = best_neighbor
                frames.append(current_state.copy())
                objectives.append(best_value)
            else:
                break
    
    elif algorithm_name == "simulated_annealing":
        import random
        import math
        
        current_state = initial_state.copy()
        current_value = current_state.objective_function()
        temperature = 100.0
        cooling_rate = 0.95
        
        for iteration in range(100):  # Limited iterations for visualization
            neighbors = current_state.get_neighbors()
            
            if not neighbors:
                break
            
            neighbor = random.choice(neighbors)
            neighbor_value = neighbor.objective_function()
            
            # Accept or reject
            if neighbor_value < current_value:
                accept_prob = 1.0
            else:
                accept_prob = math.exp(-(neighbor_value - current_value) / temperature)
            
            if random.random() < accept_prob:
                current_state = neighbor
                current_value = neighbor_value
                frames.append(current_state.copy())
                objectives.append(neighbor_value)
            
            temperature *= cooling_rate
    
    elif algorithm_name == "genetic_algorithm":
        import random
        
        # Simplified GA for visualization
        population_size = 10
        population = [RackState() for _ in range(population_size)]
        
        for generation in range(20):  # Limited generations for visualization
            # Find best in population
            best_state = min(population, key=lambda s: s.objective_function())
            frames.append(best_state.copy())
            objectives.append(best_state.objective_function())
            
            # Simple evolution (tournament selection + mutation)
            new_population = [best_state.copy()]  # Keep best (elitism)
            
            while len(new_population) < population_size:
                # Tournament selection
                tournament = random.sample(population, 3)
                parent = min(tournament, key=lambda s: s.objective_function())
                
                # Simple mutation
                child = parent.copy()
                if random.random() < 0.3:
                    neighbors = child.get_neighbors()
                    if neighbors:
                        child = random.choice(neighbors)
                
                new_population.append(child)
            
            population = new_population
    
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")
    
    # Create animation
    print(f"\nCreating animation with {len(frames)} frames...")
    anim = create_rack_animation(frames, objectives, algorithm_name)
    
    return anim


def create_rack_animation(frames: List[RackState], 
                         objectives: List[float],
                         title: str = "Optimization") -> animation.FuncAnimation:
    """
    Create an animation from a sequence of states.
    
    Args:
        frames: List of RackState objects showing optimization progress.
        objectives: List of objective values corresponding to each frame.
        title: Title for the animation.
        
    Returns:
        matplotlib animation object.
    """
    fig, (ax_grid, ax_obj) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Setup grid plot
    ax_grid.set_xlim(-0.5, RackState.GRID_SIZE - 0.5)
    ax_grid.set_ylim(-0.5, RackState.GRID_SIZE - 0.5)
    ax_grid.set_aspect('equal')
    ax_grid.set_title(f'{title} - Rack Placement', fontweight='bold')
    ax_grid.set_xlabel('X Position')
    ax_grid.set_ylabel('Y Position')
    
    # Draw grid lines
    for i in range(RackState.GRID_SIZE + 1):
        ax_grid.axhline(y=i - 0.5, color='lightgray', linewidth=0.5)
        ax_grid.axvline(x=i - 0.5, color='lightgray', linewidth=0.5)
    
    # Draw depot (static)
    depot_circle = patches.Circle(RackState.DEPOT, 0.3,
                                 color='red', zorder=10)
    ax_grid.add_patch(depot_circle)
    
    # Draw congestion zone (static)
    for x in range(RackState.GRID_SIZE):
        for y in range(RackState.GRID_SIZE):
            dist = RackState.manhattan_distance(RackState.DEPOT, (x, y))
            if dist < RackState.CONGESTION_THRESHOLD and (x, y) != RackState.DEPOT:
                rect = patches.Rectangle((x - 0.5, y - 0.5), 1, 1,
                                       linewidth=0, facecolor='yellow', alpha=0.2)
                ax_grid.add_patch(rect)
    
    # Initialize rack rectangles (will be updated)
    rack_patches = []
    for _ in range(RackState.NUM_RACKS):
        rect = patches.Rectangle((0, 0), 0.8, 0.8,
                                linewidth=1, edgecolor='blue',
                                facecolor='lightblue', zorder=5)
        ax_grid.add_patch(rect)
        rack_patches.append(rect)
    
    # Setup objective plot
    ax_obj.set_xlabel('Iteration', fontweight='bold')
    ax_obj.set_ylabel('Objective Value', fontweight='bold')
    ax_obj.set_title('Optimization Progress', fontweight='bold')
    ax_obj.grid(True, alpha=0.3)
    
    line, = ax_obj.plot([], [], 'b-', linewidth=2)
    point, = ax_obj.plot([], [], 'ro', markersize=8)
    
    # Set axis limits for objective plot
    ax_obj.set_xlim(0, len(frames))
    obj_min = min(objectives)
    obj_max = max(objectives)
    obj_range = obj_max - obj_min
    ax_obj.set_ylim(obj_min - 0.1 * obj_range, obj_max + 0.1 * obj_range)
    
    # Text annotations
    iteration_text = ax_grid.text(0.02, 0.98, '', transform=ax_grid.transAxes,
                                 verticalalignment='top', fontsize=11,
                                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    def init():
        """Initialize animation."""
        line.set_data([], [])
        point.set_data([], [])
        return rack_patches + [line, point, iteration_text]
    
    def animate(frame_idx):
        """Update animation for frame frame_idx."""
        state = frames[frame_idx]
        
        # Update rack positions
        for i, (x, y) in enumerate(state.positions):
            rack_patches[i].set_xy((x - 0.4, y - 0.4))
        
        # Update objective plot
        x_data = list(range(frame_idx + 1))
        y_data = objectives[:frame_idx + 1]
        line.set_data(x_data, y_data)
        point.set_data([frame_idx], [objectives[frame_idx]])
        
        # Update text
        iteration_text.set_text(
            f'Iteration: {frame_idx}\n'
            f'Objective: {objectives[frame_idx]:.2f}\n'
            f'Racks in congestion zone: {sum(1 for pos in state.positions if RackState.manhattan_distance(RackState.DEPOT, pos) < RackState.CONGESTION_THRESHOLD)}'
        )
        
        return rack_patches + [line, point, iteration_text]
    
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                   frames=len(frames), interval=200,
                                   blit=True, repeat=True)
    
    plt.tight_layout()
    plt.show()
    
    return anim


def visualize_algorithm_comparison() -> None:
    """
    Create side-by-side animations comparing different algorithms.
    Shows Hill Climbing, Simulated Annealing, and Genetic Algorithm
    running on the same initial state.
    """
    from local_search_agents import HillClimber, SimulatedAnnealing, GeneticAlgorithm
    
    print("Running algorithms for comparison animation...")
    
    # Use same initial state for fair comparison
    initial_state = RackState()
    
    # Run Hill Climbing
    print("Running Hill Climbing...")
    hc = HillClimber(initial_state.copy(), max_iterations=50)
    hc_best, hc_history = hc.optimize()
    
    # Run Simulated Annealing
    print("Running Simulated Annealing...")
    sa = SimulatedAnnealing(initial_state.copy(),
                           initial_temp=100.0,
                           cooling_rate=0.95,
                           max_iterations=100)
    sa_best, sa_history = sa.optimize()
    
    # Run Genetic Algorithm
    print("Running Genetic Algorithm...")
    ga = GeneticAlgorithm(population_size=20,
                        mutation_rate=0.2,
                        max_generations=30)
    ga_best, ga_history = ga.optimize()
    
    # Plot comparison of convergence
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    algorithms = [
        ("Hill Climbing", hc_history, '#1f77b4'),
        ("Simulated Annealing", sa_history, '#ff7f0e'),
        ("Genetic Algorithm", ga_history, '#2ca02c')
    ]
    
    for ax, (name, history, color) in zip(axes, algorithms):
        ax.plot(history, linewidth=2, color=color)
        ax.set_xlabel('Iteration', fontweight='bold')
        ax.set_ylabel('Objective Value', fontweight='bold')
        ax.set_title(f'{name}\nFinal: {history[-1]:.2f}', fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\nFinal Results:")
    print(f"Hill Climbing:        {hc_history[-1]:.4f}")
    print(f"Simulated Annealing:  {sa_history[-1]:.4f}")
    print(f"Genetic Algorithm:    {ga_history[-1]:.4f}")


if __name__ == "__main__":
    print("Warehouse Rack Placement Animation Demo")
    print("=" * 50)
    
    # Visualize Hill Climbing
    print("\n1. Hill Climbing Animation:")
    visualize_optimization_sample("hill_climbing")
    
    # Visualize Simulated Annealing
    print("\n2. Simulated Annealing Animation:")
    visualize_optimization_sample("simulated_annealing")
    
    # Visualize Genetic Algorithm
    print("\n3. Genetic Algorithm Animation:")
    visualize_optimization_sample("genetic_algorithm")
    
    # Compare all algorithms
    print("\n4. Algorithm Comparison:")
    visualize_algorithm_comparison()