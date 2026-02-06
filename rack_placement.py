"""
Local Search Algorithms for Warehouse Storage Rack Placement
Implements hill-climbing, simulated annealing, and genetic algorithm
to optimize placement of 20 storage racks in a 20x20 grid
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
import random


class RackPlacement:
    """
    Warehouse storage rack placement optimization
    
    Objective: Minimize f(state) = avg_distance + congestion_weight * congestion
    where:
    - avg_distance: average Manhattan distance from depot to all racks
    - congestion: number of racks within distance 5 of depot
    - congestion_weight: weight for congestion penalty (default 2.0)
    """
    
    def __init__(self, grid_size: int = 20, num_racks: int = 20, 
                 depot_pos: Tuple[int, int] = (0, 0), congestion_weight: float = 2.0):
        """
        Initialize rack placement problem
        
        Args:
            grid_size: Size of square grid
            num_racks: Number of storage racks to place
            depot_pos: Position of depot
            congestion_weight: Weight for congestion penalty
        """
        self.grid_size = grid_size
        self.num_racks = num_racks
        self.depot_pos = depot_pos
        self.congestion_weight = congestion_weight
    
    def manhattan_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        """Calculate Manhattan distance between two positions"""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def objective_function(self, state: List[Tuple[int, int]]) -> float:
        """
        Calculate objective function value (lower is better)
        
        Args:
            state: List of rack positions
            
        Returns:
            Objective value = avg_distance + congestion_weight * congestion
        """
        # Calculate average distance from depot to all racks
        total_distance = sum(self.manhattan_distance(self.depot_pos, rack) 
                           for rack in state)
        avg_distance = total_distance / len(state)
        
        # Calculate congestion (number of racks within distance 5 of depot)
        congestion = sum(1 for rack in state 
                        if self.manhattan_distance(self.depot_pos, rack) <= 5)
        
        return avg_distance + self.congestion_weight * congestion
    
    def generate_random_state(self) -> List[Tuple[int, int]]:
        """
        Generate random valid state (20 unique rack positions)
        
        Returns:
            List of 20 unique (row, col) positions
        """
        positions = set()
        while len(positions) < self.num_racks:
            pos = (random.randint(0, self.grid_size - 1), 
                   random.randint(0, self.grid_size - 1))
            # Ensure not at depot position
            if pos != self.depot_pos:
                positions.add(pos)
        return list(positions)
    
    def get_neighbors(self, state: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        """
        Generate all neighbors by moving one rack by ±1 in x or y
        
        Args:
            state: Current state
            
        Returns:
            List of neighbor states
        """
        neighbors = []
        
        for i, (row, col) in enumerate(state):
            # Try moving in 4 directions
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                new_row, new_col = row + dr, col + dc
                
                # Check bounds
                if 0 <= new_row < self.grid_size and 0 <= new_col < self.grid_size:
                    new_pos = (new_row, new_col)
                    
                    # Check uniqueness (not already occupied and not depot)
                    if new_pos not in state and new_pos != self.depot_pos:
                        # Create neighbor state
                        neighbor = state.copy()
                        neighbor[i] = new_pos
                        neighbors.append(neighbor)
        
        return neighbors
    
    def hill_climbing(self, max_iterations: int = 1000, 
                     initial_state: List[Tuple[int, int]] = None) -> dict:
        """
        Steepest-ascent hill climbing (minimize objective)
        
        Args:
            max_iterations: Maximum number of iterations
            initial_state: Starting state (random if None)
            
        Returns:
            Dictionary with results
        """
        # Initialize
        if initial_state is None:
            current = self.generate_random_state()
        else:
            current = initial_state.copy()
        
        current_value = self.objective_function(current)
        
        # Track history
        history = [current_value]
        
        for iteration in range(max_iterations):
            # Get all neighbors
            neighbors = self.get_neighbors(current)
            
            if not neighbors:
                break
            
            # Find best neighbor (steepest descent)
            best_neighbor = None
            best_value = current_value
            
            for neighbor in neighbors:
                value = self.objective_function(neighbor)
                if value < best_value:
                    best_value = value
                    best_neighbor = neighbor
            
            # If no improvement, stop
            if best_neighbor is None:
                break
            
            # Move to best neighbor
            current = best_neighbor
            current_value = best_value
            history.append(current_value)
        
        return {
            'best_state': current,
            'best_value': current_value,
            'history': history,
            'iterations': len(history)
        }
    
    def simulated_annealing(self, max_iterations: int = 5000,
                          initial_temp: float = 100.0,
                          cooling_rate: float = 0.995,
                          initial_state: List[Tuple[int, int]] = None) -> dict:
        """
        Simulated annealing
        
        Args:
            max_iterations: Maximum iterations
            initial_temp: Initial temperature
            cooling_rate: Cooling rate (T = T * cooling_rate each iteration)
            initial_state: Starting state
            
        Returns:
            Dictionary with results
        """
        # Initialize
        if initial_state is None:
            current = self.generate_random_state()
        else:
            current = initial_state.copy()
        
        current_value = self.objective_function(current)
        best = current.copy()
        best_value = current_value
        
        temperature = initial_temp
        history = [current_value]
        
        for iteration in range(max_iterations):
            # Get random neighbor
            neighbors = self.get_neighbors(current)
            if not neighbors:
                break
            
            neighbor = random.choice(neighbors)
            neighbor_value = self.objective_function(neighbor)
            
            # Calculate acceptance probability
            delta = neighbor_value - current_value
            
            if delta < 0:
                # Always accept better solution
                accept = True
            else:
                # Accept worse solution with probability
                accept_prob = np.exp(-delta / temperature)
                accept = random.random() < accept_prob
            
            if accept:
                current = neighbor
                current_value = neighbor_value
                
                # Update best
                if current_value < best_value:
                    best = current.copy()
                    best_value = current_value
            
            # Cool down
            temperature *= cooling_rate
            history.append(best_value)
        
        return {
            'best_state': best,
            'best_value': best_value,
            'history': history,
            'iterations': len(history)
        }
    
    def genetic_algorithm(self, max_generations: int = 200,
                         population_size: int = 50,
                         mutation_rate: float = 0.2,
                         elite_size: int = 5) -> dict:
        """
        Genetic algorithm
        
        Args:
            max_generations: Number of generations
            population_size: Size of population
            mutation_rate: Probability of mutation
            elite_size: Number of elite individuals to keep
            
        Returns:
            Dictionary with results
        """
        # Initialize population
        population = [self.generate_random_state() for _ in range(population_size)]
        
        history = []
        
        for generation in range(max_generations):
            # Evaluate fitness (lower objective is better, so use negative)
            fitness_scores = [self.objective_function(individual) 
                            for individual in population]
            
            # Track best
            best_idx = np.argmin(fitness_scores)
            best_value = fitness_scores[best_idx]
            history.append(best_value)
            
            # Selection: tournament selection
            new_population = []
            
            # Keep elite
            elite_indices = np.argsort(fitness_scores)[:elite_size]
            for idx in elite_indices:
                new_population.append(population[idx].copy())
            
            # Generate rest through crossover and mutation
            while len(new_population) < population_size:
                # Tournament selection
                parent1 = self._tournament_select(population, fitness_scores)
                parent2 = self._tournament_select(population, fitness_scores)
                
                # Crossover
                child = self._crossover(parent1, parent2)
                
                # Mutation
                if random.random() < mutation_rate:
                    child = self._mutate(child)
                
                new_population.append(child)
            
            population = new_population
        
        # Return best individual
        final_fitness = [self.objective_function(ind) for ind in population]
        best_idx = np.argmin(final_fitness)
        
        return {
            'best_state': population[best_idx],
            'best_value': final_fitness[best_idx],
            'history': history,
            'iterations': len(history)
        }
    
    def _tournament_select(self, population: List, fitness_scores: List, 
                          tournament_size: int = 3) -> List[Tuple[int, int]]:
        """Tournament selection"""
        tournament_indices = random.sample(range(len(population)), tournament_size)
        tournament_fitness = [fitness_scores[i] for i in tournament_indices]
        winner_idx = tournament_indices[np.argmin(tournament_fitness)]
        return population[winner_idx].copy()
    
    def _crossover(self, parent1: List[Tuple[int, int]], 
                   parent2: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """
        Uniform crossover: randomly select racks from parents
        Ensure uniqueness
        """
        child = []
        used_positions = set()
        
        # Randomly select from parents
        for i in range(self.num_racks):
            if random.random() < 0.5:
                candidate = parent1[i]
            else:
                candidate = parent2[i]
            
            # Ensure uniqueness
            if candidate not in used_positions and candidate != self.depot_pos:
                child.append(candidate)
                used_positions.add(candidate)
        
        # Fill remaining with random positions
        while len(child) < self.num_racks:
            pos = (random.randint(0, self.grid_size - 1),
                   random.randint(0, self.grid_size - 1))
            if pos not in used_positions and pos != self.depot_pos:
                child.append(pos)
                used_positions.add(pos)
        
        return child
    
    def _mutate(self, state: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """
        Mutate by moving 1-3 random racks to new positions
        """
        mutated = state.copy()
        num_mutations = random.randint(1, 3)
        
        for _ in range(num_mutations):
            # Select random rack to move
            idx = random.randint(0, len(mutated) - 1)
            
            # Find new position
            max_attempts = 20
            for _ in range(max_attempts):
                new_pos = (random.randint(0, self.grid_size - 1),
                          random.randint(0, self.grid_size - 1))
                
                if new_pos not in mutated and new_pos != self.depot_pos:
                    mutated[idx] = new_pos
                    break
        
        return mutated
    
    def visualize_layout(self, state: List[Tuple[int, int]], title: str = "Rack Layout"):
        """
        Visualize rack layout on grid
        
        Args:
            state: List of rack positions
            title: Plot title
        """
        grid = np.zeros((self.grid_size, self.grid_size))
        
        # Mark racks
        for rack in state:
            grid[rack] = 1
        
        # Mark depot
        grid[self.depot_pos] = 2
        
        # Mark congestion zone
        congestion_zone = np.zeros((self.grid_size, self.grid_size))
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if self.manhattan_distance((i, j), self.depot_pos) <= 5:
                    congestion_zone[i, j] = 0.3
        
        plt.figure(figsize=(10, 10))
        plt.imshow(congestion_zone, cmap='Reds', alpha=0.3)
        plt.imshow(grid, cmap='Blues', alpha=0.7)
        
        # Add depot marker
        plt.plot(self.depot_pos[1], self.depot_pos[0], 'r*', markersize=20, 
                label='Depot')
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        
        return plt.gcf()


if __name__ == "__main__":
    # Test algorithms
    problem = RackPlacement()
    
    print("Testing Local Search Algorithms")
    print("=" * 50)
    
    # Test hill climbing
    print("\n1. Hill Climbing:")
    result_hc = problem.hill_climbing(max_iterations=1000)
    print(f"   Best value: {result_hc['best_value']:.2f}")
    print(f"   Iterations: {result_hc['iterations']}")
    
    # Test simulated annealing
    print("\n2. Simulated Annealing:")
    result_sa = problem.simulated_annealing(max_iterations=5000)
    print(f"   Best value: {result_sa['best_value']:.2f}")
    print(f"   Iterations: {result_sa['iterations']}")
    
    # Test genetic algorithm
    print("\n3. Genetic Algorithm:")
    result_ga = problem.genetic_algorithm(max_generations=200)
    print(f"   Best value: {result_ga['best_value']:.2f}")
    print(f"   Generations: {result_ga['iterations']}")