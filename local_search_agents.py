"""
Local search algorithms for warehouse rack placement.
"""
import random
import math
from typing import List, Tuple
from warehouse_env_racks import RackState

class HillClimber:
    """Steepest-ascent hill-climbing for minimization."""
    
    def __init__(self, initial_state: RackState = None, max_iterations: int = 1000):
        self.initial_state = initial_state or RackState()
        self.max_iterations = max_iterations
        self.best_state = self.initial_state.copy()
        self.history = [self.best_state.objective_function()]
    
    def optimize(self) -> Tuple[RackState, List[float]]:
        """Run hill climbing. Returns (best_state, history)."""
        current_state = self.initial_state.copy()
        
        for _ in range(self.max_iterations):
            neighbors = current_state.get_neighbors()
            
            if not neighbors:
                break
            
            # Find best neighbor (Pythonic way)
            best_neighbor = min(neighbors, key=lambda s: s.objective_function())
            best_value = best_neighbor.objective_function()
            current_value = current_state.objective_function()
            
            # Move to better neighbor
            if best_value < current_value:
                current_state = best_neighbor
                self.history.append(best_value)
                
                # Track global best
                if best_value < self.best_state.objective_function():
                    self.best_state = best_neighbor.copy()
            else:
                # Local minimum reached
                break
        
        return self.best_state, self.history


class SimulatedAnnealing:
    """Simulated annealing with exponential cooling."""
    
    def __init__(self, initial_state: RackState = None,
                 initial_temp: float = 100.0,
                 cooling_rate: float = 0.995,
                 max_iterations: int = 1000):
        self.initial_state = initial_state or RackState()
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.max_iterations = max_iterations
        self.best_state = self.initial_state.copy()
        self.history = [self.best_state.objective_function()]
    
    def acceptance_probability(self, current_value: float,
                              neighbor_value: float,
                              temperature: float) -> float:
        """Compute acceptance probability."""
        if neighbor_value < current_value:
            return 1.0
        return math.exp(-(neighbor_value - current_value) / temperature)
    
    def optimize(self) -> Tuple[RackState, List[float]]:
        """Run simulated annealing. Returns (best_state, history)."""
        current_state = self.initial_state.copy()
        current_value = current_state.objective_function()
        temperature = self.initial_temp
        
        for _ in range(self.max_iterations):
            neighbors = current_state.get_neighbors()
            
            if not neighbors:
                break
            
            # Random neighbor
            neighbor = random.choice(neighbors)
            neighbor_value = neighbor.objective_function()
            
            # Accept or reject
            if self.acceptance_probability(current_value, neighbor_value, temperature) > random.random():
                current_state = neighbor
                current_value = neighbor_value
                self.history.append(neighbor_value)
                
                # Track global best
                if neighbor_value < self.best_state.objective_function():
                    self.best_state = neighbor.copy()
            else:
                # IMPORTANT: Still record current value for proper convergence curve
                self.history.append(current_value)
            
            # Cool down
            temperature *= self.cooling_rate
        
        return self.best_state, self.history


class GeneticAlgorithm:
    """Genetic algorithm for optimization."""
    
    def __init__(self, population_size: int = 50,
                 mutation_rate: float = 0.2,
                 max_generations: int = 50):
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.max_generations = max_generations
        self.best_state = None
        self.history = []
    
    def tournament_selection(self, population: List[RackState],
                            tournament_size: int = 3) -> RackState:
        """Tournament selection: pick best from random subset."""
        tournament = random.sample(population, tournament_size)
        return min(tournament, key=lambda s: s.objective_function())
    
    def crossover(self, parent1: RackState, parent2: RackState) -> RackState:
        """Single-point crossover."""
        crossover_point = random.randint(1, len(parent1.positions) - 1)
        child_positions = (parent1.positions[:crossover_point] +
                          parent2.positions[crossover_point:])
        
        # Ensure uniqueness
        unique_positions = list(dict.fromkeys(child_positions))
        
        # Fill gaps if needed
        while len(unique_positions) < RackState.NUM_RACKS:
            x = random.randint(0, RackState.GRID_SIZE - 1)
            y = random.randint(0, RackState.GRID_SIZE - 1)
            if (x, y) not in unique_positions and (x, y) != RackState.DEPOT:
                unique_positions.append((x, y))
        
        # Trim if too many
        unique_positions = unique_positions[:RackState.NUM_RACKS]
        return RackState(unique_positions)
    
    def mutate(self, state: RackState) -> RackState:
        """Mutation: move a random rack by ±1."""
        if random.random() > self.mutation_rate:
            return state.copy()
        
        # Try to find valid mutation
        for _ in range(10):
            state_copy = state.copy()
            idx = random.randint(0, RackState.NUM_RACKS - 1)
            x, y = state_copy.positions[idx]
            
            dx = random.choice([-1, 0, 1])
            dy = random.choice([-1, 0, 1])
            
            if dx == 0 and dy == 0:
                continue
            
            new_x, new_y = x + dx, y + dy
            
            # Check validity
            if (0 <= new_x < RackState.GRID_SIZE and
                0 <= new_y < RackState.GRID_SIZE and
                (new_x, new_y) != RackState.DEPOT and
                (new_x, new_y) not in state_copy.positions):
                state_copy.positions[idx] = (new_x, new_y)
                return state_copy
        
        return state.copy()
    
    def optimize(self) -> Tuple[RackState, List[float]]:
        """Run genetic algorithm. Returns (best_state, history)."""
        # Initialize population
        population = [RackState() for _ in range(self.population_size)]
        self.best_state = min(population, key=lambda s: s.objective_function())
        self.history = [self.best_state.objective_function()]
        
        for _ in range(self.max_generations):
            # Create new generation
            new_population = []
            
            for _ in range(self.population_size):
                # Selection, crossover, mutation
                parent1 = self.tournament_selection(population)
                parent2 = self.tournament_selection(population)
                child = self.crossover(parent1, parent2)
                child = self.mutate(child)
                new_population.append(child)
            
            population = new_population
            
            # Track best in generation
            gen_best = min(population, key=lambda s: s.objective_function())
            gen_best_value = gen_best.objective_function()
            
            if gen_best_value < self.best_state.objective_function():
                self.best_state = gen_best.copy()
            
            self.history.append(gen_best_value)
        
        return self.best_state, self.history