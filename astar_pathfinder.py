"""
A* Search Pathfinder for Warehouse Environment
Uses priority queue ordered by f(n) = g(n) + h(n)
where g(n) is path cost and h(n) is Manhattan distance heuristic
"""

import heapq
import time
from typing import List, Tuple, Dict, Set


class AStarPathfinder:
    """A* Search implementation for grid-based pathfinding"""
    
    def __init__(self, warehouse_env):
        """
        Initialize A* pathfinder
        
        Args:
            warehouse_env: Warehouse environment instance
        """
        self.env = warehouse_env
        self.height = warehouse_env.height
        self.width = warehouse_env.width
        
    def manhattan_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        """
        Calculate Manhattan distance between two positions
        
        Args:
            pos1: First position (row, col)
            pos2: Second position (row, col)
            
        Returns:
            Manhattan distance (L1 norm)
        """
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def get_neighbors(self, position: Tuple[int, int]) -> List[Tuple[int, int]]:
        """
        Get valid neighboring positions (up, down, left, right)
        
        Args:
            position: Current (row, col) position
            
        Returns:
            List of valid neighboring positions
        """
        row, col = position
        neighbors = []
        
        # Four directions: up, down, left, right
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        for dr, dc in directions:
            new_row, new_col = row + dr, col + dc
            
            # Check bounds
            if 0 <= new_row < self.height and 0 <= new_col < self.width:
                # Check if position is not a wall (# character)
                if self.env.grid[new_row][new_col] != '#':
                    neighbors.append((new_row, new_col))
        
        return neighbors
    
    def reconstruct_path(self, came_from: Dict, start: Tuple[int, int], 
                        goal: Tuple[int, int]) -> List[Tuple[int, int]]:
        """
        Reconstruct path from start to goal using came_from dictionary
        
        Args:
            came_from: Dictionary mapping position -> previous position
            start: Start position
            goal: Goal position
            
        Returns:
            List of positions from start to goal
        """
        path = []
        current = goal
        
        while current != start:
            path.append(current)
            current = came_from[current]
        
        path.append(start)
        path.reverse()
        return path
    
    def search(self, start: Tuple[int, int], goal: Tuple[int, int]) -> Dict:
        """
        Perform A* Search from start to goal
        
        Args:
            start: Start position (row, col)
            goal: Goal position (row, col)
            
        Returns:
            Dictionary with:
                - 'path': List of positions from start to goal (or None if no path)
                - 'nodes_expanded': Number of nodes expanded
                - 'path_length': Length of path (number of steps)
                - 'max_frontier_size': Maximum size of frontier during search
                - 'computation_time': Time taken in seconds
                - 'success': Whether a path was found
        """
        start_time = time.time()
        
        # Priority queue: (f_score, counter, position)
        # f_score = g_score + h_score
        # Counter ensures FIFO for same f_score and makes items comparable
        counter = 0
        h_start = self.manhattan_distance(start, goal)
        frontier = [(h_start, counter, start)]
        counter += 1
        
        # Track explored nodes
        explored: Set[Tuple[int, int]] = set()
        
        # Track path: came_from[node] = previous_node
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        
        # Track cost to reach each node (g_score)
        g_score: Dict[Tuple[int, int], int] = {start: 0}
        
        # Track f_score for each node
        f_score: Dict[Tuple[int, int], int] = {start: h_start}
        
        # Statistics
        nodes_expanded = 0
        max_frontier_size = 1
        
        while frontier:
            # Track max frontier size
            max_frontier_size = max(max_frontier_size, len(frontier))
            
            # Get node with lowest f_score
            current_f, _, current = heapq.heappop(frontier)
            
            # Check if goal reached
            if current == goal:
                path = self.reconstruct_path(came_from, start, goal)
                computation_time = time.time() - start_time
                
                return {
                    'path': path,
                    'nodes_expanded': nodes_expanded,
                    'path_length': len(path) - 1,  # Number of steps
                    'max_frontier_size': max_frontier_size,
                    'computation_time': computation_time,
                    'success': True
                }
            
            # Skip if already explored
            if current in explored:
                continue
            
            # Mark as explored
            explored.add(current)
            nodes_expanded += 1
            
            # Explore neighbors
            for neighbor in self.get_neighbors(current):
                if neighbor in explored:
                    continue
                
                # Calculate tentative g_score (cost from start to neighbor)
                tentative_g = g_score[current] + 1  # Each step has cost 1
                
                # Add to frontier if not visited or found better path
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    # Update scores
                    g_score[neighbor] = tentative_g
                    h = self.manhattan_distance(neighbor, goal)
                    f = tentative_g + h
                    f_score[neighbor] = f
                    
                    # Update path
                    came_from[neighbor] = current
                    
                    # Add to frontier
                    heapq.heappush(frontier, (f, counter, neighbor))
                    counter += 1
        
        # No path found
        computation_time = time.time() - start_time
        return {
            'path': None,
            'nodes_expanded': nodes_expanded,
            'path_length': 0,
            'max_frontier_size': max_frontier_size,
            'computation_time': computation_time,
            'success': False
        }


def test_astar():
    """Test A* on a simple warehouse layout"""
    import sys
    sys.path.append('/mnt/user-data/uploads')
    from warehouse_env import WarehouseEnv
    
    # Create warehouse environment
    env = WarehouseEnv()
    obs = env.reset(randomize=True)
    
    # Create A* pathfinder
    pathfinder = AStarPathfinder(env)
    
    # Test pathfinding from start to pickup
    print("Testing A* Pathfinder")
    print("=" * 50)
    print(f"Start position: {obs['robot_pos']}")
    print(f"Pickup position: {obs['pickup_pos']}")
    print(f"Dropoff position: {obs['dropoff_pos']}")
    print()
    
    # Find path from start to pickup
    result = pathfinder.search(obs['robot_pos'], obs['pickup_pos'])
    
    if result['success']:
        print("Path found from start to pickup!")
        print(f"Path length: {result['path_length']} steps")
        print(f"Nodes expanded: {result['nodes_expanded']}")
        print(f"Max frontier size: {result['max_frontier_size']}")
        print(f"Computation time: {result['computation_time']:.6f} seconds")
        print(f"Path: {result['path'][:5]}..." if len(result['path']) > 5 else f"Path: {result['path']}")
    else:
        print("No path found!")
    
    print()
    
    # Find path from pickup to dropoff
    result2 = pathfinder.search(obs['pickup_pos'], obs['dropoff_pos'])
    
    if result2['success']:
        print("Path found from pickup to dropoff!")
        print(f"Path length: {result2['path_length']} steps")
        print(f"Nodes expanded: {result2['nodes_expanded']}")
        print(f"Max frontier size: {result2['max_frontier_size']}")
        print(f"Computation time: {result2['computation_time']:.6f} seconds")
    else:
        print("No path found from pickup to dropoff!")


if __name__ == "__main__":
    test_astar()